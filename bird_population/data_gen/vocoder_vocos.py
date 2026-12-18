#!/usr/bin/env python3
"""WP-V-02: a Vocos vocoder trained from scratch on exactly the generator's spectrogram format.

Our generator outputs linear log-magnitude spectrograms (32 kHz, n_fft 512, hop 128, bins 1-256, scaled to [-1, 1]), not mel
spectrograms, so no pretrained mel vocoder fits. Vocos predicts STFT magnitude and phase and inverts them with an iSTFT; with
n_fft 512 / hop 128 (center framing) its output frames are exactly ours. Backbone, head, discriminators and losses come from the
`vocos` package (Siuzdak 2023): ConvNeXt backbone, ISTFT head, multi-period + multi-resolution discriminators, hinge GAN,
feature matching, mel L1 x45.

    SA=work/t2a/stable-audio-3/.venv/bin/python
    CUDA_VISIBLE_DEVICES=0 $SA vocoder_vocos.py train --hours 4.5      -> work/vocoder/vocos/{best.pt,last.pt,log.csv,DONE}
    (rendering: vocode.py --vocoder vocos)
    CUDA_VISIBLE_DEVICES=0 $SA vocoder_vocos.py train --resume --out vocos2 --hours 12 --lr 2e-4 --stop-window 20000
        WP-F-01: continue the finished run in a new folder, work/vocoder/vocos stays as the paper used it. Generator and
        discriminators come from vocos/last.pt (it holds no optimiser state); a restart of this run continues from its own last.pt.

Training material: the real training calls; 0.5 s segments placed over the call. With p = 0.5 the input spectrogram gets light
noise or blur, so that the vocoder tolerates generated (smoother, slightly inconsistent) spectrograms.
"""
from __future__ import annotations
import argparse, csv, os, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from vocos.models import VocosBackbone
from vocos.heads import ISTFTHead
from vocos.discriminators import MultiPeriodDiscriminator, MultiResolutionDiscriminator
from vocos.loss import GeneratorLoss, DiscriminatorLoss, FeatureMatchingLoss, MelSpecReconstructionLoss
import config as C, spec as S

OUT = C.WORK / "vocoder/vocos"
SEG = 128                                    # frames per training segment = 0.51 s
EVAL_EVERY = 2000
DEV = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


class Vocos(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = VocosBackbone(input_channels=C.F_BINS, dim=512, intermediate_dim=1536, num_layers=8)
        self.head = ISTFTHead(dim=512, n_fft=C.N_FFT, hop_length=C.HOP, padding="center")

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        """spec (B, F_BINS, T) in [-1, 1] -> waveform (B, (T - 1) * HOP)"""
        return self.head(self.backbone(spec))


def load(path=OUT / "best.pt") -> Vocos:
    net = Vocos().to(DEV)
    net.load_state_dict(torch.load(path, map_location=DEV)["gen"]); net.eval()
    return net


class Data:
    def __init__(self, split: str):
        d = pd.read_parquet(C.INPUT / "snippets.parquet").reset_index(drop=True)
        self.d = d[d.split == split]
        self.waves = np.load(C.INPUT / "waves.npy", mmap_mode="r")

    def batch(self, n: int, rng: np.random.Generator, augment: bool):
        r = self.d.iloc[np.sort(rng.choice(len(self.d), n))]
        w = torch.from_numpy(self.waves[r.index.to_numpy()].astype(np.float32) / 32767).to(DEV)
        s = S.to_spec(w)[:, 0]                                             # (B, F, T_FRAMES)
        dur = np.minimum((r.duration.to_numpy() * C.SR / C.HOP).astype(int), C.T_FRAMES)
        f0 = [int(rng.integers(0, max(1, min(dur_k - SEG // 2, C.T_FRAMES - SEG) + 1))) for dur_k in dur]
        x = torch.stack([s[i, :, f:f + SEG] for i, f in enumerate(f0)])
        y = torch.stack([w[i, f * C.HOP:(f + SEG - 1) * C.HOP] for i, f in enumerate(f0)])
        if augment:
            k = torch.rand(n, device=DEV)
            noisy = x + 0.05 * torch.randn_like(x)
            blur = F.avg_pool2d(x[:, None], 3, 1, 1)[:, 0]
            x = torch.where((k < 0.25)[:, None, None], noisy, torch.where((k < 0.5)[:, None, None], blur, x)).clamp(-1, 1)
        return x, y


def flat(val: dict, step: int, window: int, frac: float, hold: float, used: float) -> bool:
    """WP-F-01 stop rule: val mel fell by less than frac over window steps. Each side is the best of its last three checks, as one
    check is noisy. It holds off until used >= hold of the time budget: the LR restart first raises val, and in the first run most of
    the gain came late in the cosine, so an early check would stop a run that has not begun to gain."""
    steps = sorted(s for s in val if s <= step - window)
    if used < hold or len(steps) < 3:
        return False
    recent = [val[s] for s in sorted(val)[-3:]]
    return min(recent) > (1 - frac) * min(val[s] for s in steps[-3:])


def train(hours: float, batch: int = 16, lr: float = 5e-4, out=OUT, resume: bool = False, window: int = 0, stop_frac: float = 0.01,
          hold: float = 0.5, eval_every: int = EVAL_EVERY) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "DONE").unlink(missing_ok=True)
    start = None
    if resume:
        start = torch.load(next(p for p in (out / "last.pt", OUT / "last.pt") if p.exists()), map_location=DEV, weights_only=False)
    step0 = start["step"] if start else 0
    torch.manual_seed(step0); rng = np.random.default_rng(step0)          # no replay of the batches of the first run
    tr, va = Data("train"), Data("val")
    gen, mpd, mrd = Vocos().to(DEV), MultiPeriodDiscriminator().to(DEV), MultiResolutionDiscriminator().to(DEV)
    opt_g = torch.optim.AdamW(gen.parameters(), lr=lr, betas=(0.8, 0.9))
    opt_d = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), lr=lr, betas=(0.8, 0.9))
    if start:
        gen.load_state_dict(start["gen"]); mpd.load_state_dict(start["mpd"]); mrd.load_state_dict(start["mrd"])
        if "opt_g" in start:
            opt_g.load_state_dict(start["opt_g"]); opt_d.load_state_dict(start["opt_d"])
    mel_loss = MelSpecReconstructionLoss(sample_rate=C.SR, n_fft=1024, hop_length=256, n_mels=128).to(DEV)
    gl, dl, fml = GeneratorLoss(), DiscriminatorLoss(), FeatureMatchingLoss()
    vr = np.random.default_rng(1)
    val = [va.batch(batch, vr, augment=False) for _ in range(8)]                  # fixed validation batches
    again = start is not None and "used_s" in start                               # restart of this run
    log = csv.writer(logf := open(out / "log.csv", "a" if again else "w", newline=""))
    if not again:
        log.writerow(["step", "mel", "gen_adv", "disc", "val_mel", "s"]); logf.flush()
    t0, step, best, run = time.time() - (start["used_s"] if again else 0), step0, start["val_mel"] if start else np.inf, []
    hist = pd.read_csv(out / "log.csv").set_index("step").val_mel.to_dict() if again else {}
    if start and not (out / "best.pt").exists():                                  # the state to beat, so best.pt always exists
        torch.save(dict(gen=start["gen"], step=step0, val_mel=start["val_mel"]), out / "best.pt")
    if again:
        best = float(torch.load(out / "best.pt", map_location="cpu", weights_only=False)["val_mel"])
    budget = hours * 3600
    while True:
        step += 1
        frac = min(1.0, (time.time() - t0) / budget)                              # cosine over the time budget, not steps:
        for o in (opt_g, opt_d):                                                  # the speed changes with other GPU jobs
            for gpar in o.param_groups:
                gpar["lr"] = lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * frac)))
        x, y = tr.batch(batch, rng, augment=True)
        y_hat = gen(x)
        # discriminators
        rp, gp, _, _ = mpd(y, y_hat.detach()); rr, gr, _, _ = mrd(y, y_hat.detach())
        ld = dl(rp, gp)[0] + 0.1 * dl(rr, gr)[0]
        opt_d.zero_grad(set_to_none=True); ld.backward(); opt_d.step()
        # generator
        _, gp, fr_p, fg_p = mpd(y, y_hat); _, gr, fr_r, fg_r = mrd(y, y_hat)
        lm = mel_loss(y_hat, y)
        lg = gl(gp)[0] + 0.1 * gl(gr)[0] + fml(fr_p, fg_p) + 0.1 * fml(fr_r, fg_r) + 45 * lm
        opt_g.zero_grad(set_to_none=True); lg.backward(); opt_g.step()
        run.append((lm.item(), lg.item() - 45 * lm.item(), ld.item()))
        done = frac >= 1.0
        if step % eval_every == 0 or done:
            gen.eval()
            with torch.no_grad():
                vm = float(np.mean([mel_loss(gen(vx), vy).item() for vx, vy in val]))
            gen.train()
            m = np.mean(run, 0); run = []
            log.writerow([step, m[0], m[1], m[2], vm, round(time.time() - t0)]); logf.flush()
            print(f"  vocos {step:7d} mel {m[0]:.3f} val {vm:.3f} {time.time() - t0:7.0f}s", flush=True)
            state = dict(gen=gen.state_dict(), step=step, val_mel=vm)
            if vm < best:
                best = vm; torch.save(state, out / "best.pt")
            torch.save(dict(state, mpd=mpd.state_dict(), mrd=mrd.state_dict(), opt_g=opt_g.state_dict(), opt_d=opt_d.state_dict(),
                            used_s=time.time() - t0), f"{out / 'last.pt'}.tmp")
            os.replace(f"{out / 'last.pt'}.tmp", out / "last.pt")
            hist[step] = vm
            if window and flat(hist, step, window, stop_frac, hold, frac):
                print(f"  vocos: val mel fell < {stop_frac:.0%} over {window} steps, stop at {step}", flush=True)
                break
        if done:
            break
    (out / "DONE").write_text(f"steps {step} best_val_mel {best:.4f} s {time.time() - t0:.0f}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["train"])
    ap.add_argument("--hours", type=float, default=4.5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--out", default="vocos", help="folder under work/vocoder")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stop-window", type=int, default=0, help="stop when val mel falls < --stop-frac over this many steps (0 = off)")
    ap.add_argument("--stop-frac", type=float, default=0.01)
    ap.add_argument("--stop-hold", type=float, default=0.5, help="share of the time budget before the stop rule applies")
    ap.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    a = ap.parse_args()
    o = C.WORK / "vocoder" / a.out
    if a.resume and (o / "DONE").exists():
        print(f"[skip] {a.out}", flush=True)
    else:
        train(a.hours, a.batch, a.lr, o, a.resume, a.stop_window, a.stop_frac, a.stop_hold, a.eval_every)
