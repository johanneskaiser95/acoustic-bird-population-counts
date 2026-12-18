#!/usr/bin/env python3
"""WP-V-03: BigVGAN-v2 (NVIDIA, MIT; trained on speech, environmental sounds and instruments), zero-shot and fine-tuned.

BigVGAN reads 128-band log-mel spectrograms at 44.1 kHz (n_fft 1024, hop 256); our generator writes linear log-magnitude
spectrograms at 32 kHz (n_fft 512, hop 128). `features` maps ours onto its format with fixed operations only: undo our log
scaling, apply BigVGAN's mel filters evaluated on our frequency grid (scaled for the coarser bin spacing), scale the magnitude
(window-sum ratio, calibrated once on real calls: MAG_SCALE), interpolate in time onto its frame centres, log with floor 1e-5. Zero-shot ('bigvgan0')
uses these features as they are; the fine-tune ('bigvganft') trains the pretrained generator and discriminators on pairs
(features of a real training call's spectrogram, the real call at 44.1 kHz), with the same input noise/blur as Vocos.

    SA=work/t2a/stable-audio-3/.venv/bin/python
    CUDA_VISIBLE_DEVICES=0 $SA vocoder_bigvgan.py finetune --hours 6.5  -> work/vocoder/bigvgan/{best.pt,log.csv,DONE}
    (first run at lr 5e-5 got worse than zero-shot within 5 000 steps, GAN instability; restarted at 1e-5)
    (rendering: vocode.py --vocoder bigvgan0|bigvganft)
"""
from __future__ import annotations
import argparse, csv, json, sys, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F, torchaudio
import config as C, spec as S

REPO = C.WORK / "vocoder/BigVGAN"
sys.path.append(str(REPO))                     # appended: its train.py must not shadow ours
from bigvgan import BigVGAN                                                          # noqa: E402
from env import AttrDict                                                            # noqa: E402
from discriminators import MultiPeriodDiscriminator, MultiScaleSubbandCQTDiscriminator  # noqa: E402
from loss import MultiScaleMelSpectrogramLoss, feature_loss, generator_loss, discriminator_loss  # noqa: E402
from meldataset import mel_spectrogram                                              # noqa: E402
import librosa                                                                      # noqa: E402

CKPT = next((C.WORK / "hf/models--nvidia--bigvgan_v2_44khz_128band_256x/snapshots").iterdir())
OUT = C.WORK / "vocoder/bigvgan"
SR_B, HOP_B = 44_100, 256
SEG_B = 64                                     # BigVGAN frames per training segment = 0.37 s (0.74 s needed > 23 GB)
# 2 = window-sum ratio (Hann 1024 vs 512) for tonal components, times exp(-0.158): the mean log offset that remained against
# BigVGAN's own mel of 512 real training calls (longer window, different smearing); fixed once, before any rendering
MAG_SCALE = 1.708
EVAL_EVERY = 1000
DEV = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def hparams() -> AttrDict:
    return AttrDict(json.loads((CKPT / "config.json").read_text()))


def load(fine_tuned: bool) -> BigVGAN:
    net = BigVGAN(hparams()).to(DEV)
    sd = torch.load(OUT / "best.pt" if fine_tuned else CKPT / "bigvgan_generator.pt", map_location=DEV, weights_only=False)
    net.load_state_dict(sd["generator"]); net.eval(); net.remove_weight_norm()
    return net


_MEL = {}


def mel_on_our_grid() -> torch.Tensor:
    """BigVGAN's 128 mel filters (librosa, slaney) evaluated on our 257 linear bins (62.5 Hz spacing)"""
    if "w" not in _MEL:
        h = hparams()
        w = librosa.filters.mel(sr=h.sampling_rate, n_fft=h.n_fft, n_mels=h.num_mels, fmin=h.fmin, fmax=h.fmax)
        fb = np.arange(w.shape[1]) * h.sampling_rate / h.n_fft
        fo = np.arange(C.N_FFT // 2 + 1) * C.SR / C.N_FFT
        wo = np.stack([np.interp(fo, fb, row) for row in w]) * ((C.SR / C.N_FFT) / (h.sampling_rate / h.n_fft))
        _MEL["w"] = torch.from_numpy(wo).float().to(DEV)
    return _MEL["w"]


def features(spec: torch.Tensor) -> torch.Tensor:
    """our spectrogram (B, 1, F_BINS, T) in [-1, 1] -> BigVGAN log-mel (B, 128, T_B), T_B = ceil(T samples at 44.1 kHz / 256)"""
    mag = S.to_mag(spec.to(DEV).float()) * MAG_SCALE                                 # (B, 257, T)
    mel = mel_on_our_grid() @ mag                                                    # (B, 128, T)
    logm = torch.log(mel.clamp_min(1e-5))
    T = spec.shape[-1]
    n44 = int(np.ceil((T - 1) * C.HOP * SR_B / C.SR / HOP_B))
    u = (HOP_B * torch.arange(n44, device=DEV) + HOP_B / 2) / SR_B * C.SR / C.HOP   # BigVGAN frame centres in our frames
    i0 = u.floor().long().clamp(0, T - 1); i1 = (i0 + 1).clamp(max=T - 1); a = (u - i0).clamp(0, 1)
    return logm[:, :, i0] * (1 - a) + logm[:, :, i1] * a


def render(spec: torch.Tensor, net: BigVGAN) -> torch.Tensor:
    """(B, 1, F_BINS, T_FRAMES) -> (B, CANVAS) at 32 kHz"""
    with torch.no_grad():
        y = net(features(spec)).squeeze(1)
        y = torchaudio.functional.resample(y, SR_B, C.SR)
    out = torch.zeros(len(y), C.CANVAS, device=y.device)
    n = min(C.CANVAS, y.shape[1]); out[:, :n] = y[:, :n]
    return out.clamp(-1, 1)


class Data:
    def __init__(self, split: str):
        d = pd.read_parquet(C.INPUT / "snippets.parquet").reset_index(drop=True)
        self.d = d[d.split == split]
        self.waves = np.load(C.INPUT / "waves.npy", mmap_mode="r")

    def batch(self, n: int, rng: np.random.Generator, augment: bool):
        r = self.d.iloc[np.sort(rng.choice(len(self.d), n))]
        w = torch.from_numpy(self.waves[r.index.to_numpy()].astype(np.float32) / 32767).to(DEV)
        s = S.to_spec(w)
        if augment:
            k = torch.rand(n, device=DEV)[:, None, None, None]
            s = torch.where(k < 0.25, s + 0.05 * torch.randn_like(s), torch.where(k < 0.5, F.avg_pool2d(s, 3, 1, 1), s)).clamp(-1, 1)
        x = features(s)
        y = torchaudio.functional.resample(w, C.SR, SR_B)
        dur = np.minimum((r.duration.to_numpy() * SR_B / HOP_B).astype(int), x.shape[-1])
        j0 = [int(rng.integers(0, max(1, min(dk - SEG_B // 2, x.shape[-1] - SEG_B) + 1))) for dk in dur]
        xs = torch.stack([x[i, :, j:j + SEG_B] for i, j in enumerate(j0)])
        ys = torch.stack([F.pad(y[i, j * HOP_B:(j + SEG_B) * HOP_B], (0, max(0, SEG_B * HOP_B - y[i, j * HOP_B:].shape[0])))
                          for i, j in enumerate(j0)])
        return xs, ys.unsqueeze(1).clamp(-1, 1)


def finetune(hours: float, batch: int = 4, lr: float = 1e-5, out=None) -> None:
    global OUT
    OUT = out or OUT
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "DONE").unlink(missing_ok=True)
    h = hparams()
    torch.manual_seed(0); rng = np.random.default_rng(0)
    gen = BigVGAN(h).to(DEV)
    gen.load_state_dict(torch.load(CKPT / "bigvgan_generator.pt", map_location=DEV, weights_only=False)["generator"])
    dsd = torch.load(CKPT / "bigvgan_discriminator_optimizer.pt", map_location=DEV, weights_only=False)
    mpd, mrd = MultiPeriodDiscriminator(h).to(DEV), MultiScaleSubbandCQTDiscriminator(h).to(DEV)
    mpd.load_state_dict(dsd["mpd"]); mrd.load_state_dict(dsd["mrd"])
    opt_g = torch.optim.AdamW(gen.parameters(), lr, betas=(h.adam_b1, h.adam_b2))
    opt_d = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), lr, betas=(h.adam_b1, h.adam_b2))
    mel_ms = MultiScaleMelSpectrogramLoss(sampling_rate=SR_B)
    tr, va = Data("train"), Data("val")
    vr = np.random.default_rng(1)
    val = [va.batch(batch, vr, augment=False) for _ in range(8)]
    # validation only up to 16 kHz: our targets come from 32 kHz audio, and the rendering returns to 32 kHz anyway
    val_mel = lambda yh, y: F.l1_loss(mel_spectrogram(yh.squeeze(1), h.n_fft, h.num_mels, SR_B, HOP_B, h.win_size, h.fmin, 16000),
                                      mel_spectrogram(y.squeeze(1), h.n_fft, h.num_mels, SR_B, HOP_B, h.win_size, h.fmin, 16000))
    gen.eval()
    with torch.no_grad():
        v0 = float(np.mean([val_mel(gen(vx), vy).item() for vx, vy in val]))
    gen.train()
    log = csv.writer(open(OUT / "log.csv", "w", newline="")); log.writerow(["step", "mel", "disc", "val_mel", "s"])
    log.writerow([0, np.nan, np.nan, v0, 0]); print(f"  bigvgan zero-shot val mel {v0:.3f}", flush=True)
    t0, step, best, run, skipped = time.time(), 0, v0, [], 0
    torch.save(dict(generator=gen.state_dict(), step=0, val_mel=v0), OUT / "best.pt")
    budget = hours * 3600
    while True:
        step += 1
        frac = min(1.0, (time.time() - t0) / budget)
        for o in (opt_g, opt_d):
            for gpar in o.param_groups:
                gpar["lr"] = lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * frac)))
        try:                                     # evaluation jobs share the GPU: a memory spike skips a batch, not the run
            x, y = tr.batch(batch, rng, augment=True)
            y_hat = gen(x)
            rp, gp, _, _ = mpd(y, y_hat.detach()); rr, gr, _, _ = mrd(y, y_hat.detach())
            ld = discriminator_loss(rp, gp)[0] + discriminator_loss(rr, gr)[0]
            opt_d.zero_grad(set_to_none=True); ld.backward()
            torch.nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(mrd.parameters()), h.clip_grad_norm); opt_d.step()
            lm = mel_ms(y, y_hat) * h.lambda_melloss
            _, gp, fr_p, fg_p = mpd(y, y_hat); _, gr, fr_r, fg_r = mrd(y, y_hat)
            lg = generator_loss(gp)[0] + generator_loss(gr)[0] + feature_loss(fr_p, fg_p) + feature_loss(fr_r, fg_r) + lm
            opt_g.zero_grad(set_to_none=True); lg.backward()
            torch.nn.utils.clip_grad_norm_(gen.parameters(), h.clip_grad_norm); opt_g.step()
            run.append((lm.item() / h.lambda_melloss, ld.item()))
        except torch.OutOfMemoryError:
            opt_d.zero_grad(set_to_none=True); opt_g.zero_grad(set_to_none=True)
            y_hat = lg = ld = lm = None; torch.cuda.empty_cache(); skipped += 1
            print(f"  bigvgan: out of memory at step {step}, batch skipped ({skipped})", flush=True)
            time.sleep(20)
        done = frac >= 1.0
        if step % EVAL_EVERY == 0 or done:
            gen.eval()
            with torch.no_grad():
                vm = float(np.mean([val_mel(gen(vx), vy).item() for vx, vy in val]))
            gen.train()
            m = np.mean(run, 0) if run else (np.nan, np.nan); run = []
            log.writerow([step, m[0], m[1], vm, round(time.time() - t0)])
            print(f"  bigvgan {step:6d} mel {m[0]:.3f} val {vm:.3f} {time.time() - t0:6.0f}s "
                  f"peak_mem_gb {torch.cuda.max_memory_allocated() / 1e9:.1f}", flush=True)
            if vm < best:
                best = vm; torch.save(dict(generator=gen.state_dict(), step=step, val_mel=vm), OUT / "best.pt")
        if done:
            break
    (OUT / "DONE").write_text(f"steps {step} skipped {skipped} zero_shot_val_mel {v0:.4f} best_val_mel {best:.4f} "
                              f"s {time.time() - t0:.0f}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["finetune"])
    ap.add_argument("--hours", type=float, default=7.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--out", default=None, help="other output folder, e.g. for a smoke test")
    a = ap.parse_args()
    finetune(a.hours, a.batch, out=C.WORK / a.out if a.out else None)
