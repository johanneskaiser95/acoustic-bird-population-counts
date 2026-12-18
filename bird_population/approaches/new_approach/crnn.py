#!/usr/bin/env python3
"""Stage 1 of Yang et al.: Mel-CRNN regressor for the number of flamingo calls
in a 3 s clip, trained on the synthetic set.

Frontend  128-band log-mel (50-12000 Hz, n_fft 1024, hop 320, 32 kHz),
          amplitude->dB, per-sample z-score, SpecAugment in training.
Encoder   3 conv blocks (2x conv3x3-BN-ReLU, maxpool 2x2, dropout), 1->32->64->128;
          mean+max over frequency -> (B, 256, T').
Temporal  2-layer BiGRU, hidden 128, dropout 0.25 -> 256/step; mean+max over time -> 512.
Head      LayerNorm, Linear 512->128, ReLU, Dropout 0.25, Linear 128->1, Softplus.
Training  AdamW (3e-4, wd 1e-4), batch 32, clip-norm 5, ReduceLROnPlateau x0.5 on
          val MSE, early stop after 10 flat epochs, loss mean((sqrt y - sqrt yhat)^2).

    ./crnn.py train --seed 0        -> results/crnn_seed0/{best.pt,log.csv}
"""
from __future__ import annotations
import argparse, csv, math, os, random, sys
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, torch, torch.nn as nn, torch.nn.functional as F

HERE = Path(__file__).resolve().parent
SYN = HERE.parents[1] / "data/synthetic_flamingo"
SR, N_FFT, HOP, N_MELS, FMIN, FMAX = 32000, 1024, 320, 128, 50, 12000
SFX = f"_{os.environ['SYN_VARIANT']}" if os.environ.get("SYN_VARIANT") else ""


class Frontend(nn.Module):
    def __init__(self):
        super().__init__()
        import librosa
        mel = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
        self.register_buffer("mel", torch.tensor(mel, dtype=torch.float32))
        self.register_buffer("window", torch.hann_window(N_FFT))

    def forward(self, wav: torch.Tensor, augment: bool = False) -> torch.Tensor:  # (B, L) -> (B, 128, T)
        spec = torch.stft(wav, N_FFT, HOP, window=self.window, return_complex=True).abs()
        m = torch.matmul(self.mel, spec)
        db = 20 * torch.log10(m.clamp_min(1e-5))
        mu = db.mean(dim=(1, 2), keepdim=True); sd = db.std(dim=(1, 2), keepdim=True) + 1e-5
        x = (db - mu) / sd
        if augment:
            B, Fq, T = x.shape
            for b in range(B):
                for _ in range(2):  # frequency masks
                    w = random.randint(0, 16); f0 = random.randint(0, Fq - w); x[b, f0:f0 + w, :] = 0
                for _ in range(2):  # time masks
                    w = random.randint(0, min(30, T // 4)); t0 = random.randint(0, T - w); x[b, :, t0:t0 + w] = 0
        return x


def block(cin: int, cout: int, p: float) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.MaxPool2d(2), nn.Dropout(p))


class CRNN(nn.Module):
    def __init__(self, p_conv: float = 0.1, p_gru: float = 0.25):
        super().__init__()
        self.frontend = Frontend()
        self.cnn = nn.Sequential(block(1, 32, p_conv), block(32, 64, p_conv), block(64, 128, p_conv))
        self.gru = nn.GRU(256, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=p_gru)
        self.head = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 128), nn.ReLU(inplace=True),
                                  nn.Dropout(p_gru), nn.Linear(128, 1), nn.Softplus())

    def forward(self, wav: torch.Tensor, augment: bool = False) -> torch.Tensor:
        x = self.frontend(wav, augment).unsqueeze(1)          # (B, 1, 128, T)
        h = self.cnn(x)                                       # (B, 128, 16, T')
        h = torch.cat([h.mean(2), h.amax(2)], dim=1)          # (B, 256, T')
        h, _ = self.gru(h.transpose(1, 2))                    # (B, T', 256)
        g = torch.cat([h.mean(1), h.amax(1)], dim=1)          # (B, 512)
        return self.head(g).squeeze(1)


class Clips(torch.utils.data.Dataset):
    def __init__(self, split: str):
        lab = pd.read_csv(SYN / f"labels{SFX}.csv")
        self.rows = lab[lab.split == split].reset_index(drop=True)

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        r = self.rows.iloc[i]
        y, sr = sf.read(SYN / r.path, dtype="float32")
        return torch.from_numpy(y), torch.tensor(float(r["count"]))


def sqrt_mse(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return ((torch.sqrt(y) - torch.sqrt(pred + 1e-8)) ** 2).mean()


def train(seed: int, max_epochs: int = 200, out: Path | None = None) -> Path:
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    out = out or HERE / "results" / f"crnn_seed{seed}{SFX}"; out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    model = CRNN().to(dev)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"parameters: {n_par/1e6:.2f} M", flush=True)
    tr = torch.utils.data.DataLoader(Clips("train"), batch_size=32, shuffle=True, num_workers=8, drop_last=True)
    va = torch.utils.data.DataLoader(Clips("val"), batch_size=64, num_workers=4)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    best, flat = math.inf, 0
    with open(out / "log.csv", "w", newline="") as f:
        log = csv.writer(f); log.writerow(["epoch", "train_loss", "val_mse", "val_mae", "lr"])
        for ep in range(1, max_epochs + 1):
            model.train(); tl = []
            for wav, y in tr:
                wav, y = wav.to(dev), y.to(dev)
                loss = sqrt_mse(model(wav, augment=True), y)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); tl.append(loss.item())
            model.eval(); se, ae, n = 0.0, 0.0, 0
            with torch.no_grad():
                for wav, y in va:
                    p = model(wav.to(dev)).cpu()
                    se += ((p - y) ** 2).sum().item(); ae += (p - y).abs().sum().item(); n += len(y)
            vm, vmae = se / n, ae / n
            sched.step(vm)
            log.writerow([ep, np.mean(tl), vm, vmae, opt.param_groups[0]["lr"]]); f.flush()
            print(f"ep {ep:3d} train {np.mean(tl):.4f} val mse {vm:7.3f} mae {vmae:6.3f} lr {opt.param_groups[0]['lr']:.1e}", flush=True)
            if vm < best - 1e-6:
                best, flat = vm, 0; torch.save(model.state_dict(), out / "best.pt")
            else:
                flat += 1
                if flat >= 10:
                    print("early stop", flush=True); break
    return out / "best.pt"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["train"]); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    train(a.seed)
