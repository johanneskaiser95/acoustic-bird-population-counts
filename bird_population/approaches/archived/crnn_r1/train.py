#!/usr/bin/env python3
"""Train one species' CRNN on its synthetic set.

The architecture is Yang's, imported unchanged from ../../r1_yang_crnn/crnn.py so
there is one definition of it in the project. Only the data and the label range
differ per species.

    ./train.py quelea --seed 0
"""
from __future__ import annotations
import argparse, csv, math, random, sys
from pathlib import Path

import numpy as np, pandas as pd, soundfile as sf, torch, torch.nn as nn

from config import R1, SPECIES

sys.path.insert(0, str(R1))
from crnn import CRNN, sqrt_mse  # noqa: E402  (same network as the flamingo run)


class Clips(torch.utils.data.Dataset):
    def __init__(self, data_dir: Path, split: str):
        lab = pd.read_csv(data_dir / "labels.csv")
        self.rows = lab[lab.split == split].reset_index(drop=True)
        self.dir = data_dir

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows.iloc[i]
        y, _ = sf.read(self.dir / r.path, dtype="float32")
        return torch.from_numpy(y), torch.tensor(float(r["count"]))


def train(name: str, seed: int, max_epochs: int = 200) -> Path:
    cfg = SPECIES[name]
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    out = Path(__file__).resolve().parent / "results" / f"{name}_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    model = CRNN().to(dev)
    print(f"{name} seed {seed} · {sum(p.numel() for p in model.parameters())/1e6:.2f} M Parameter "
          f"· N ∈ 0…{cfg['n_max']}", flush=True)
    tr = torch.utils.data.DataLoader(Clips(cfg["data"], "train"), batch_size=32, shuffle=True,
                                     num_workers=8, drop_last=True)
    va = torch.utils.data.DataLoader(Clips(cfg["data"], "val"), batch_size=64, num_workers=4)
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
            model.eval(); se = ae = 0.0; n = 0
            with torch.no_grad():
                for wav, y in va:
                    p = model(wav.to(dev)).cpu()
                    se += ((p - y) ** 2).sum().item(); ae += (p - y).abs().sum().item(); n += len(y)
            vm, vmae = se / n, ae / n
            sched.step(vm)
            log.writerow([ep, np.mean(tl), vm, vmae, opt.param_groups[0]["lr"]]); f.flush()
            print(f"  ep {ep:3d} train {np.mean(tl):.4f} val mse {vm:8.3f} mae {vmae:6.3f} "
                  f"lr {opt.param_groups[0]['lr']:.1e}", flush=True)
            if vm < best - 1e-6:
                best, flat = vm, 0; torch.save(model.state_dict(), out / "best.pt")
            else:
                flat += 1
                if flat >= 10:
                    print("  early stop", flush=True); break
    return out / "best.pt"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("species", choices=list(SPECIES))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    train(a.species, a.seed)
