#!/usr/bin/env python3
"""Yang's CRNN on the source-disjoint sets: train per species on the dev clip
set, then write per-clip counts for every virtual aviary of a split.

    ./crnn_synth.py train <species> --seed 0          -> <dev>/crnn/<species>_seed0/best.pt
    ./crnn_synth.py infer <split> [--seeds 0 1 2]     -> <split>/crnn/<species>_seed<s>/clips_<aviary>.csv

The network is the one definition in approaches/new_approach/crnn.py (identical
to r1_yang_crnn); recipe as in crnn_r1/train.py.
"""
from __future__ import annotations
import argparse, csv, math, random, sys
from pathlib import Path

import numpy as np, pandas as pd, soundfile as sf, torch, torch.nn as nn

from config import APPR, DATA, SPECIES, TAG, sub

sys.path.insert(0, str(APPR / "new_approach"))
from crnn import CRNN, sqrt_mse  # noqa: E402


class Clips(torch.utils.data.Dataset):
    def __init__(self, root: Path, split: str):
        lab = pd.read_csv(root / "labels.csv"); self.rows = lab[lab.split == split].reset_index(drop=True); self.root = root

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        r = self.rows.iloc[i]; y, _ = sf.read(self.root / r.path, dtype="float32")
        return torch.from_numpy(y), torch.tensor(float(r["count"]))


def train(name: str, seed: int, max_epochs: int = 200) -> None:
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    root = sub("dev", "clips") / name
    out = sub("dev", "crnn") / f"{name}_seed{seed}"; out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda"); model = CRNN().to(dev)
    tr = torch.utils.data.DataLoader(Clips(root, "train"), batch_size=32, shuffle=True, num_workers=8, drop_last=True)
    va = torch.utils.data.DataLoader(Clips(root, "val"), batch_size=64, num_workers=4)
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
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); tl.append(loss.item())
            model.eval(); se = ae = 0.0; n = 0
            with torch.no_grad():
                for wav, y in va:
                    p = model(wav.to(dev)).cpu(); se += ((p - y) ** 2).sum().item(); ae += (p - y).abs().sum().item(); n += len(y)
            vm = se / n; sched.step(vm)
            log.writerow([ep, np.mean(tl), vm, ae / n, opt.param_groups[0]["lr"]]); f.flush()
            print(f"  {name} s{seed} ep {ep:3d} train {np.mean(tl):.4f} val mse {vm:8.3f} mae {ae/n:6.3f}", flush=True)
            if vm < best - 1e-6:
                best, flat = vm, 0; torch.save(model.state_dict(), out / "best.pt")
            else:
                flat += 1
                if flat >= 10:
                    break


class Aviary(torch.utils.data.Dataset):
    def __init__(self, d: Path): self.files = sorted(d.rglob("*.wav"))
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        y, _ = sf.read(self.files[i], dtype="float32"); return torch.from_numpy(y), self.files[i].name


def infer(split: str, seeds: list[int], ckpt_root: Path | None = None) -> None:
    """ckpt_root/<species>_seed<s>/best.pt; default = the dev-trained counters. Output
    folders carry SYN_CRNN_TAG so adapted and plain counters can coexist."""
    dev = torch.device("cuda")
    root = sub(split, "aviaries")
    ckpt_root = ckpt_root or sub("dev", "crnn")
    for name in SPECIES:
        avs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith(name + "_N"))
        for s in seeds:
            ck = ckpt_root / f"{name}_seed{s}" / "best.pt"
            if not ck.exists() or not avs:
                continue
            model = CRNN().to(dev); model.load_state_dict(torch.load(ck, map_location=dev)); model.eval()
            out = sub(split, "crnn") / f"{name}_seed{s}{TAG}"; out.mkdir(parents=True, exist_ok=True)
            for av in avs:
                o = out / f"clips_{av.name}.csv"
                if o.exists():
                    continue
                rows = []
                dl = torch.utils.data.DataLoader(Aviary(av), batch_size=128, num_workers=8)
                with torch.no_grad():
                    for wav, names in dl:
                        c = model(wav.to(dev)).cpu().numpy()
                        rows += [{"file": n, "count": float(v)} for n, v in zip(names, c)]
                pd.DataFrame(rows).to_csv(o, index=False)
                print(f"  {split} {name} s{s} {av.name}: {len(rows)} Clips · μ {np.mean([r['count'] for r in rows]):.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train"); t.add_argument("species", choices=list(SPECIES)); t.add_argument("--seed", type=int, default=0); t.add_argument("--epochs", type=int, default=200)
    i = sp.add_parser("infer"); i.add_argument("split", choices=list(DATA)); i.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    i.add_argument("--ckpt-root", type=Path, default=None)
    a = ap.parse_args()
    train(a.species, a.seed, a.epochs) if a.cmd == "train" else infer(a.split, a.seeds, a.ckpt_root)
