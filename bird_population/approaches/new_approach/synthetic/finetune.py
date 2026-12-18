#!/usr/bin/env python3
"""Adapt the dev-trained counters to a portal with its small adapt clip set.

    SYN_VARIANT=v2 ./finetune.py <eval|test> <species> --seed s
        reads  <dev>/crnn_v2/<species>_seed<s>/best.pt  and  <split>/clips_v2/<species>/
        writes <split>/crnn_ft_v2/<species>_seed<s>/best.pt

Low learning rate, few epochs, early stop on the adapt validation set. The adapt
recordings are disjoint from the recordings the split's aviaries are mixed from
(generator_v2.recording_split), so this is portal adaptation, not test leakage.
"""
from __future__ import annotations
import argparse, csv, math, os, random, sys
from pathlib import Path

import numpy as np, torch, torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "archived/experiments/synthetic"))
assert os.environ.get("SYN_VARIANT") == "v2", "run with SYN_VARIANT=v2"
from config import SPECIES, sub                           # noqa: E402
from crnn_synth import Clips                              # noqa: E402
sys.path.insert(0, str(HERE.parent))
from crnn import CRNN, sqrt_mse                           # noqa: E402


def finetune(split: str, name: str, seed: int, epochs: int = 15, lr: float = 1e-4, patience: int = 3) -> None:
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    root = sub(split, "clips") / name
    src = sub("dev", "crnn") / f"{name}_seed{seed}" / "best.pt"
    out = sub(split, "crnn_ft") / f"{name}_seed{seed}"; out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda"); model = CRNN().to(dev); model.load_state_dict(torch.load(src, map_location=dev))
    tr = torch.utils.data.DataLoader(Clips(root, "train"), batch_size=32, shuffle=True, num_workers=8, drop_last=True)
    va = torch.utils.data.DataLoader(Clips(root, "val"), batch_size=64, num_workers=4)

    def val():
        model.eval(); se = n = 0
        with torch.no_grad():
            for wav, y in va:
                p = model(wav.to(dev)).cpu(); se += ((p - y) ** 2).sum().item(); n += len(y)
        return se / n

    best = val(); torch.save(model.state_dict(), out / "best.pt"); flat = 0
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    with open(out / "log.csv", "w", newline="") as f:
        log = csv.writer(f); log.writerow(["epoch", "train_loss", "val_mse"]); log.writerow([0, "", best])
        print(f"  {split} {name} s{seed} · vor Anpassung val mse {best:.3f}", flush=True)
        for ep in range(1, epochs + 1):
            model.train(); tl = []
            for wav, y in tr:
                loss = sqrt_mse(model(wav.to(dev), augment=True), y.to(dev))
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); tl.append(loss.item())
            vm = val(); log.writerow([ep, np.mean(tl), vm]); f.flush()
            print(f"  {split} {name} s{seed} ep {ep:2d} train {np.mean(tl):.4f} val mse {vm:.3f}", flush=True)
            if vm < best - 1e-6:
                best, flat = vm, 0; torch.save(model.state_dict(), out / "best.pt")
            else:
                flat += 1
                if flat >= patience:
                    break


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["eval", "test"]); ap.add_argument("species", choices=list(SPECIES))
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--epochs", type=int, default=15)
    a = ap.parse_args(); finetune(a.split, a.species, a.seed, a.epochs)
