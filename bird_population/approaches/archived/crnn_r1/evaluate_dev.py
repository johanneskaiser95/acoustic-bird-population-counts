#!/usr/bin/env python3
"""Aggregate a trained CRNN over the species' dev aviaries and test it dev-only.

Yang's stage 2 is Ĉ = w1·μ + w2·σ + b — three parameters. Quelea and ibis have
two aviaries each, so that system is underdetermined and is reported as such,
not fitted. What is defined on two points:

  proportionality   μ(N₁)/μ(N₂) against N₁/N₂ — needs no calibration at all and
                    is the falsifiable part: a saturating counter comes out low.
  one-parameter LOO Ĉ = μ/r with r fitted on the one other aviary — a genuine
                    held-out prediction, with exactly one test point per fold.

No evaluation-set audio is touched.

    ./evaluate_dev.py quelea --checkpoint results/quelea_seed0/best.pt
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import numpy as np, pandas as pd, soundfile as sf, torch
from scipy.signal import resample_poly

from config import BASE, CORPUS, R1, SPECIES, SR
import sys
sys.path.insert(0, str(R1))
from crnn import CRNN  # noqa: E402

CLIP_S = 2.75   # every corpus file is 2.75 s except dev_aviary_2 (5.25 s)


class Aviary(torch.utils.data.Dataset):
    def __init__(self, aviary: str):
        self.files = sorted((CORPUS / aviary).rglob("*.wav"))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        try:
            y, sr = sf.read(self.files[i], dtype="float32")
        except Exception:
            return torch.zeros(0), self.files[i].name
        if y.ndim == 2:
            y = y.mean(1)
        y = y[: int(CLIP_S * sr)]
        if sr != SR:
            g = np.gcd(SR, sr); y = resample_poly(y, SR // g, sr // g).astype(np.float32)
        n = int(CLIP_S * SR)
        return torch.from_numpy(np.pad(y, (0, max(0, n - len(y))))[:n]), self.files[i].name


def collate(batch):
    good = [(w, n) for w, n in batch if len(w)]
    bad = [n for w, n in batch if not len(w)]
    return (torch.stack([w for w, _ in good]) if good else torch.zeros(0, 1)), [n for _, n in good], bad


def per_clip(model, aviary: str, out: Path) -> pd.DataFrame:
    if out.exists():
        return pd.read_csv(out)
    dl = torch.utils.data.DataLoader(Aviary(aviary), batch_size=256, num_workers=12, collate_fn=collate)
    rows, skipped = [], []
    with torch.no_grad():
        for wav, names, bad in dl:
            skipped += bad
            if names:
                rows += zip(names, model(wav.cuda()).cpu().numpy())
    if skipped:
        print(f"  {aviary}: {len(skipped)} unlesbare Dateien übersprungen", flush=True)
    df = pd.DataFrame(rows, columns=["file", "count"]); df.to_csv(out, index=False)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("species", choices=list(SPECIES))
    ap.add_argument("--checkpoint", required=True)
    a = ap.parse_args()
    cfg = SPECIES[a.species]
    ck = Path(a.checkpoint); out_dir = ck.parent
    model = CRNN().cuda(); model.load_state_dict(torch.load(ck, map_location="cuda")); model.eval()

    stats = {}
    for av in cfg["aviaries"]:
        df = per_clip(model, av, out_dir / f"clips_{av}.csv")
        stats[av] = {"n_clips": len(df), "pop": cfg["aviaries"][av],
                     "mu": float(df["count"].mean()), "sigma": float(df["count"].std()),
                     "frac_gt_0_5": float((df["count"] > 0.5).mean())}
        s = stats[av]
        print(f"{av}: N={s['pop']:3d}  n={s['n_clips']:6d}  μ={s['mu']:.4f}  σ={s['sigma']:.4f}  "
              f"Anteil p>0,5: {s['frac_gt_0_5']:.1%}", flush=True)

    (hi, lo) = sorted(cfg["aviaries"], key=lambda k: -cfg["aviaries"][k])
    ratio_pop = cfg["aviaries"][hi] / cfg["aviaries"][lo]
    ratio_mu = stats[hi]["mu"] / stats[lo]["mu"] if stats[lo]["mu"] > 0 else float("nan")
    expo = np.log(ratio_mu) / np.log(ratio_pop) if ratio_mu > 0 else float("nan")
    print(f"\nProportionalität: μ({cfg['aviaries'][hi]})/μ({cfg['aviaries'][lo]}) = {ratio_mu:.3f}  "
          f"erwartet {ratio_pop:.3f}  →  Exponent b = {expo:.3f}")
    print("   b ≈ 1 proportional · b < 1 sättigend · b > 1 überproportional")

    loo = {}
    for held in cfg["aviaries"]:
        other = [k for k in cfg["aviaries"] if k != held][0]
        r = stats[other]["mu"] / stats[other]["pop"]
        pred = max(round(stats[held]["mu"] / r), 0) if r > 0 else float("nan")
        loo[held] = {"true": stats[held]["pop"], "pred": pred, "r_from": other, "r": r}
        print(f"  LOO {held}: r aus {other} = {r:.5f} → {pred} (wahr {stats[held]['pop']}, "
              f"{pred - stats[held]['pop']:+d})")
    mae = float(np.mean([abs(v["pred"] - v["true"]) for v in loo.values()]))
    print(f"  1-Parameter-LOO MAE: {mae:.2f}   (je Fold ein Trainingspunkt)")

    res = {"species": a.species, "checkpoint": str(ck), "stats": stats,
           "proportionality": {"ratio_pop": ratio_pop, "ratio_mu": ratio_mu, "exponent": expo},
           "loo_1param": loo, "loo_mae": mae,
           "stage2_3param": "unterbestimmt: 3 Parameter, 2 Kalibrierpunkte"}
    (out_dir / "dev_summary.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
