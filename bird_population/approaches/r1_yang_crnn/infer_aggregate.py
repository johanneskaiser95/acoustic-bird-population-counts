#!/usr/bin/env python3
"""Stage 2 of Yang et al.: run the trained CRNN over every clip of an aviary,
aggregate to (mu, sigma), fit C = w1*mu + w2*sigma + b by OLS on the four
flamingo dev aviaries, report LOO, and predict the two flamingo eval aviaries.

Every clip is read as its first 2.75 s (the corpus length; dev_aviary_2 alone is
5.25 s and would otherwise get more real audio than the rest), resampled
48->32 kHz, fed unpadded -- the network is length-agnostic through its pooling.

    ./infer_aggregate.py --checkpoint results/crnn_seed0/best.pt
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, torch
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data/biodcase2026"
sys.path.insert(0, str(HERE)); from crnn import CRNN, SR  # noqa: E402
sys.path.insert(0, str(HERE.parent / "baseline")); from predict_eval import RECIPE, fit_rates, predict, score, report  # noqa: E402

DEV = {"dev_aviary_2": 107, "dev_aviary_4": 161, "dev_aviary_5": 52, "dev_aviary_6": 52}
EVAL = {"eval_aviary_4": 11, "eval_aviary_8": 195}
CLIP_S = 2.75


class Aviary(torch.utils.data.Dataset):
    def __init__(self, aviary: str):
        self.files = sorted((DATA / aviary).rglob("*.wav"))

    def __len__(self): return len(self.files)

    def __getitem__(self, i):
        try:
            y, sr = sf.read(self.files[i], dtype="float32")
        except Exception:  # a handful of corpus files are unreadable; skipped and counted
            return torch.zeros(0), self.files[i].name
        if y.ndim == 2: y = y.mean(1)
        y = y[: int(CLIP_S * sr)]
        if sr != SR:
            g = np.gcd(SR, sr); y = resample_poly(y, SR // g, sr // g).astype(np.float32)
        n = int(CLIP_S * SR)
        y = np.pad(y, (0, max(0, n - len(y))))[:n]  # only trims rounding jitter
        return torch.from_numpy(y), self.files[i].name


def per_clip(model, aviary: str, out: Path) -> pd.DataFrame:
    if out.exists():
        return pd.read_csv(out)
    def collate(batch):
        good = [(w, n) for w, n in batch if len(w)]
        bad = [n for w, n in batch if not len(w)]
        return (torch.stack([w for w, _ in good]) if good else torch.zeros(0, 1)), [n for _, n in good], bad

    dl = torch.utils.data.DataLoader(Aviary(aviary), batch_size=256, num_workers=12, collate_fn=collate)
    rows, skipped = [], []
    with torch.no_grad():
        for wav, names, bad in dl:
            skipped += bad
            if len(names):
                rows += zip(names, model(wav.cuda()).cpu().numpy())
    if skipped:
        print(f"  {aviary}: {len(skipped)} unreadable files skipped: {skipped[:5]}", flush=True)
        (out.parent / f"skipped_{aviary}.txt").write_text("\n".join(skipped) + "\n")
    df = pd.DataFrame(rows, columns=["file", "count"]); df.to_csv(out, index=False)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--checkpoint", required=True)
    a = ap.parse_args()
    ck = Path(a.checkpoint); tag = ck.parent.name
    out_dir = HERE / "results" / tag; out_dir.mkdir(exist_ok=True)
    model = CRNN().cuda(); model.load_state_dict(torch.load(ck, map_location="cuda")); model.eval()
    stats = {}
    for av in list(DEV) + list(EVAL):
        df = per_clip(model, av, out_dir / f"clips_{av}.csv")
        stats[av] = {"n": len(df), "mu": float(df["count"].mean()), "sigma": float(df["count"].std())}
        print(f"{av}: n={len(df)} mu={stats[av]['mu']:.4f} sigma={stats[av]['sigma']:.4f}", flush=True)

    X = np.array([[stats[a]["mu"], stats[a]["sigma"], 1.0] for a in DEV]); y = np.array(list(DEV.values()), float)
    w = np.linalg.lstsq(X, y, rcond=None)[0]
    loo = {}
    for i, av in enumerate(DEV):
        m = np.ones(len(DEV), bool); m[i] = False
        wi = np.linalg.lstsq(X[m], y[m], rcond=None)[0]
        loo[av] = {"true": int(y[i]), "pred": int(round(X[i] @ wi))}
    loo_mae = float(np.mean([abs(v["pred"] - v["true"]) for v in loo.values()]))
    print(f"\nOLS on dev: w_mu={w[0]:.3f} w_sigma={w[1]:.3f} b={w[2]:.3f}")
    print("LOO (three dev aviaries fit, fourth predicted):")
    for av, v in loo.items():
        print(f"  {av}: true {v['true']:3d} pred {v['pred']:3d} ({v['pred']-v['true']:+d})")
    print(f"  flamingo LOO MAE {loo_mae:.2f}")

    ev = {av: max(int(round(np.array([stats[av]["mu"], stats[av]["sigma"], 1.0]) @ w)), 0) for av in EVAL}
    print("\nEval flamingo (full dev fit):")
    for av, p in ev.items():
        print(f"  {av}: true {EVAL[av]:3d} pred {p:3d} ({p-EVAL[av]:+d})")

    # complete 6-row submission: quelea + ibis from the baseline recipes (as the report does)
    base_dev, base_ev = HERE.parent / "baseline/features/stage2_features_aria.csv", HERE.parent / "baseline/features/stage2_features_eval.csv"
    res = {"stats": stats, "ols": {"w_mu": w[0], "w_sigma": w[1], "b": w[2]}, "loo": loo, "loo_mae_flamingo": loo_mae, "eval_flamingo": ev}
    if base_ev.exists():
        gt = pd.read_csv(HERE.parent / "baseline/repo/eval_ground_truth.csv")
        recipe = {"Hadada ibis": "bout_rate_per_hour", "Red-billed quelea": "confidence_weighted_rate"}
        pr = predict(pd.read_csv(base_ev), fit_rates(pd.read_csv(base_dev), recipe), recipe)[["aviary_id", "species", "predicted_count"]]
        pr = pd.concat([pr, pd.DataFrame([{"aviary_id": av, "species": "Greater flamingo", "predicted_count": p} for av, p in ev.items()])])
        m = score(pr, gt); print("\n=== full submission, eval ===\n" + report(m))
        m.to_csv(out_dir / "eval_predictions.csv", index=False); res["eval"] = m.to_dict(orient="records")
    (out_dir / "summary.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
