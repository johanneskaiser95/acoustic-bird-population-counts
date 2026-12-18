#!/usr/bin/env python3
"""WP-803: flock recordings as chorus material for the flamingo CRNN instead of discarding them.

Flock recordings are useless as individuals but they are real chorus. Variant (b) adds one window of
it to half of the unchanged v2 synthetic clips as an extra interference layer with label contribution
0; variant (a) is the unchanged recipe, whose checkpoints already exist (code and data byte-identical,
so they are reused). Network, loss, schedule and early stop are new_approach/crnn.py untouched.

    ./crnn_chorus.py material        -> results/flamingo/crnn_chorus_material/chorus_windows.csv
    ./crnn_chorus.py build           -> data/synthetic_flamingo_chorus/{train,val}/, labels.csv
    ./crnn_chorus.py train --seed k  -> .../models/chorus_seed<k>/{best.pt,log.csv,DONE}
    ./crnn_chorus.py infer           -> .../clips/<a|b>_seed<k>/clips_<aviary>.csv, val_clean.csv
    ./crnn_chorus.py evaluate        -> .../loo.csv, saturation.csv, val_clean_summary.csv

Chorus recordings come from the XC text (text_class flock); the acoustic flag is inverted (WP-102/801).
Windows are the ARIA >= 0.9 windows the recipe already kept, ranked by 400-1500 Hz band level because
the segmenter goes blind in chorus and "event density" would pick the sparse windows. Dev only.
"""
from __future__ import annotations
import argparse, json, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SYN = ROOT / "data/synthetic_flamingo"
CSYN = ROOT / "data/synthetic_flamingo_chorus"
XC32 = SYN / "xeno_canto_32k"
CORPUS = ROOT / "data/biodcase2026"
NEWAPP, R1 = HERE.parents[1] / "new_approach", HERE.parents[1] / "r1_yang_crnn"
OUT = HERE / "results/flamingo/crnn_chorus_material"
MODELS = OUT / "models"
SR, WIN, REF_RMS = 32000, 3.0, 0.05
BAND, PER_REC, P_CHORUS, SEED = (400, 1500), 40, 0.5, 803
DEV = {"dev_aviary_2": 107, "dev_aviary_4": 161, "dev_aviary_5": 52, "dev_aviary_6": 52}
SEEDS, CLIP_S = (0, 1, 2), 2.75


def _val_recordings() -> set:
    """Recording-level val split of build_synthetic.py (rng Random(0), first call = the flamingo shuffle)."""
    sn = pd.read_csv(SYN / "snippets_flamingo_v2.csv")
    groups = sorted(sn.recording.unique()); random.Random(0).shuffle(groups)
    val = set(groups[:max(1, int(round(0.1 * len(groups))))])
    pools = json.loads((SYN / "pools_v2.json").read_text())
    assert (~sn.recording.isin(val)).sum() == pools["train_calls"] and sn.recording.isin(val).sum() == pools["val_calls"]
    return val


def _window(rec: str, start: float) -> np.ndarray:
    y, sr = sf.read(XC32 / f"{rec}.wav", dtype="float32", start=int(start * SR), stop=int((start + WIN) * SR))
    assert sr == SR
    y = y if y.ndim == 1 else y.mean(1)
    n = int(WIN * SR)
    return np.tile(y, int(np.ceil(n / max(len(y), 1))))[:n] if len(y) < n else y


def material() -> pd.DataFrame:
    xc = pd.read_csv(ROOT / "data/synthetic_dev/raw/flamingo/xc_details.csv")
    fl = xc[xc.text_class == "flock"].set_index("recording")
    w = pd.read_csv(SYN / "xc_flamingo_windows.csv")
    w["recording"] = w.file.str.replace(".wav", "", regex=False)
    w = w[w.recording.isin(fl.index)]
    val = _val_recordings()
    sos = butter(4, BAND, btype="bandpass", fs=SR, output="sos")
    rows = []
    for rec, g in w.groupby("recording"):
        y, _ = sf.read(XC32 / f"{rec}.wav", dtype="float32")
        yb = sosfiltfilt(sos, y if y.ndim == 1 else y.mean(1))
        db = [10 * np.log10(np.mean(yb[int(s * SR):int(e * SR)] ** 2) + 1e-12) for s, e in zip(g.start, g.end)]
        g = g.assign(band_db=db).sort_values("band_db", ascending=False)
        g = g.head(min(PER_REC, max(1, (len(g) + 1) // 2)))
        for r in g.itertuples():
            rows.append({"recording": rec, "start": r.start, "end": r.end, "confidence": r.Confidence,
                         "band_db": round(r.band_db, 2), "stated_n": fl.loc[rec, "stated_n"],
                         "split": "val" if rec in val else "train"})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True); df.to_csv(OUT / "chorus_windows.csv", index=False)
    print(df.groupby("split").agg(windows=("start", "size"), recordings=("recording", "nunique")).to_string())
    print(f"flock recordings without kept windows: {sorted(set(fl.index) - set(df.recording))}")
    return df


def _mix(job):
    split, idx, src, rec, start, gain_db = job
    x, sr = sf.read(SYN / src, dtype="float32")
    c = _window(rec, start)
    x = x + c * (REF_RMS / (np.sqrt(np.mean(c ** 2)) + 1e-9)) * 10 ** (gain_db / 20)
    peak = np.abs(x).max()
    if peak > 0.99:
        x *= 0.99 / peak
    dst = CSYN / split / f"{split}_{idx:05d}.wav"
    sf.write(dst, x.astype(np.float32), SR)
    return str(dst.relative_to(CSYN))


def build() -> None:
    lab = pd.read_csv(SYN / "labels_v2.csv")
    win = pd.read_csv(OUT / "chorus_windows.csv")
    pool = {s: list(win[win.split == s][["recording", "start"]].itertuples(index=False, name=None)) for s in ("train", "val")}
    rng = random.Random(SEED)
    jobs, rows = [], []
    for i, r in lab.iterrows():
        row = r.to_dict() | {"path": f"../synthetic_flamingo/{r.path}", "chorus": "", "chorus_gain_db": np.nan}
        if rng.random() < P_CHORUS:
            rec, start = rng.choice(pool[r.split]); g = rng.uniform(-10, 10)
            jobs.append((r.split, i, r.path, rec, start, g)); row |= {"chorus": f"{rec}@{start}", "chorus_gain_db": round(g, 3)}
            row["_job"] = len(jobs) - 1
        rows.append(row)
    for s in ("train", "val"):
        (CSYN / s).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(16) as ex:
        paths = list(ex.map(_mix, jobs, chunksize=32))
    for row in rows:
        if "_job" in row:
            row["path"] = paths[row.pop("_job")]
    df = pd.DataFrame(rows); df.to_csv(CSYN / "labels.csv", index=False)
    print(df.assign(with_chorus=df.chorus != "").groupby("split").with_chorus.agg(["size", "sum"]).to_string())


def train(seed: int) -> None:
    sys.path.insert(0, str(NEWAPP)); import crnn  # the recipe, untouched; only the data root differs
    crnn.SYN, crnn.SFX = CSYN, ""
    out = MODELS / f"chorus_seed{seed}"
    crnn.train(seed, out=out)
    (out / "DONE").write_text("done\n")


def _models() -> dict:
    m = {f"a_seed{s}": R1 / f"results/crnn_seed{s}_v2/best.pt" for s in SEEDS}
    m |= {f"b_seed{s}": MODELS / f"chorus_seed{s}/best.pt" for s in SEEDS if (MODELS / f"chorus_seed{s}/DONE").exists()}
    return m


def _load(path: Path) -> np.ndarray | None:
    """As r1_yang_crnn/infer_aggregate.py: first 2.75 s, channel mean, 48 -> 32 kHz, unpadded."""
    try:
        y, sr = sf.read(path, dtype="float32")
    except Exception:
        return None
    if y.ndim == 2: y = y.mean(1)
    y = y[: int(CLIP_S * sr)]
    if sr != SR:
        g = np.gcd(SR, sr); y = resample_poly(y, SR // g, sr // g).astype(np.float32)
    n = int(CLIP_S * SR)
    return np.pad(y, (0, max(0, n - len(y))))[:n]


class _Files:
    def __init__(self, files): self.files = files
    def __len__(self): return len(self.files)
    def __getitem__(self, i): return _load(self.files[i]), self.files[i].name


def _collate(batch):
    import torch
    good = [(w, n) for w, n in batch if w is not None]
    return (torch.from_numpy(np.stack([w for w, _ in good])) if good else None), [n for _, n in good]


def infer() -> None:
    import torch
    sys.path.insert(0, str(NEWAPP)); from crnn import CRNN
    nets = {}
    for tag, ck in _models().items():
        m = CRNN().cuda(); m.load_state_dict(torch.load(ck, map_location="cuda")); m.eval(); nets[tag] = m
    print("models:", list(nets), flush=True)
    for av in DEV:
        todo = {t: m for t, m in nets.items() if not (OUT / f"clips/{t}/clips_{av}.csv").exists()}
        if not todo:
            continue
        dl = torch.utils.data.DataLoader(_Files(sorted((CORPUS / av).rglob("*.wav"))), batch_size=128,
                                         num_workers=12, collate_fn=_collate)
        rows = {t: [] for t in todo}
        with torch.no_grad():
            for wav, names in dl:
                if wav is None:
                    continue
                wav = wav.cuda()
                for t, m in todo.items():
                    rows[t] += zip(names, m(wav).cpu().numpy())
        for t, r in rows.items():
            (OUT / f"clips/{t}").mkdir(parents=True, exist_ok=True)
            pd.DataFrame(r, columns=["file", "count"]).to_csv(OUT / f"clips/{t}/clips_{av}.csv", index=False)
        print(f"{av}: {len(r)} clips, models {list(todo)}", flush=True)
    lab = pd.read_csv(SYN / "labels_v2.csv"); lab = lab[lab.split == "val"].reset_index(drop=True)
    x = torch.from_numpy(np.stack([sf.read(SYN / p, dtype="float32")[0] for p in lab.path]))
    with torch.no_grad():
        for t, m in nets.items():
            lab[t] = np.concatenate([m(x[i:i + 64].cuda()).cpu().numpy() for i in range(0, len(x), 64)])
    lab.to_csv(OUT / "val_clean.csv", index=False)


def _loo(vals: dict) -> dict:
    """select.rate_scores without the eval part: one rate, leave one dev aviary out."""
    rates = {a: vals[a] / DEV[a] for a in DEV}
    out = {}
    for held in DEV:
        r = float(np.mean([rates[a] for a in DEV if a != held]))
        out[held] = max(round(vals[held] / r), 0)
    return out


def evaluate() -> None:
    tags = [t for t in (f"{v}_seed{s}" for v in "ab" for s in SEEDS) if all((OUT / f"clips/{t}/clips_{a}.csv").exists() for a in DEV)]
    clips = {t: {a: pd.read_csv(OUT / f"clips/{t}/clips_{a}.csv")["count"].values for a in DEV} for t in tags}
    for s in SEEDS:  # (a) must reproduce the per-clip outputs the reference was built from
        if f"a_seed{s}" in clips:
            d = max(float(np.abs(np.sort(clips[f"a_seed{s}"][a]) - np.sort(pd.read_csv(R1 / f"results/crnn_seed{s}_v2/clips_{a}.csv")["count"].values)).max()) for a in DEV)
            print(f"a_seed{s} vs r1_yang_crnn clips: max |diff| {d:.2e}")
    loo, sat = [], []
    for t, c in clips.items():
        p99 = {a: float(np.percentile(c[a], 99)) for a in DEV}
        pred = _loo(p99)
        loo += [{"variant": t[0], "seed": t[-1], "aviary": a, "N": DEV[a], "p99": p99[a], "pred": pred[a],
                 "abs_err": abs(pred[a] - DEV[a])} for a in DEV]
        sat += [{"variant": t[0], "seed": t[-1], "aviary": a, "N": DEV[a], "n_clips": len(c[a]), "mean": c[a].mean(),
                 "p99": p99[a], "p999": np.percentile(c[a], 99.9), "max": c[a].max(), "share_ge3": (c[a] >= 3).mean()}
                for a in DEV]
    for v in "ab":
        ts = [t for t in clips if t[0] == v]
        if not ts:
            continue
        p99 = {a: float(np.median([np.percentile(clips[t][a], 99) for t in ts])) for a in DEV}
        pred = _loo(p99)
        loo += [{"variant": v, "seed": "median", "aviary": a, "N": DEV[a], "p99": p99[a], "pred": pred[a],
                 "abs_err": abs(pred[a] - DEV[a])} for a in DEV]
    loo, sat = pd.DataFrame(loo), pd.DataFrame(sat)
    loo.to_csv(OUT / "loo.csv", index=False); sat.to_csv(OUT / "saturation.csv", index=False)
    m = loo.groupby(["variant", "seed"]).abs_err.mean().unstack()
    print("\ndev-LOO MAE (p99 per aviary, one-parameter rate)\n" + m.round(2).to_string())
    for v in m.index:
        ps = m.loc[v, [c for c in m.columns if c != "median"]].dropna()
        print(f"  {v}: seeds {ps.mean():.2f} ± {ps.std(ddof=1):.2f} (n {len(ps)}), seed-median {m.loc[v, 'median']:.2f}")
    print("\nper-aviary LOO (seed-median)\n" + loo[loo.seed == "median"].pivot(index="aviary", columns="variant", values=["p99", "pred"]).round(2).to_string())
    s = sat.groupby(["variant", "aviary", "N"])[["mean", "p99", "p999", "max", "share_ge3"]].agg(["mean", "std"])
    print("\nsaturation (seed mean ± SD)\n" + s.round(2).to_string())
    for v in "ab":
        if v in sat.variant.values:
            print(f"  {v}: mean clip max over 4 aviaries {sat[sat.variant == v].groupby('seed')['max'].mean().mean():.2f}")
    vc = OUT / "val_clean.csv"
    if vc.exists():
        d = pd.read_csv(vc); d["bin"] = pd.cut(d["count"], [-1, 0, 10, 20, 30, 40, 50])
        rows = []
        for t in tags:
            for b, g in d.groupby("bin", observed=True):
                rows.append({"variant": t[0], "seed": t[-1], "bin": str(b), "mae": (g[t] - g["count"]).abs().mean(),
                             "bias": (g[t] - g["count"]).mean(), "pred_mean": g[t].mean()})
        r = pd.DataFrame(rows); r.to_csv(OUT / "val_clean_summary.csv", index=False)
        print("\nclean val_v2 (seed mean): pred_mean / mae by true-count bin\n"
              + r.groupby(["bin", "variant"])[["pred_mean", "mae"]].mean().unstack().round(2).to_string())
        print("  overall MAE: " + ", ".join(f"{t} {(d[t] - d['count']).abs().mean():.2f}" for t in tags))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["material", "build", "train", "infer", "evaluate"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"material": material, "build": build, "infer": infer, "evaluate": evaluate}.get(a.cmd, lambda: train(a.seed))()
