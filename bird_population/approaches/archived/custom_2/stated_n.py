#!/usr/bin/env python3
"""External count test: Xeno-Canto flamingo recordings whose recordist names a flock size (WP-804).

The only counts outside the aviaries. Nothing is fitted here: every rate comes from the four
flamingo dev aviaries, exactly as the reference system uses it, and the stated sizes only
enter the rank correlation. They are the recordists' guesses ("about 200", "4-500"), so ranks,
no MAE.

  crnn_p99    new_approach flamingo CRNNs (3 seeds, median), p99 of the 2.75-s window counts
              of the recording / mean dev rate p99/N  -- the reference recipe (select.py)
  crnn_mean   same with the mean (activity, for contrast)
  cwr         baseline CWR: sum of ARIA "Greater Flamingo" confidences (>= 0.05, non-overlapping
              3-s windows) per hour / mean dev rate CWR/N (baseline stage-2 features)
  custom_1    not available: no encoder passed gate 1 (WP-303 No-Go)

Sessions (recordist, date, place) hold up to five recordings with the same stated size, so the
bootstrap resamples sessions, and rho is also given on session means. CPU only (GPU is shared).

    ./stated_n.py   -> results/xc_stated_n.csv, results/xc_stated_n_rho.csv
"""
from __future__ import annotations
import importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, torch
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
APPR = HERE.parents[1]
DATA = APPR.parent / "data"
RES = HERE / "results"
_spec = importlib.util.spec_from_file_location("na_crnn", APPR / "new_approach/crnn.py")
NA = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(NA)
DEV = {"dev_aviary_2": 107, "dev_aviary_4": 161, "dev_aviary_5": 52, "dev_aviary_6": 52}
SEEDS = (0, 1, 2)
CLIP = int(2.75 * NA.SR)
AUDIO = [DATA / "synthetic_dev/wav32/flamingo", DATA / "synthetic_flamingo/xeno_canto_32k"]
DET = DATA / "synthetic_flamingo/xc_flamingo_detections.csv"            # all 449 XC flamingo files, ARIA >= 0.05


def audio(rec: str) -> np.ndarray | None:
    for d in AUDIO:
        if (d / f"{rec}.wav").exists():
            x, sr = sf.read(d / f"{rec}.wav", dtype="float32")
            assert sr == NA.SR
            return x.mean(1) if x.ndim == 2 else x
    return None


def windows(x: np.ndarray) -> torch.Tensor:
    """Non-overlapping 2.75-s windows, the aviary clip length; a shorter tail only if it is the only one."""
    n = max(1, len(x) // CLIP)
    x = np.pad(x, (0, max(0, n * CLIP - len(x))))
    return torch.from_numpy(x[:n * CLIP].reshape(n, CLIP).copy())


def crnn_counts(recs: list[str]) -> pd.DataFrame:
    torch.set_num_threads(8)
    nets = []
    for s in SEEDS:
        m = NA.CRNN().eval()
        m.load_state_dict(torch.load(APPR / f"new_approach/models/flamingo_seed{s}/best.pt", map_location="cpu"))
        nets.append(m)
    rows = []
    for r in recs:
        x = audio(r)
        if x is None:
            continue
        w = windows(x)
        with torch.no_grad():
            c = np.stack([torch.cat([m(w[i:i + 64]) for i in range(0, len(w), 64)]).numpy() for m in nets])
        rows += [dict(recording=r, window=i, **{f"seed{s}": c[k, i] for k, s in enumerate(SEEDS)}) for i in range(len(w))]
    return pd.DataFrame(rows)


def dev_rates() -> dict:
    """Per-aviary statistic / N, median over seeds per aviary, then mean over the dev aviaries."""
    out = {}
    for name, f in (("crnn_p99", lambda d: np.percentile(d, 99)), ("crnn_mean", np.mean)):
        v = {a: np.median([f(pd.read_csv(APPR / f"new_approach/models/flamingo_seed{s}/clips_{a}.csv")["count"].values)
                           for s in SEEDS]) for a in DEV}
        out[name] = float(np.mean([v[a] / DEV[a] for a in DEV]))
    b = pd.read_csv(APPR / "baseline/features/stage2_features_aria.csv")
    b = b[b.species == "Greater flamingo"].set_index("aviary").confidence_weighted_rate
    out["cwr"] = float(np.mean([b[a] / DEV[a] for a in DEV]))
    return out


def rho_ci(est: pd.Series, n: pd.Series, ses: pd.Series, B: int = 2000, seed: int = 804) -> tuple:
    ok = est.notna()
    est, n, ses = est[ok], n[ok], ses[ok]
    r = spearmanr(est, n).statistic
    rng, groups, bs = np.random.default_rng(seed), [np.flatnonzero(ses.values == s) for s in ses.unique()], []
    for _ in range(B):
        i = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
        if np.unique(n.values[i]).size > 1 and np.unique(est.values[i]).size > 1:
            bs.append(spearmanr(est.values[i], n.values[i]).statistic)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    m = pd.DataFrame(dict(e=est, n=n, s=ses)).groupby("s").mean()
    return len(est), ses.nunique(), r, lo, hi, spearmanr(m.e, m.n).statistic


def main():
    d = pd.read_csv(DATA / "synthetic_dev/raw/flamingo/xc_details.csv")
    d = d[d.stated_n.notna() & (d.stated_n >= 2)].copy()                   # a size of 1 is no flock
    d["session"] = d.rec.str.casefold() + "|" + d.date.astype(str) + "|" + d["loc"].str.casefold()
    sys.path.insert(0, str(APPR / "archived/custom_1"))
    from synth import Pool                                                   # noqa: E402
    ind = lambda split: {Path(p).name.rsplit("_", 2)[0] for v in Pool.build("flamingo", split).calls.values() for p in v}
    d["custom1_pool"] = np.select([d.recording.isin(ind("train")), d.recording.isin(ind("val"))], ["train", "val"], "none")
    d["crnn_material"] = d.recording.isin(set(pd.read_csv(DATA / "synthetic_flamingo/snippets_flamingo_v2.csv").recording))
    w = crnn_counts(list(d.recording))
    w.to_csv(RES / "xc_stated_n_windows.csv", index=False)
    g = w.groupby("recording")
    per_seed = lambda f: pd.concat([g[f"seed{s}"].apply(f) for s in SEEDS], axis=1).median(1)
    rate = dev_rates()
    d["n_windows"] = d.recording.map(g.size())
    d["p99"] = d.recording.map(per_seed(lambda v: np.percentile(v, 99)))
    d["mean"] = d.recording.map(per_seed(np.mean))
    det = pd.read_csv(DET)
    det = det[(det.Species == "Greater Flamingo") & ((det["Start (s)"] % 3) == 0)]
    det["recording"] = det["File name"].str[:-4]
    hours = d.recording.map(lambda r: (lambda x: np.nan if x is None else len(x) / NA.SR / 3600)(audio(r)))
    d["cwr_raw"] = d.recording.map(det.groupby("recording").Confidence.sum()).fillna(0) / hours
    d["crnn_p99"] = d.p99 / rate["crnn_p99"]
    d["crnn_mean"] = d["mean"] / rate["crnn_mean"]
    d["cwr"] = d.cwr_raw / rate["cwr"]
    d["custom_1"] = np.nan
    cols = ["recording", "stated_n", "regime", "session", "custom1_pool", "crnn_material", "n_windows", "p99", "mean",
            "cwr_raw", "crnn_p99", "crnn_mean", "cwr", "custom_1", "rmk"]
    d[cols].round(3).to_csv(RES / "xc_stated_n.csv", index=False)
    rows = []
    for subset, x in (("all", d), ("not_crnn_material", d[~d.crnn_material]), ("not_custom1_pool", d[d.custom1_pool == "none"])):
        for m in ("crnn_p99", "crnn_mean", "cwr", "custom_1"):
            if x[m].notna().sum() < 3:
                rows.append(dict(method=m, subset=subset, n=int(x[m].notna().sum()),
                                 note="nicht verfügbar (Tor 1 No-Go)" if m == "custom_1" else "zu wenige Aufnahmen"))
                continue
            n, s, r, lo, hi, rs = rho_ci(x[m], x.stated_n, x.session)
            rows.append(dict(method=m, subset=subset, n=n, sessions=s, rho=round(r, 3), ci_lo=round(lo, 3), ci_hi=round(hi, 3),
                             rho_sessions=round(rs, 3), dev_rate=round(rate.get(m, np.nan), 5)))
    t = pd.DataFrame(rows)
    t.to_csv(RES / "xc_stated_n_rho.csv", index=False)
    return d[cols[:-1]], t


if __name__ == "__main__":
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 60):
        for x in main():
            print(x)
