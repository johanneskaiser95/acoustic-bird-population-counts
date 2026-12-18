#!/usr/bin/env python3
"""Synthetic individuals: fixed properties + a seed, drawn from distributions measured on real recordings.

Pseudo-individual = one Xeno-Canto recording (as custom_1): its calls share a bird (mostly) and a recording
situation. Measured per species on the train snippets of recordings with >= MIN_CALLS calls:
    voice      log peak frequency and log bandwidth (prepare.py): sd of the true recording means (between, corrected for
               the sampling noise of the means) and the pooled sd inside recordings (within) -- an individual's voice
               is its mean, every call adds the within spread
    repertoire call-type shares per recording: Dirichlet concentration by moments (small = individual preferences)
    duration   log call duration, between/within as for voice
The upper bound caveat: a recording can hold several birds, so 'within' is an upper bound of one bird's spread and
'between' mixes birds with recording conditions.

    $PY scene/individuals.py measure       -> data_gen/archive/results/individuals_variance.csv
    sample_individuals(species, n, cfg, seed) -> DataFrame, one row per individual
"""
from __future__ import annotations
import argparse, hashlib, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

MIN_CALLS = 5
OUT = C.RESULTS / "individuals_variance.csv"


def measure() -> pd.DataFrame:
    d = pd.read_parquet(C.WORK / "snippets.parquet").query("split == 'train'")
    d = d.assign(lf=np.log(d.voice_f), lb=np.log(d.voice_bw), ld=np.log(d.duration))
    rows = []
    for sp, g in d.groupby("species"):
        n = g.recording.value_counts()
        g = g[g.recording.isin(n[n >= MIN_CALLS].index)]
        r = {"species": sp, "recordings": g.recording.nunique(), "calls": len(g)}
        for k in ("lf", "lb", "ld"):
            m = g.groupby("recording")[k]
            r[f"{k}_mean"] = g[k].mean()
            within = np.sqrt((m.var(ddof=1) * (m.size() - 1)).sum() / (len(g) - g.recording.nunique()))
            # the spread of recording means also holds the sampling noise of small recordings (median 4-30 calls):
            # subtract it (one-way random effects, method of moments); measured effect < 1 % for flamingo
            r[f"{k}_between"] = float(np.sqrt(max(m.mean().var(ddof=1) - (within ** 2 / m.size()).mean(), 0.0)))
            r[f"{k}_within"] = within
        shares = pd.crosstab(g.recording, g.call_type, normalize="index").reindex(columns=range(C.N_TYPES), fill_value=0)
        p, v = shares.mean(), shares.var(ddof=1)
        # Dirichlet: var_k = p_k (1 - p_k) / (alpha + 1); one alpha from the average over call types
        ok = (p > 0.02) & (v > 0)
        r["repertoire_alpha"] = float(np.median(p[ok] * (1 - p[ok]) / v[ok] - 1)) if ok.any() else np.nan
        r.update({f"type{k}_share": float(p[k]) for k in range(C.N_TYPES)})
        rows.append(r)
    t = pd.DataFrame(rows).round(4)
    t["voice_ratio"] = (t.lf_between / t.lf_within).round(3)        # > 1: recordings differ more than calls inside one
    C.RESULTS.mkdir(exist_ok=True)
    t.to_csv(OUT, index=False)
    return t


DEFAULTS = {"voice_between": 1.0, "voice_within": 1.0, "repertoire_alpha": None, "duration_between": 1.0,
            "q": 0.2, "a": (0.3, 0.9), "level_db": (-12.0, 0.0)}


def sample_individuals(species: str, n: int, cfg: dict | None = None, seed: int = 0) -> pd.DataFrame:
    """cfg scales the measured spreads (1.0 = as measured); same (species, n, cfg, seed) -> identical rows"""
    cfg = {**DEFAULTS, **(cfg or {})}
    t = pd.read_csv(OUT).set_index("species").loc[species]
    rng = np.random.default_rng(int(hashlib.md5(f"{species}/{seed}".encode()).hexdigest()[:8], 16))
    alpha = cfg["repertoire_alpha"] or t.repertoire_alpha
    base = np.array([t[f"type{k}_share"] for k in range(C.N_TYPES)]) + 1e-3
    rows = []
    for i in range(n):
        rows.append(dict(
            individual=f"{species}_{i:03d}", species=species, seed=int(rng.integers(2 ** 31)),
            voice_f=float(np.exp(t.lf_mean + rng.normal(0, t.lf_between * cfg["voice_between"]))),
            voice_bw=float(np.exp(t.lb_mean + rng.normal(0, t.lb_between * cfg["voice_between"]))),
            voice_f_within=float(t.lf_within * cfg["voice_within"]), voice_bw_within=float(t.lb_within * cfg["voice_within"]),
            duration_factor=float(np.exp(rng.normal(0, t.ld_between * cfg["duration_between"]))),
            **{f"p_type{k}": float(v) for k, v in enumerate(rng.dirichlet(alpha * base / base.sum()))},
            q=float(cfg["q"]), a=float(rng.uniform(*cfg["a"])) if isinstance(cfg["a"], (tuple, list)) else float(cfg["a"]),
            level_db=float(rng.uniform(*cfg["level_db"]))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["measure"])
    ap.parse_args()
    print(measure().to_string(index=False))
