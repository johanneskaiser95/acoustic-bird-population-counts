#!/usr/bin/env python3
"""Mix a split's snippets into (a) Yang-style clip sets and (b) virtual aviaries.

    ./build.py clips <split>       N calls per 3 s clip, N ∈ 0…n_max, for CRNN training (dev)
    ./build.py aviaries <split>    fixed population P, 3 days × N_CLIPS clips, for calibration
                                   (dev) and for testing baseline / rank 1 / new approach (eval, test)

Virtual aviary  x = background + Σ_{k calls} snippet·gain + Σ_{0…3} interference·gain.
Per day two hidden parameters vary so that the mean call count is *not* a function
of P alone — that is the confound the tail statistic is meant to survive:
    a  probability that a clip is active at all         (synchrony / bout structure)
    q  probability that a bird calls in an active clip  (per-bird call rate)
k ~ Binomial(P, q) in active clips, 0 otherwise; E[k] = P·a·q, Var/mean > 1.
Populations are set per split in config.py so calibration and test share as
few values as the integers allow. Files follow the corpus
naming rec_d<day>_HH_MM_SS.wav at 3 s spacing so the baseline's per-hour rates work.
"""
from __future__ import annotations
import json, os, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np, pandas as pd, soundfile as sf

from config import DATA, SEED, SPECIES, SR, sub

DUR = 3.0
REF_RMS = 0.05
VAL_FRAC = 0.1
PER_N = {"train": 150, "val": 10}          # n_max 50 -> 7 650 / 510 clips; n_max 10 -> 1 650 / 110
PER_N_SPARSE = {"train": 700, "val": 50}
N_CLIPS = int(os.environ.get("SYN_NCLIPS", 1000))   # per day; 3 days = 50 min of audio per aviary
DAYS = 3
REGIME = {"chorus": dict(a=(0.3, 0.9), q=(0.05, 0.5)),
          "flock":  dict(a=(0.2, 0.8), q=(0.05, 0.4)),
          "sparse": dict(a=(0.05, 0.4), q=(0.1, 0.6))}


def _load(p):
    y, sr = sf.read(p, dtype="float32")
    assert sr == SR, p
    return y if y.ndim == 1 else y.mean(1)


def _norm(y):
    return y * (REF_RMS / (np.sqrt(np.mean(y ** 2)) + 1e-9))


def _place(canvas, y, rng):
    n = len(canvas)
    if len(y) >= n:
        canvas += y[:n]; return
    on = rng.randrange(0, n - len(y) + 1)
    canvas[on:on + len(y)] += y


def _mix(job):
    dst, bg, calls, interf, seed = job
    rng = random.Random(seed)
    gain = lambda: 10 ** (rng.uniform(-10, 10) / 20)
    x = (_norm(_load(bg)) * gain())[: int(DUR * SR)].copy()
    for c in calls:
        _place(x, _norm(_load(c)) * gain(), rng)
    for u in interf:
        _place(x, _norm(_load(u)) * gain(), rng)
    peak = np.abs(x).max()
    if peak > 0.99:
        x *= 0.99 / peak
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, x.astype(np.float32), SR)
    return len(calls)


def pools(split: str, name: str, rng: random.Random):
    """calls / interference / background for one species, split by recording (calls,
    interference) or by corpus file (background) so nothing crosses train/val."""
    d = DATA[split]
    sn = pd.read_csv(d / "snippets" / name / "snippets.csv")
    calls = [str(d / p) for p in sn.path]; groups = list(sn.recording)
    ip, ig = [], []
    for other in SPECIES:
        if other == name:
            continue
        f = d / "snippets" / other / "snippets.csv"
        if f.exists():
            o = pd.read_csv(f)
            if len(o):
                o = o.sample(min(len(o), 2000), random_state=SEED)
                ip += [str(d / p) for p in o.path]; ig += list(o.recording)
    bg = pd.read_csv(d / "background" / "background.csv")
    bg = bg[~bg.species_present.fillna("").str.contains(SPECIES[name]["aria"], regex=False)]
    bgp = [str(d / p) for p in bg.path]; bgg = list(bg.file)
    return (calls, groups), (ip, ig), (bgp, bgg)


def split_by_group(paths, groups, rng):
    uniq = sorted(set(groups)); rng.shuffle(uniq)
    val = set(uniq[: max(1, int(round(VAL_FRAC * len(uniq))))])
    return ([p for p, g in zip(paths, groups) if g not in val], [p for p, g in zip(paths, groups) if g in val])


# ---------------------------------------------------------------- clip sets
def clips(split: str, only=None) -> None:
    for name, cfg in SPECIES.items():
        if only and name not in only:
            continue
        rng = random.Random(SEED)
        out = sub(split, "clips") / name
        (c, cg), (i, ig), (b, bg) = pools(split, name, rng)
        if not c:
            print(f"  {name}: keine Schnipsel, übersprungen", flush=True); continue
        P = {}
        P["train_calls"], P["val_calls"] = split_by_group(c, cg, rng)
        P["train_interf"], P["val_interf"] = split_by_group(i, ig, rng) if i else ([], [])
        P["train_bg"], P["val_bg"] = split_by_group(b, bg, rng)
        per_n = PER_N_SPARSE if cfg["regime"] == "sparse" else PER_N
        jobs, rows = [], []
        for sp in ("train", "val"):
            idx = 0
            for n in range(cfg["n_max"] + 1):
                for _ in range(per_n[sp]):
                    cs = [rng.choice(P[f"{sp}_calls"]) for _ in range(n)]
                    us = [rng.choice(P[f"{sp}_interf"]) for _ in range(rng.choice([0, 1, 2, 3]))] if P[f"{sp}_interf"] else []
                    dst = out / sp / f"{sp}_{idx:05d}.wav"
                    jobs.append((str(dst), rng.choice(P[f"{sp}_bg"]), cs, us, rng.random()))
                    rows.append({"split": sp, "path": str(dst.relative_to(out)), "count": n, "n_interference": len(us)})
                    idx += 1
        with ProcessPoolExecutor(24) as pool:
            list(pool.map(_mix, jobs, chunksize=32))
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out / "labels.csv", index=False)
        (out / "pools.json").write_text(json.dumps({k: len(v) for k, v in P.items()}, indent=1))
        print(f"  {name:14s} {len(rows):6d} Clips · N ∈ 0…{cfg['n_max']} · Pools {({k: len(v) for k, v in P.items()})}", flush=True)


# ---------------------------------------------------------------- virtual aviaries
def populations(cfg: dict, split: str) -> list[int]:
    return list(cfg["populations"][split])


def aviaries(split: str, only=None) -> None:
    gt, cfgj, labels = [], {}, []
    for name, cfg in SPECIES.items():
        if only and name not in only:
            continue
        rng = random.Random(SEED + hash(name) % 1000)
        (c, _), (i, _), (b, _) = pools(split, name, rng)
        if not c:
            print(f"  {name}: keine Schnipsel, übersprungen", flush=True); continue
        reg = REGIME[cfg["regime"]]
        for P in populations(cfg, split):
            av = f"{name}_N{P:03d}"
            out = sub(split, "aviaries") / av
            jobs = []
            for day in range(1, DAYS + 1):
                a = rng.uniform(*reg["a"]); q = rng.uniform(*reg["q"])
                t0 = 6 * 3600
                for j in range(N_CLIPS):
                    k = int(np.random.default_rng(rng.getrandbits(32)).binomial(P, q)) if rng.random() < a else 0
                    cs = [rng.choice(c) for _ in range(k)]
                    us = [rng.choice(i) for _ in range(rng.choice([0, 0, 1, 2]))] if i else []
                    t = t0 + 3 * j
                    fn = f"rec_d{day}_{t//3600:02d}_{t%3600//60:02d}_{t%60:02d}.wav"
                    jobs.append((str(out / f"d{day}" / fn), rng.choice(b), cs, us, rng.random()))
                    labels.append({"aviary_id": av, "species": cfg["common"], "population": P, "day": day,
                                   "file": fn, "n_calls": k, "active_prob": a, "call_prob": q})
            with ProcessPoolExecutor(24) as pool:
                list(pool.map(_mix, jobs, chunksize=32))
            gt.append({"aviary_id": av, "common_name": cfg["common"], "scientific_name": cfg["sci"], "count": P, "is_target": 1})
            cfgj[av] = {"day_mapping": {f"d{d}": f"2025-01-{d:02d}" for d in range(1, DAYS + 1)},
                        "target_species": [cfg["common"]], "n_files": DAYS * N_CLIPS}
            lab = [l for l in labels if l["aviary_id"] == av]
            print(f"  {av:22s} {len(lab)} Clips · Ø Rufe/Clip je Tag "
                  + " ".join(f"{np.mean([l['n_calls'] for l in lab if l['day']==d]):.2f}" for d in range(1, DAYS + 1)), flush=True)
    root = sub(split, "aviaries"); root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(labels).to_csv(root / "labels.csv", index=False)
    pd.DataFrame(gt).to_csv(root / "ground_truth.csv", index=False)
    (root / "aviary_config.json").write_text(json.dumps(cfgj, indent=1))
    print(f"{len(gt)} virtuelle Volieren · {len(labels)} Clips", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("clips", "aviaries") or sys.argv[2] not in DATA:
        sys.exit("usage: build.py <clips|aviaries> <dev|eval|test> [species ...]")
    {"clips": clips, "aviaries": aviaries}[sys.argv[1]](sys.argv[2], sys.argv[3:] or None)
