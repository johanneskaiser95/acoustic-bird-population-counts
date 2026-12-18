#!/usr/bin/env python3
"""Virtual aviaries in which the nuisance parameters are controlled one at a time.

v2  q (per-bird call probability) is a species constant; activity a and synchrony
    kappa are drawn per day. Measured afterwards: averaging a over three days left
    an aviary-level activity contrast of only ~1.5 — below the crossover of ~2 at
    which the upper tail starts to beat the mean (see when_tail_wins.py). The run
    therefore sat outside the window where the tail hypothesis claims anything.
v3  a becomes a *site* property, held across all days, spread over A_CONTRAST and
    assigned so it does not correlate with population. Only then is the hypothesis
    actually under test.

    SYN_VARIANT=v2 ./generator_v2.py clips dev            training clip set, N ∈ 0…n_max (raised to 100 for chorus/flock)
    SYN_VARIANT=v2 ./generator_v2.py adapt <eval|test>    small clip set from ADAPT_FRAC of the portal's recordings,
                                                          for portal adaptation of the counters (never used in aviaries)
    SYN_VARIANT=v2 ./generator_v2.py aviaries <split>     virtual aviaries from the remaining recordings

Calling model per clip, in an active clip (probability a, per day):
    c ~ Beta(q·κ, (1−q)·κ)   κ per day, log-uniform: small κ = bursty chorus with
                             moments where nearly every bird calls, large κ = steady
    k ~ Binomial(P, c),  capped at n_max (the cap is counted in labels.csv)
E[k | active] = P·q for every day; the mean over all clips is P·q·a and moves with a
alone, which is the confound the tail statistic is supposed to remove. Whether the
tail also survives κ is now a measured question, not a built-in answer.

The first run (../../archived/experiments/synthetic/, results there) varied q by ×10 per day and
let k exceed the counters' training range — both fixed here; mixer and layout are
imported from that folder unchanged.
"""
from __future__ import annotations
import json, os, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "archived/experiments/synthetic"))
VARIANT = os.environ.get("SYN_VARIANT")
assert VARIANT in ("v2", "v3"), "run with SYN_VARIANT=v2 or v3"
from config import DATA, SEED, SPECIES, sub                       # noqa: E402
from build import DAYS, N_CLIPS, _mix, pools, split_by_group     # noqa: E402

Q = {"chorus": 0.25, "flock": 0.30, "sparse": 0.40}              # species constant
A = {"chorus": (0.3, 0.9), "flock": (0.2, 0.8), "sparse": (0.05, 0.4)}
KAPPA = (2.0, 50.0)                                              # log-uniform per day
A_SITE = {"chorus": 0.45, "flock": 0.45, "sparse": 0.22}         # v3: chosen so the spread fits without clipping
A_CONTRAST = 4.0                                                 # v3: loudest site calls 4x as often as the quietest
N_MAX = {"chorus": 100, "flock": 100, "sparse": 10}
PER_N = {"chorus": {"train": 100, "val": 10}, "flock": {"train": 100, "val": 10}, "sparse": {"train": 700, "val": 50}}
PER_N_ADAPT = {"chorus": {"train": 15, "val": 3}, "flock": {"train": 15, "val": 3}, "sparse": {"train": 100, "val": 20}}
ADAPT_FRAC = 0.15
MIN_RECORDINGS = 10          # fewer recordings in a portal: the species is skipped for that split (hadada on Observation.org: 2)


def site_activity(pops: list[int], regime: str) -> dict[int, float]:
    """v3: one activity per site, spread over A_CONTRAST and held across days.

    Which site gets which activity is chosen to *minimise* the correlation with
    population over all permutations, so the confound is isolated rather than
    partly aliased onto the very quantity being estimated (with 5-7 sites a random
    assignment correlates by ±0.4 easily). Deterministic: first permutation of the
    lexicographic order that attains the minimum.
    """
    from itertools import permutations
    fac = np.geomspace(A_CONTRAST ** -0.5, A_CONTRAST ** 0.5, len(pops))
    lp = np.log(pops)
    best = min(permutations(range(len(pops))), key=lambda o: abs(np.corrcoef(lp, np.log(fac[list(o)]))[0, 1]))
    return {P: float(np.clip(A_SITE[regime] * fac[best[i]], 0.02, 0.98)) for i, P in enumerate(pops)}


def recording_split(split: str, name: str, calls, groups):
    """Deterministic adapt / aviary split by recording; persisted so both builders agree."""
    f = sub(split, "aviaries") / "recording_split.json"; f.parent.mkdir(parents=True, exist_ok=True)
    d = json.loads(f.read_text()) if f.exists() else {}
    if name not in d:
        uniq = sorted(set(groups)); random.Random(SEED + 7).shuffle(uniq)
        d[name] = {"adapt": uniq[: max(1, int(round(ADAPT_FRAC * len(uniq))))]}
        f.write_text(json.dumps(d, indent=1))
    adapt = set(d[name]["adapt"])
    return ([p for p, g in zip(calls, groups) if g in adapt], [p for p, g in zip(calls, groups) if g not in adapt])


def _clipset(split, name, cfg, calls, cgroups, interf, igroups, bg, bgroups, per_n, out):
    rng = random.Random(SEED); n_max = N_MAX[cfg["regime"]]
    P = {}
    P["train_calls"], P["val_calls"] = split_by_group(calls, cgroups, rng)
    P["train_interf"], P["val_interf"] = split_by_group(interf, igroups, rng) if interf else ([], [])
    P["train_bg"], P["val_bg"] = split_by_group(bg, bgroups, rng)
    jobs, rows = [], []
    for spl in ("train", "val"):
        idx = 0
        for n in range(n_max + 1):
            for _ in range(per_n[spl]):
                cs = [rng.choice(P[f"{spl}_calls"]) for _ in range(n)]
                us = [rng.choice(P[f"{spl}_interf"]) for _ in range(rng.choice([0, 1, 2, 3]))] if P[f"{spl}_interf"] else []
                dst = out / spl / f"{spl}_{idx:05d}.wav"
                jobs.append((str(dst), rng.choice(P[f"{spl}_bg"]), cs, us, rng.random()))
                rows.append({"split": spl, "path": str(dst.relative_to(out)), "count": n, "n_interference": len(us)}); idx += 1
    with ProcessPoolExecutor(24) as pool:
        list(pool.map(_mix, jobs, chunksize=32))
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "labels.csv", index=False)
    (out / "pools.json").write_text(json.dumps({k: len(v) for k, v in P.items()}, indent=1))
    print(f"  {name:14s} {len(rows):6d} Clips · N ∈ 0…{n_max} · Rufpool {len(calls)} aus {len(set(cgroups))} Aufnahmen", flush=True)


def clips(split: str, only=None) -> None:
    """dev: full snippet pool. eval/test: only the adapt recordings ('adapt' command)."""
    for name, cfg in SPECIES.items():
        if only and name not in only:
            continue
        (c, cg), (i, ig), (b, bg) = pools(split, name, random.Random(SEED))
        if len(set(cg)) < MIN_RECORDINGS:
            print(f"  {name}: nur {len(set(cg))} Aufnahmen, übersprungen", flush=True); continue
        if split != "dev":
            adapt_c, _ = recording_split(split, name, c, cg)
            keep = set(adapt_c); cg = [g for p, g in zip(c, cg) if p in keep]; c = adapt_c
            # interference: the other species' adapt recordings only
            i2, ig2 = [], []
            for other in SPECIES:
                if other == name:
                    continue
                oc, ocg = pools(split, other, random.Random(SEED))[0]
                if len(set(ocg)) >= MIN_RECORDINGS:
                    oa, _ = recording_split(split, other, oc, ocg); keep = set(oa)
                    i2 += oa; ig2 += [g for p, g in zip(oc, ocg) if p in keep]
            i, ig = i2, ig2
        per_n = PER_N[cfg["regime"]] if split == "dev" else PER_N_ADAPT[cfg["regime"]]
        _clipset(split, name, cfg, c, cg, i, ig, b, bg, per_n, sub(split, "clips") / name)


def aviaries(split: str, only=None) -> None:
    gt, cfgj, labels = [], {}, []
    for name, cfg in SPECIES.items():
        if only and name not in only:
            continue
        rng = random.Random(SEED + hash(name) % 1000); nprng = np.random.default_rng(SEED + hash(name) % 1000)
        (c, cg), (i, ig), (b, _) = pools(split, name, rng)
        if len(set(cg)) < MIN_RECORDINGS:
            print(f"  {name}: nur {len(set(cg))} Aufnahmen, übersprungen", flush=True); continue
        if split != "dev":
            _, c = recording_split(split, name, c, cg)
            i2 = []
            for other in SPECIES:
                if other == name:
                    continue
                oc, ocg = pools(split, other, random.Random(SEED))[0]
                if len(set(ocg)) >= MIN_RECORDINGS:
                    i2 += recording_split(split, other, oc, ocg)[1]
            i = i2
        reg = cfg["regime"]; q = Q[reg]; n_max = N_MAX[reg]
        pops = cfg["populations"][split]
        a_site = site_activity(pops, reg)
        for P in pops:
            av = f"{name}_N{P:03d}"; out = sub(split, "aviaries") / av; jobs = []
            for day in range(1, DAYS + 1):
                a = a_site[P] if VARIANT == "v3" else rng.uniform(*A[reg])
                kappa = float(np.exp(rng.uniform(np.log(KAPPA[0]), np.log(KAPPA[1]))))
                t0 = 6 * 3600
                for j in range(N_CLIPS):
                    k = 0
                    if rng.random() < a:
                        cprob = nprng.beta(q * kappa, (1 - q) * kappa)
                        k = int(nprng.binomial(P, cprob))
                    capped = k > n_max; k = min(k, n_max)
                    cs = [rng.choice(c) for _ in range(k)]
                    us = [rng.choice(i) for _ in range(rng.choice([0, 0, 1, 2]))] if i else []
                    t = t0 + 3 * j; fn = f"rec_d{day}_{t//3600:02d}_{t%3600//60:02d}_{t%60:02d}.wav"
                    jobs.append((str(out / f"d{day}" / fn), rng.choice(b), cs, us, rng.random()))
                    labels.append({"aviary_id": av, "species": cfg["common"], "population": P, "day": day, "file": fn,
                                   "n_calls": k, "capped": int(capped), "active_prob": a, "call_prob": q, "kappa": kappa})
            with ProcessPoolExecutor(24) as pool:
                list(pool.map(_mix, jobs, chunksize=32))
            gt.append({"aviary_id": av, "common_name": cfg["common"], "scientific_name": cfg["sci"], "count": P, "is_target": 1})
            cfgj[av] = {"day_mapping": {f"d{d}": f"2025-01-{d:02d}" for d in range(1, DAYS + 1)}, "target_species": [cfg["common"]], "n_files": DAYS * N_CLIPS}
            lab = [l for l in labels if l["aviary_id"] == av]
            print(f"  {av:22s} Ø Rufe/Clip je Tag " + " ".join(f"{np.mean([l['n_calls'] for l in lab if l['day']==d]):6.2f}" for d in range(1, DAYS + 1))
                  + f" · gekappt {sum(l['capped'] for l in lab)}", flush=True)
    root = sub(split, "aviaries"); root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(labels).to_csv(root / "labels.csv", index=False)
    pd.DataFrame(gt).to_csv(root / "ground_truth.csv", index=False)
    (root / "aviary_config.json").write_text(json.dumps(cfgj, indent=1))
    print(f"{len(gt)} virtuelle Volieren · {len(labels)} Clips", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("clips", "adapt", "aviaries") or sys.argv[2] not in DATA:
        sys.exit("usage: SYN_VARIANT=<v2|v3> generator_v2.py <clips|adapt|aviaries> <dev|eval|test> [species ...]")
    fn = aviaries if sys.argv[1] == "aviaries" else clips
    fn(sys.argv[2], sys.argv[3:] or None)
