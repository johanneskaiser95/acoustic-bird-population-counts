#!/usr/bin/env python3
"""WP-R-02: how much of the reference's 6.33 is the three checkpoints it happened to get?

A system = the reference recipe per species (flamingo CRNN p99 per aviary, ibis CRNN top 1 % per day averaged, quelea baseline
CWR 0.5 throughout -- the reference does not count quelea with the CRNN), the clip statistic taken as the median over a set of
counter seeds, one rate per individual from dev (approaches/ablation stages 2-3). Seed pools: the original checkpoints
(new_approach/models, flamingo 0-9, ibis 0-4) and G-10's retrained arms A (original recipe) and B (half generated calls).

Everything here is after the fact: the single-seed eval numbers are known since G-10. Reported is spread, not a new reference.

    $PY ensemble.py      -> results/ensemble.csv (candidates), results/ensemble_bootstrap.csv (3-seed systems, 1000 draws)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ablation"))
import config as C, s2_aviary as S2, s3_estimate as S3  # noqa: E402

ARMS = Path("/home/johannes/projects/bird_population/data/mix/synthaug/models")
ON = {"flamingo": ("crnn", "tail", "plain"), "ibis": ("crnn", "tail", "days", "plain")}
POOLS = {"orig": lambda sp, s: C.MODELS / f"{sp}_seed{s}", "A": lambda sp, s: ARMS / f"{sp}_A_seed{s}",
         "B": lambda sp, s: ARMS / f"{sp}_B_seed{s}"}
QUELEA_EVAL = 0.5
RES = HERE / "results"


def seeds_of(pool: str, sp: str) -> list[int]:
    return [s for s in range(10) if (POOLS[pool](sp, s) / f"clips_{C.aviaries(sp)[0]}.csv").exists()]


_cache: dict = {}


def stat(pool: str, sp: str, s: int, av: str) -> float:
    k = (pool, sp, s, av)
    if k not in _cache:
        c = pd.read_csv(POOLS[pool](sp, s) / f"clips_{av}.csv")
        d = c.assign(day=c.file.str.split("_").str[1], signal=c["count"].astype(float))
        _cache[k] = S2.aviary_value(d, sp, "crnn", ON[sp])
    return _cache[k]


def system(sp: str, members: list[tuple[str, int]]) -> dict:
    rows = [dict(aviary=av, split=av.split("_")[0], true_count=(C.DEV[sp] | C.EVAL[sp])[av],
                 feature=float(np.median([stat(p, sp, s, av) for p, s in members]))) for av in C.aviaries(sp)]
    e = S3.estimate(pd.DataFrame(rows)).assign(err=lambda x: (x.predicted_count - x.true_count).abs())
    return dict(dev=e[e.split == "dev"].err.mean(), eval=e[e.split == "eval"].err.mean())


def main() -> None:
    cands, rows = {}, []
    for sp in ON:
        o, a, b = ([(p, s) for s in seeds_of(p, sp)] for p in ("orig", "A", "B"))
        cands[sp] = {"original checkpoints 0-2 (= reference)": o[:3], f"original, all {len(o)} seeds": o,
                     f"A, all {len(a)} seeds": a, f"B, all {len(b)} seeds": b, f"A + original ({len(a) + len(o)} seeds)": a + o}
        for name, m in cands[sp].items():
            rows.append(dict(species=sp, candidate=name, seeds=len(m), **system(sp, m)))
    t = pd.DataFrame(rows).round(3)
    RES.mkdir(exist_ok=True)
    t.to_csv(RES / "ensemble.csv", index=False)
    print(t.to_string(index=False))

    rng, boot = np.random.default_rng(0), []
    for pool in ("orig", "A", "B"):
        fl, ib = [(pool, s) for s in seeds_of(pool, "flamingo")], [(pool, s) for s in seeds_of(pool, "ibis")]
        for i in range(1000):
            f = system("flamingo", [fl[j] for j in rng.choice(len(fl), 3, replace=False)])
            b = system("ibis", [ib[j] for j in rng.choice(len(ib), 3, replace=False)]) if len(ib) >= 3 else dict(eval=np.nan, dev=np.nan)
            boot.append(dict(pool=pool, draw=i, flamingo_eval=f["eval"], flamingo_dev=f["dev"], ibis_eval=b["eval"],
                             total_eval=(f["eval"] + QUELEA_EVAL + b["eval"]) / 3))
    bt = pd.DataFrame(boot)
    bt.to_csv(RES / "ensemble_bootstrap.csv", index=False)
    q = bt.groupby("pool")[["flamingo_dev", "flamingo_eval", "total_eval"]].quantile([0.05, 0.5, 0.95]).unstack().round(2)
    print("\n3-seed systems, 1000 draws without replacement (5 / 50 / 95 %):\n" + q.to_string())
    print("\nshare of 3-seed systems at or below the reference's 6.33:", bt.groupby("pool").total_eval.apply(lambda x: round((x <= 6.33 + 1e-9).mean(), 3)).to_dict())


if __name__ == "__main__":
    main()
