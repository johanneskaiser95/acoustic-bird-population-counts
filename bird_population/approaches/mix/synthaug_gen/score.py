#!/usr/bin/env python3
"""Aviary MAE per generator, species and seed through the reference pipeline, and the frozen contrasts.

    $PY score.py    -> results/runs.csv, results/contrasts.csv
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import pandas as pd

import run as RUN
import arms as AR



def check() -> None:
    rec = json.loads((RUN.HERE / "prereg.json").read_text())
    for f, h in rec["code"].items():
        if hashlib.sha256((RUN.HERE / f).read_bytes()).hexdigest() != h:
            raise SystemExit(f"{f} changed after the freeze")


def scored(gen: str) -> list[dict]:
    RUN.point(gen)
    import evaluate as E
    E.WORK = AR.DATA / "eval"
    rows = []
    for sp in AR.SPECIES:
        name = E.C.name(AR.CONFIG[sp])
        v = AR.DATA / "views" / sp
        v.mkdir(parents=True, exist_ok=True)
        for s in AR.SEEDS[sp]["C"]:
            link = v / f"{sp}_seed{s}"
            if not link.is_symlink():
                link.symlink_to(AR.model_dir(sp, "C", s).resolve(), target_is_directory=True)
            p = E.score(sp, v, (s,), E.WORK / sp / f"seed{s}")[name]
            rows.append(dict(generator=gen, **E.row(sp, "C", s, p)))
        print(gen, sp, "done", flush=True)
    return rows


def old() -> pd.DataFrame:
    """arm A and cfm_g2's arm C, as WP-G-10 froze them"""
    r = pd.read_csv(RUN.HERE.parent / "synthaug_new/results/runs.csv")
    r = r[(r.seed != "system") & r.arm.isin(["A", "C"])].assign(seed=lambda x: x.seed.astype(int))
    r["generator"] = r.arm.map({"A": "real", "C": "cfm_g2"})
    return r


def contrasts(d: pd.DataFrame, rec: dict) -> pd.DataFrame:
    rows = []
    for k, (a, b) in rec["contrasts"].items():
        for sp, g in d.groupby("species"):
            x, y = g[g.generator == a].set_index("seed"), g[g.generator == b].set_index("seed")
            pair = sorted(set(x.index) & set(y.index))
            for split in ("dev", "eval"):
                u, w = x[f"{split}_mae"][pair], y[f"{split}_mae"][pair]
                better = int((u < w).sum())
                rows.append(dict(contrast=k, a=a, b=b, species=sp, split=split, seeds=len(pair), mean_a=u.mean(), mean_b=w.mean(),
                                 delta=(u - w).mean(), sd=(u - w).std(), a_better=better, b_better=int((w < u).sum()),
                                 better=bool(u.mean() < w.mean() and better > len(pair) / 2)))
    return pd.DataFrame(rows)


def main() -> None:
    check()
    rec = json.loads((RUN.HERE / "prereg.json").read_text())
    new = pd.DataFrame([r for g in RUN.GENERATORS for r in scored(g)])
    d = pd.concat([new, old()], ignore_index=True)
    (RUN.HERE / "results").mkdir(exist_ok=True)
    d.to_csv(RUN.HERE / "results/runs.csv", index=False)
    c = contrasts(d, rec)
    c.round(3).to_csv(RUN.HERE / "results/contrasts.csv", index=False)
    print(c.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
