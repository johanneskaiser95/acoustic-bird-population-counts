#!/usr/bin/env python3
"""Clip set of one species and arm, mixed by the original builder with the arm's call pool swapped in.

    $PY build.py <species> <arm>        -> data/mix/synthaug/clips/<species>/<arm>/{train,val}[_v2]/, labels[_v2].csv

The builders are imported, not copied. Both read their inputs from one data folder (flamingo: module global SYN,
quelea/ibis: SPECIES[sp]['data']); that folder is pointed at clips/<sp>/<arm>/, which receives the arm's calls.csv as
the snippet table plus the original interference and background tables with absolute paths (pathlib keeps an
absolute right-hand side, so the builders' `base / path` resolves to the original files). Everything else - split,
recipe, seeds - is the builder's. The flamingo builder's workers read SYN from the forked parent, hence the fork check.

Arm A rebuilt this way must equal the original clip set; B and C must equal A in everything but the calls
(count, interferers, background per clip). check() asserts both after every build.
"""
from __future__ import annotations
import argparse, json, multiprocessing as mp, sys
from pathlib import Path
import pandas as pd
import arms as AR
import pools as P


def inputs(sp: str, arm: str):
    s, d = AR.SPECIES[sp], AR.clips_dir(sp, arm)
    d.mkdir(parents=True, exist_ok=True)
    calls = pd.read_csv(AR.pool_dir(sp) / arm / "calls.csv")
    missing = [p for p in calls.path if not Path(p).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} calls of {sp}/{arm} missing (pools.py not finished?), e.g. {missing[0]}")
    absolute = lambda f: (lambda t: t.assign(path=[str(s["orig"] / p) for p in t.path]))(pd.read_csv(s["orig"] / f))
    calls.to_csv(d / s["calls"], index=False)
    absolute("background.csv").to_csv(d / "background.csv", index=False)
    if sp == "flamingo":
        absolute("snippets_interference_v2.csv").to_csv(d / "snippets_interference_v2.csv", index=False)
    return d


def build(sp: str, arm: str) -> None:
    if mp.get_start_method() != "fork":
        raise SystemExit("the builders' workers must inherit the patched data folder (fork start method)")
    d, B = inputs(sp, arm), P.builder(sp)
    if sp == "flamingo":
        B.SYN = d
        B.main()
    else:
        B.SPECIES = {**B.SPECIES, sp: {**B.SPECIES[sp], "data": d}}
        if sp == "quelea":
            # the quelea set on disk was mixed while ibis had no snippets.csv yet (ibis was prepared after it), so
            # its interferers hold no ibis calls; the same absence here reproduces it byte for byte (check())
            B.SPECIES["ibis"] = {**B.SPECIES["ibis"], "data": d / "_ibis_absent"}
        B.main(sp)


def check(sp: str, arm: str) -> dict:
    """the arm's clip set against the original (A) or against the rebuilt A (B, C)"""
    s, sfx = AR.SPECIES[sp], AR.SPECIES[sp]["sfx"]
    lab = pd.read_csv(AR.labels(sp, arm))
    ref = pd.read_csv(s["orig"] / f"labels{sfx}.csv") if arm == "A" else pd.read_csv(AR.labels(sp, "A"))
    bg = lambda t: t.background.map(lambda p: p.rsplit("/", 1)[-1])
    same = {k: bool((lab[k].to_numpy() == ref[k].to_numpy()).all()) for k in ("split", "path", "count", "n_interference")}
    same["background"] = bool((bg(lab) == bg(ref)).all())
    pools = json.loads((AR.clips_dir(sp, arm) / f"pools{sfx}.json").read_text())
    same["pools"] = pools == json.loads((s["orig"] / f"pools{sfx}.json").read_text())
    r = dict(species=sp, arm=arm, clips=len(lab), **same)
    if not (len(lab) == len(ref) and all(same.values())):
        raise SystemExit(f"clip set differs from {'the original' if arm == 'A' else 'arm A'}: {r}")
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("species", choices=list(AR.SPECIES))
    ap.add_argument("arm", choices=AR.ARMS)
    a = ap.parse_args()
    if a.arm != "A" and not AR.labels(a.species, "A").exists():
        sys.exit("build arm A first: B and C are checked against it")
    build(a.species, a.arm)
    print(check(a.species, a.arm))
