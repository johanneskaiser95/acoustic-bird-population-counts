#!/usr/bin/env python3
"""Freeze arms, seeds, evaluation and decision rule before the first counter is trained.

    $PY prereg.py              -> prereg.json (refuses to overwrite; a new freeze means deleting it by hand and
                                  saying why in the WP)
    $PY prereg.py --check      verify the record and the code hashes

The record's sha256 covers its content and the sha256 of every script that decides a number (custom_1/freeze.py,
here without the history machinery). evaluate.py refuses to run unless check() passes.
"""
from __future__ import annotations
import argparse, datetime as dt, hashlib, json
from pathlib import Path
import arms as AR

CODE = ("arms.py", "pools.py", "build.py", "train.py", "infer.py", "evaluate.py")
RULE = ("Per species, an arm X in {B, C} replaces A only if, on the seeds X and A share (paired by seed), the mean "
        "dev-LOO MAE of X is below that of A AND X is strictly better than A on more than half of those seeds. "
        "If B and C both pass, the lower mean dev-LOO MAE wins. Quelea: its reference is the baseline CWR "
        "(dev-LOO 0.50); a passing arm replaces it only if its 3-seed system (median over seeds 0-2) is also below "
        "0.50 on dev. Eval numbers of every arm are reported after the decision is frozen; they decide nothing.")


def content() -> dict:
    return dict(
        wp="WP-G-10",
        arms={"A": "original snippet pool, original recipe, retrained",
              "B": "training-call positions real or generated twin 1:1 (seeded half), clip count and recipe unchanged",
              "C": "every training-call position its generated twin, clip count and recipe unchanged"},
        generator=dict(version=AR.GENERATOR, steps=50, seed=0,
                       conditions="per training call of the clip set's own snippet pool (builder split); recordings "
                                  "in data_gen's test split lend none (twin takes a random allowed call's); no iNat, "
                                  "no aviary audio"),
        validation="val clips identical in all arms (real val calls): early stopping judged on the same real clips",
        seeds={sp: {arm: s for arm, s in v.items()} for sp, v in AR.SEEDS.items()},
        evaluation=dict(pipeline="approaches/ablation stages 1-4, unchanged, model folder as parameter",
                        config={sp: "+".join(on) for sp, on in AR.CONFIG.items()},
                        per_seed="each seed alone (S1 with one seed: the median is that seed)",
                        system="median over seeds 0-2, as the reference",
                        reference={"flamingo": [18.25, 18.0], "ibis": [0.0, 0.5], "quelea_crnn": [93.0, 39.0],
                                   "quelea_cwr": [0.5, 0.5]}),
        decision_rule=RULE,
        decision=dict(metric="dev_mae", pairing="seed", better="strict", majority="> half of paired seeds",
                      quelea_reference_dev=0.50),
        code={f: hashlib.sha256((AR.HERE / f).read_bytes()).hexdigest() for f in CODE},
    )


def digest(c: dict) -> str:
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()


def write(path: Path = AR.PREREG) -> dict:
    if path.exists():
        raise SystemExit(f"{path} exists; it is not overwritten (delete it by hand and record why)")
    c = content()
    rec = dict(created=dt.datetime.now().isoformat(timespec="seconds"), sha256=digest(c), **c)
    path.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return rec


def check(path: Path = AR.PREREG) -> dict:
    if not path.exists():
        raise SystemExit(f"no {path.name}: run prereg.py before any evaluation")
    rec = json.loads(path.read_text())
    c = {k: v for k, v in rec.items() if k not in ("created", "sha256")}
    if digest(c) != rec["sha256"]:
        raise SystemExit(f"{path.name} was edited after it was written")
    now = content()["code"]
    changed = [f for f in CODE if now[f] != c["code"][f]]
    if changed:
        raise SystemExit(f"code changed since the freeze: {changed}")
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    r = check() if a.check else write()
    print(f"prereg {r['sha256'][:12]} from {r['created']}")
