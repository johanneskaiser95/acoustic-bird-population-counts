#!/usr/bin/env python3
"""WP-K-109 (post-hoc): the frozen hadada method on eval with every encoder seed and the WP-K-108 null models.

Eval ran once with seed 1, the seed that looked best on dev. This shows the spread over seeds and
whether encoders that cannot know voices also land near 4 on ~40 windows. Nothing is selected
here; the thresholds come from window_test.py (dev + synthetic only), frozen under the tag
k109_eval_seeds before the first eval window is read.

    ./freeze.py --approach approaches/archived/custom_1 --name k109_eval_seeds --files '*.py' \
        results/hadada/window_test/thresholds.csv results/hadada/encoder.pt 'results/hadada/nodesc_seed*/encoder.pt' \
        results/hadada/cluster.json --meta wp=WP-K-109 posthoc=true
    ./eval_seeds.py            -> results/hadada/eval_seeds.csv
"""
from __future__ import annotations
import importlib.util, json, sys, zlib
import numpy as np, pandas as pd
import config as C
import window_test as W

TAG = "k109_eval_seeds"
EVAL_AV = ["eval_aviary_6", "eval_aviary_7"]                                          # count.py order (one rng)
METHOD_FILES = ["cluster.py", "count.py", "config.py", "model.py", "train.py", "sets.py", "synth.py",
                "results/hadada/encoder.pt", "results/hadada/cluster.json"]
LABEL = "post-hoc (WP-K-109), " + W.LABEL


def freeze_mod():
    spec = importlib.util.spec_from_file_location("freeze", C.HERE / "freeze.py")
    f = importlib.util.module_from_spec(spec); spec.loader.exec_module(f)
    return f


def checks():
    """Own tag must hold, and the method files of the WP-505 freeze must be unchanged."""
    fz = freeze_mod()
    fz.check(C.HERE, TAG, current=["*.py"], log=True)
    old = json.load(open(C.RESULTS / "hadada" / "preregistration.json"))["files"]
    bad = [f for f in METHOD_FILES if fz.sha256(C.HERE / f) != old[f]]
    if bad:
        raise SystemExit(f"frozen WP-505 method files changed: {bad}")


def main():
    checks()                                                                          # before any eval window
    th = pd.read_csv(W.WT / "thresholds.csv").set_index("model")
    z = W.do_embed(EVAL_AV, W.WT / "emb_eval.npz")
    old = {av: np.load(W.OUT / f"real_emb_{av}.npz")["emb"] for av in EVAL_AV}      # the one WP-505 eval run
    diff = {av: float(np.abs(z[f"{av}__T1"] - old[av]).max()) for av in EVAL_AV}
    print("check vs WP-505 eval embeddings", diff, flush=True)
    if max(diff.values()) > 1e-3:
        raise SystemExit("eval windows differ from the WP-505 run")
    rows = []
    for name in th.index:
        fam, seed = th.loc[name, "family"], int(th.loc[name, "seed"])
        variants = {"eigene_Schwelle": th.loc[name, "threshold"]}
        if fam == "trained":
            variants["Schwelle_0.6"] = W.FROZEN_THR                                   # the frozen number itself
        for av in EVAL_AV:
            base = name[0] if name[0] in "TRM" else "T"
            e = z[f"{av}__{base}{seed if base != 'M' else ''}"]
            if fam == "null_c_permuted":
                e = W.permuted(e, seed, 1 + zlib.crc32(av.encode()) % 1000)
            e = W.prep(e, fam == "null_b_mfcc")
            for var, t in variants.items():
                rows.append(dict(model=name, family=fam, seed=seed, variant=var, threshold=t, aviary=av, n_windows=len(e),
                                 estimate=W.counts_at(e, [t])[0]))
    r = pd.DataFrame(rows)
    ev = pd.read_csv(C.HERE.parents[1] / "baseline/repo/eval_ground_truth.csv")           # read after counting
    truth = ev[ev.common_name.str.lower() == "hadada ibis"].set_index("aviary_id")["count"].to_dict()
    r["truth"] = r.aviary.map(truth)
    r["abs_err"] = (r.estimate - r.truth).abs()
    r["label"] = LABEL
    r.to_csv(W.OUT / "eval_seeds.csv", index=False)
    m = r.groupby(["family", "variant", "model"]).abs_err.mean().rename("mae").reset_index()
    fam = m.groupby(["family", "variant"]).mae.agg(["mean", "std", "min", "max", "size"]).round(3)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(r.pivot_table(index=["family", "variant", "model"], columns="aviary", values="estimate"))
        print(m.round(3)); print(fam)


if __name__ == "__main__":
    sys.exit(main())
