#!/usr/bin/env python3
"""WP-F-10: the analyses of the paper review (REVIEW.md, R8) that need no GPU. Reads only finished results and detector
outputs; everything goes to results/wp_f/WP-F-10/, nothing the paper already uses is overwritten.

    $PY review_analysis.py hier          bootstrap over seeds and calls -> hier.csv
    $PY review_analysis.py multiplicity  Holm and BH per family of comparisons (after hier) -> multiplicity*.csv, rule_hier.csv
    $PY review_analysis.py seeds         every measure per training seed -> seed_table.csv
    $PY review_analysis.py clean         aviary next to clean, with b/e/w counts (after hier) -> clean_column.csv
    $PY review_analysis.py steps         steps until a single-species run reaches the val loss of multi -> steps*.csv, budget.csv
    $PY review_analysis.py kad           KAD next to FD -> kad.csv, kad_compare.csv
    $PY review_analysis.py recall_type   recall and coverage per call type -> recall_type*.csv
    $PY review_analysis.py top1          top-1 labels of Stable Audio 3 -> top1_sa3*.csv
    $PY review_analysis.py all           all of them in this order (with --species and --out: the smoke test)

Why two levels (hier): compare.py averages over seeds first, so the spread between training runs is not in its interval. Here
each draw resamples the seeds, then the calls; calls stay paired across arms because all versions start from the same noise.
Seeds are drawn per arm, because the runs of two arms have nothing in common. multi is one model for all species, so its seed
draw is shared across species in the mean over species, while match and full train one net per species and draw per species.
With 3 seeds the upper level has 10 possible draws and tends to underestimate the spread between runs: a lower bound, not more.

Multiplicity: compare.py and the paper count 32 species x detector verdicts without correction. p comes from the bootstrap
distribution, so B has to reach below 0.05 / 32; the pre-specified rule (8 ARIA tests) stays the primary measure.

KAD: Chung et al. 2025 (arXiv 2502.15602): 100 x unbiased MMD^2, Gaussian kernel, sigma = median pairwise distance in the
reference set, so one kernel per species x source and versions stay comparable. Unit-norm embeddings as in quality.py, so it
stands next to the FD of prdc.csv. It can be negative. The interval is a block jackknife over calls (a bootstrap would put
duplicates into the U-statistic); it holds the seeds fixed, their spread is in the delta_s* columns.

Call types are per species (k-means of archive/prepare.py), so type numbers mean nothing across species.
"""
from __future__ import annotations
import argparse, os, re
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path
import numpy as np, pandas as pd
import config as C
from compare import BAD, verdict

OUT = C.RESULTS / "wp_f/WP-F-10"
ARMS = ("match", "full")
MEAN = "__mean__"
B_DEFAULT = 10_000                       # smallest p = 2 / (B + 1) = 2e-4, well below 0.05 / 32
ALPHA_KAD = 100.0
JK_BLOCKS = 20
SPARSE = 10                              # fewer discordant calls than this: the percentile interval is degenerate (hoopoe)
RARE = 0.10
VER = re.compile(r"^(multi|match|full)_s(\d+)_(g\d+)(?:\+(\w+))?$")
TAG = re.compile(r"^(multi|match|full)(?:_([a-z_]+))?_s(\d+)$")


def parsed(d: pd.DataFrame) -> pd.DataFrame:
    """rows of learned versions only, with arm, seed, g and vocoder ('gl' = the Griffin-Lim of the main experiment)"""
    info = {v: VER.match(v) for v in d.version.unique()}
    d = d[d.version.map(lambda v: info[v] is not None)].copy()
    d["arm"] = d.version.map(lambda v: info[v][1])
    d["seed"] = d.version.map(lambda v: int(info[v][2]))
    d["g"] = d.version.map(lambda v: info[v][3])
    d["vocoder"] = d.version.map(lambda v: info[v][4] or "gl")
    return d


def only(d: pd.DataFrame, species: list[str] | None) -> pd.DataFrame:
    return d if species is None else d[d.species.isin(species)]


# ---------------------------------------------------------------- statistics
def holm(p) -> np.ndarray:
    """Holm-adjusted p values, in the order of p"""
    p = np.asarray(p, float); m = len(p); o = np.argsort(p, kind="stable")
    a = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    r = np.empty(m); r[o] = a
    return r


def bh(p) -> np.ndarray:
    """Benjamini-Hochberg-adjusted p values, in the order of p"""
    p = np.asarray(p, float); m = len(p); o = np.argsort(p, kind="stable")
    a = np.minimum(1.0, np.minimum.accumulate((m / np.arange(1, m + 1) * p[o])[::-1])[::-1])
    r = np.empty(m); r[o] = a
    return r


def p_two_sided(x: np.ndarray) -> float:
    return float(min(1.0, 2 * min((x <= 0).sum() + 1, (x >= 0).sum() + 1) / (len(x) + 1)))


def seed_weights(n_seeds: int, B: int, rng) -> np.ndarray:
    """B x seeds: how much of each draw every seed makes up (seeds drawn with replacement)"""
    idx = rng.integers(0, n_seeds, (B, n_seeds))
    return (idx[:, :, None] == np.arange(n_seeds)).mean(1)


def call_weights(n: int, B: int, rng) -> np.ndarray:
    """B x calls: the same, for calls. A count matrix instead of an index array keeps B x n x seeds out of memory"""
    idx = rng.integers(0, n, (B, n)) + np.arange(B)[:, None] * n
    return np.bincount(idx.ravel(), minlength=B * n).reshape(B, n) / n


def two_level(S: np.ndarray, M: np.ndarray, B: int, rng, wm: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """S, M: calls x seeds of two arms, same calls in the same order. Draws of mean(S) - mean(M): (seeds and calls, calls only).
    The second one is compare.py's bootstrap, on the same call draws"""
    w = call_weights(len(S), B, rng)
    ms, mm = w @ S, w @ M
    wm = seed_weights(M.shape[1], B, rng) if wm is None else wm
    return (ms * seed_weights(S.shape[1], B, rng)).sum(1) - (mm * wm).sum(1), ms.mean(1) - mm.mean(1)


def mmd2u(Krr: np.ndarray, Kff: np.ndarray, Krf: np.ndarray) -> float:
    n, m = len(Krr), len(Kff)
    return float((Krr.sum() - np.trace(Krr)) / (n * (n - 1)) + (Kff.sum() - np.trace(Kff)) / (m * (m - 1)) - 2 * Krf.mean())


def rbf(a: np.ndarray, b: np.ndarray, sigma: float) -> np.ndarray:
    from scipy.spatial.distance import cdist
    return np.exp(-cdist(a, b, "sqeuclidean") / (2 * sigma ** 2))


def median_sigma(real: np.ndarray) -> float:
    from scipy.spatial.distance import pdist
    return float(np.median(pdist(real)))


def jackknife_se(blocks: np.ndarray) -> float:
    return float(np.sqrt((len(blocks) - 1) / len(blocks) * ((blocks - blocks.mean()) ** 2).sum()))


def covered_calls(real: np.ndarray, fake: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """per real call, as quality.prdc_one: inside the k-NN ball of any fake call (recall); a fake call inside its own ball (coverage)"""
    from scipy.spatial.distance import cdist
    d_rf = cdist(real, fake)
    r_real, r_fake = np.sort(cdist(real, real), 1)[:, k], np.sort(cdist(fake, fake), 1)[:, k]
    return (d_rf <= r_fake[None]).any(1), d_rf.min(1) <= r_real


def steps_to_target(log: pd.DataFrame, col: str, target: float) -> float:
    """first logged step with val <= target; NaN if the run never got there (censored, not 'at the end')"""
    hit = log.loc[log[col] <= target, "step"]
    return float(hit.iloc[0]) if len(hit) else float("nan")


# ---------------------------------------------------------------- hierarchical bootstrap
def matrix(g: pd.DataFrame, value: str) -> pd.DataFrame:
    return g.set_index(["name", "seed"])[value].unstack().dropna().astype(float)


def row(keys: dict, arm, value, n, nm, ns, multi, single, h, c, discordant) -> dict:
    lo_c, hi_c, lo_h, hi_h = *np.quantile(c, [0.025, 0.975]), *np.quantile(h, [0.025, 0.975])
    return dict(keys, arm=arm, value=value, n=n, seeds_multi=nm, seeds_single=ns, multi=multi, single=single, delta=single - multi,
                lo_call=lo_c, hi_call=hi_c, p_call=p_two_sided(c), verdict_call=verdict(lo_c, hi_c, BAD[value]),
                lo_hier=lo_h, hi_hier=hi_h, p_hier=p_two_sided(h), verdict_hier=verdict(lo_h, hi_h, BAD[value]),
                discordant=discordant, sparse=discordant < SPARSE)


def hier_table(d: pd.DataFrame, values: list[str], B: int, seed: int = 0) -> pd.DataFrame:
    rng, rows = np.random.default_rng(seed), []
    keys = ["detector", "cond", "source", "g", "vocoder"]
    for k, grp in d.groupby(keys, observed=True):
        mats = {key: g for key, g in grp.groupby(["species", "arm"], observed=True)}
        for value in values:
            for arm in ARMS:
                spp = sorted(s for s, a in mats if a == arm and (s, "multi") in mats)
                if not spp:
                    continue
                pairs = {}
                for s in spp:
                    S, M = matrix(mats[s, arm], value), matrix(mats[s, "multi"], value)
                    both = S.index.intersection(M.index)
                    pairs[s] = S.loc[both].to_numpy(), M.loc[both].to_numpy()
                nm = {M.shape[1] for _, M in pairs.values()}
                assert len(nm) == 1, (k, value, arm, nm)
                nm = nm.pop()
                wm = seed_weights(nm, B, rng)                # one multi model for all species
                hs, cs, single, multi, ns = [], [], [], [], 0
                for s, (S, M) in pairs.items():
                    h, c = two_level(S, M, B, rng, wm)
                    hs.append(h); cs.append(c); single.append(S.mean()); multi.append(M.mean()); ns = S.shape[1]
                    rows.append(row(dict(zip(keys, k), species=s), arm, value, len(S), nm, S.shape[1], multi[-1], single[-1], h, c,
                                    int((S.mean(1) != M.mean(1)).sum())))
                rows.append(row(dict(zip(keys, k), species=MEAN), arm, value, sum(len(S) for S, _ in pairs.values()), nm, ns,
                                float(np.mean(multi)), float(np.mean(single)), np.mean(hs, 0), np.mean(cs, 0),
                                sum(int((S.mean(1) != M.mean(1)).sum()) for S, M in pairs.values())))
    return pd.DataFrame(rows)


def read_clips(species) -> pd.DataFrame:
    d = pd.read_csv(C.RESULTS / "detector_clips.csv.gz", usecols=["detector", "cond", "version", "name", "species", "source", "det", "det_fpr5"],
                    dtype={k: "category" for k in ("detector", "cond", "version", "species", "source")})
    d["version"] = d.version.astype(str)
    return parsed(only(d, species))


def hier(a) -> None:
    det = read_clips(a.species)
    t = hier_table(det, ["det", "det_fpr5"], a.B)
    del det
    met = parsed(only(pd.read_csv(C.RESULTS / "metrics_calls.csv.gz"), a.species)).assign(detector="perch", cond="clean")
    r = pd.concat([t, hier_table(met, ["post_js", "nn"], a.B, seed=1)], ignore_index=True)
    r.round(5).to_csv(a.out / "hier.csv", index=False)
    q = r.query("detector == 'aria' and cond == 'aviary' and source == 'xc' and value == 'det' and species == @MEAN and vocoder == 'gl'")
    print(q[["g", "arm", "seeds_multi", "seeds_single", "delta", "lo_call", "hi_call", "lo_hier", "hi_hier"]].round(3).to_string(index=False))


# ---------------------------------------------------------------- Holm / BH
def adjusted_verdict(p_adj: np.ndarray, delta: np.ndarray, values: pd.Series) -> list[str]:
    bad = values.map(BAD).to_numpy()
    return ["gleich" if p >= 0.05 else ("schlechter" if (x > 0) == (b > 0) else "besser") for p, x, b in zip(p_adj, delta, bad)]


FAMILY = ["value", "g", "vocoder", "arm", "cond", "source"]
VERDICTS = {"ci_call": "verdict_call", "ci_hier": "verdict_hier", "holm_call": "v_holm_call", "bh_call": "v_bh_call",
            "holm_hier": "v_holm_hier", "bh_hier": "v_bh_hier"}


def multiplicity_table(r: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for _, g in r[r.species != MEAN].groupby(FAMILY):
        g = g.copy()
        g["m"] = len(g)
        for lvl in ("call", "hier"):
            for name, f in (("holm", holm), ("bh", bh)):
                g[f"p_{name}_{lvl}"] = f(g[f"p_{lvl}"])
                g[f"v_{name}_{lvl}"] = adjusted_verdict(g[f"p_{name}_{lvl}"].to_numpy(), g.delta.to_numpy(), g.value)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def rule_table(r: pd.DataFrame) -> pd.DataFrame:
    """the pre-specified rule of compare.py (g = 2, Griffin-Lim, XC test, 8 species) on the two-level intervals"""
    r = r[(r.g == "g2") & (r.vocoder == "gl") & (r.source == "xc") & (r.species != MEAN)]
    pick = lambda d, c, v: r[(r.detector == d) & (r.cond == c) & (r.value == v)].set_index(["species", "arm"])
    det, js, nn = pick("aria", "aviary", "det"), pick("perch", "clean", "post_js"), pick("perch", "clean", "nn")
    rows = []
    for key in det.index:
        out = dict(species=key[0], arm=key[1], delta=det.delta[key], lo_hier=det.lo_hier[key], hi_hier=det.hi_hier[key])
        for lvl in ("call", "hier"):
            d, j, n = det[f"verdict_{lvl}"][key], js[f"verdict_{lvl}"][key], nn[f"verdict_{lvl}"][key]
            ok = j != "schlechter" and n != "schlechter"
            out |= {f"det_{lvl}": d, f"js_{lvl}": j, f"nn_{lvl}": n,
                    f"result_{lvl}": "gewinnt" if d == "besser" and ok else "gleichwertig" if d == "gleich" and ok else "verliert"}
        rows.append(out)
    return pd.DataFrame(rows)


def multiplicity(a) -> None:
    r = pd.read_csv(a.out / "hier.csv")
    m = multiplicity_table(r)
    m.round(5).to_csv(a.out / "multiplicity.csv", index=False)
    rows = []
    for k, g in m.groupby(FAMILY):
        out = dict(zip(FAMILY, k), m=len(g))
        for name, col in VERDICTS.items():
            for v in ("besser", "gleich", "schlechter"):
                out[f"{name}_{v}"] = int((g[col] == v).sum())
        rows.append(out)
    c = pd.DataFrame(rows)
    c.to_csv(a.out / "multiplicity_counts.csv", index=False)
    if {"aria", "perch"} <= set(r.detector):
        rule_table(r).round(5).to_csv(a.out / "rule_hier.csv", index=False)
    q = c.query("value == 'det' and vocoder == 'gl' and cond == 'aviary' and source == 'xc'")
    print(q[["g", "arm", "m", "ci_call_besser", "ci_call_schlechter", "holm_call_besser", "holm_call_schlechter", "bh_call_besser",
             "bh_call_schlechter", "holm_hier_besser", "holm_hier_schlechter"]].to_string(index=False))


# ---------------------------------------------------------------- per seed
def seed_long(species) -> pd.DataFrame:
    det = pd.read_csv(C.RESULTS / "detector.csv")
    met = pd.read_csv(C.RESULTS / "metrics.csv").assign(detector="perch", cond="clean")
    pr = pd.read_csv(C.RESULTS / "prdc.csv")
    pr = pr.assign(detector=pr.space + "_emb", cond="clean")
    parts = [(det, ["det_rate", "rate_fpr5", "auc"]), (met, ["fd", "diversity", "post_js"]),
             (pr, ["precision", "recall", "density", "coverage", "fd", "fd_inf"])]
    id_ = ["detector", "cond", "version", "species", "source"]
    return parsed(only(pd.concat([d.melt(id_, m, "measure") for d, m in parts], ignore_index=True), species))


def seed_table(long: pd.DataFrame) -> pd.DataFrame:
    """per species and mean over species: both arms and their difference per seed index (a label, the runs are not paired)"""
    key = ["detector", "cond", "source", "g", "vocoder", "measure"]
    mean = long.groupby([*key, "arm", "seed"], as_index=False).value.mean().assign(species=MEAN)
    d = pd.concat([long, mean], ignore_index=True)
    key = [*key, "species"]
    multi = d[d.arm == "multi"].set_index([*key, "seed"]).value.rename("multi")
    x = d[d.arm.isin(ARMS)].join(multi, on=[*key, "seed"], how="inner")
    x = x.assign(single=x.value, delta=x.value - x.multi)
    w = x.pivot_table(index=[*key, "arm"], columns="seed", values=["multi", "single", "delta"])
    w.columns = [f"{v}_s{s}" for v, s in w.columns]
    dl = w[[c for c in w if c.startswith("delta_")]]
    w = w.assign(seeds=dl.notna().sum(1), delta_mean=dl.mean(1), delta_min=dl.min(1), delta_max=dl.max(1),
                 same_sign=(dl.min(1) > 0) | (dl.max(1) < 0))
    return w.reset_index()


def seeds(a) -> None:
    t = seed_table(seed_long(a.species))
    t.round(5).to_csv(a.out / "seed_table.csv", index=False)
    q = t.query("detector == 'aria' and cond == 'aviary' and source == 'xc' and measure == 'det_rate' and vocoder == 'gl' and species == @MEAN")
    print(q[["g", "arm", "delta_s0", "delta_s1", "delta_s2", "same_sign"]].round(3).to_string(index=False))


# ---------------------------------------------------------------- clean next to aviary
REFS = ("real", "copy_gl", "t2a_a", "t2a_b")


def clean_table(det: pd.DataFrame, hier_: pd.DataFrame) -> pd.DataFrame:
    """rates by condition for the references and the arms, per species and as mean over species (seeds first, then species)"""
    measures = ["det_rate", "rate_fpr5", "auc"]
    key = ["detector", "source", "species", "cond"]
    arms = parsed(det).query("vocoder == 'gl'")
    arms = arms.groupby([*key, "g", "arm"], as_index=False)[measures].mean().rename(columns=dict(arm="group"))
    refs = det[det.version.isin(REFS)].rename(columns=dict(version="group"))[[*key, "group", *measures]]
    refs = refs.merge(pd.DataFrame(dict(g=sorted(arms.g.unique()))), how="cross")
    d = pd.concat([arms, refs], ignore_index=True)
    mean = d.groupby(["detector", "source", "cond", "g", "group"], as_index=False)[measures].mean().assign(species=MEAN)
    d = pd.concat([d, mean], ignore_index=True).melt([*key, "g", "group"], measures, "measure")
    d["col"] = d.group + "_" + d.cond
    w = d.pivot_table(index=["detector", "source", "species", "g", "measure"], columns="col", values="value").reset_index()
    w.columns.name = None
    # b/e/w over the species of a detector, on both intervals
    h = hier_[(hier_.vocoder == "gl") & (hier_.species != MEAN) & hier_.value.isin(["det", "det_fpr5"])]
    h = h.assign(measure=h.value.map(dict(det="det_rate", det_fpr5="rate_fpr5")))
    rows = []
    for k, g in h.groupby(["detector", "source", "g", "measure", "arm", "cond"]):
        out = dict(zip(["detector", "source", "g", "measure"], k[:4]), species=MEAN)
        for lvl in ("call", "hier"):
            out[f"bew_{k[4]}_{k[5]}_{lvl}"] = "/".join(str(int((g[f"verdict_{lvl}"] == v).sum())) for v in ("besser", "gleich", "schlechter"))
        rows.append(out)
    if rows:
        c = pd.DataFrame(rows).groupby(["detector", "source", "g", "measure", "species"], as_index=False).first()
        w = w.merge(c, how="left", on=["detector", "source", "g", "measure", "species"])
    return w


def clean(a) -> None:
    det = only(pd.read_csv(C.RESULTS / "detector.csv"), a.species)
    h = pd.read_csv(a.out / "hier.csv")
    t = clean_table(det, h)
    t.round(5).to_csv(a.out / "clean_column.csv", index=False)
    q = t.query("source == 'xc' and g == 'g2' and measure == 'det_rate' and species == @MEAN")
    cols = [f"{v}_{c}" for v in ("real", "t2a_a", "multi", "match", "full") for c in ("aviary", "clean")]
    print(q[["detector", *cols]].round(2).to_string(index=False))


# ---------------------------------------------------------------- steps to the val loss of multi
def read_runs(root: Path) -> dict[tuple[str, str | None, int], pd.DataFrame]:
    """finished runs as compare.train_runs; other tags (later work packages, set-aside runs) do not belong to the three arms"""
    runs = {}
    for p in sorted(root.glob("*/DONE")):
        m = TAG.match(p.parent.name)
        if m and (m[2] in C.SPECIES or (m[1] == "multi" and m[2] is None)):
            runs[m[1], m[2], int(m[3])] = pd.read_csv(p.parent / "log.csv")
    return runs


def steps_table(runs: dict, n_train: dict) -> pd.DataFrame:
    rows = []
    for (arm, sp, seed), lg in runs.items():
        if arm == "multi" or ("multi", None, seed) not in runs:
            continue
        ml = runs["multi", None, seed]
        col = f"val_{sp}"
        target = float(ml.loc[ml.val.idxmin(), col])
        match = runs.get(("match", sp, seed))
        for tol in (0.0, 0.01):
            reach = steps_to_target(lg, col, target * (1 + tol))
            rows.append(dict(arm=arm, species=sp, seed=seed, n_train=n_train.get(sp), tol=tol, target=target,
                             val_best=float(lg[col].min()), steps=int(lg.step.max()), best_step=int(lg.loc[lg[col].idxmin(), "step"]),
                             steps_reach=reach, steps_match=None if match is None else int(match.step.max())))
    r = pd.DataFrame(rows)
    return r.assign(ratio_reach=r.steps_reach / r.steps_match, ratio_best=r.best_step / r.steps_match,
                    excess=r.val_best / r.target - 1)


def steps_summary(r: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import spearmanr
    rows = []
    for (arm, tol), g in r.groupby(["arm", "tol"]):
        by = g.groupby("species").agg(n_train=("n_train", "first"), reach=("steps_reach", "mean")).dropna()
        rho, p = spearmanr(by.n_train, by.reach) if len(by) > 2 else (np.nan, np.nan)
        rows.append(dict(arm=arm, tol=tol, runs=len(g), never_reached=int(g.steps_reach.isna().sum()),
                         reach_min=g.steps_reach.min(), reach_median=g.steps_reach.median(), reach_max=g.steps_reach.max(),
                         ratio_min=g.ratio_reach.min(), ratio_max=g.ratio_reach.max(), ratio_best_min=g.ratio_best.min(),
                         ratio_best_max=g.ratio_best.max(), spearman_n_train=rho, spearman_p=p))
    return pd.DataFrame(rows)


def budget_table(runs: dict) -> pd.DataFrame:
    """REVIEW M1: what each arm cost in steps and GPU hours over all seeds"""
    b = pd.DataFrame([dict(arm=k[0], species=k[1], seed=k[2], steps=int(lg.step.max()), hours=lg.s.max() / 3600) for k, lg in runs.items()])
    return b.groupby("arm").agg(runs=("steps", "size"), seeds=("seed", "nunique"), steps=("steps", "sum"), hours=("hours", "sum")).reset_index()


def steps(a) -> None:
    runs = read_runs(C.WORK / "models")
    n_train = pd.read_csv(C.RESULTS / "compare.csv").drop_duplicates("species").set_index("species").n_train.to_dict()
    if a.species:
        runs = {k: v for k, v in runs.items() if k[1] is None or k[1] in a.species}
    r = steps_table(runs, n_train)
    r.round(5).to_csv(a.out / "steps.csv", index=False)
    s = steps_summary(r)
    s.round(4).to_csv(a.out / "steps_summary.csv", index=False)
    b = budget_table(runs)
    b.round(2).to_csv(a.out / "budget.csv", index=False)
    print(s.round(3).to_string(index=False)); print(b.round(2).to_string(index=False))


# ---------------------------------------------------------------- embedding sets for KAD and recall
def versions_emb() -> list[str]:
    from quality import versions_default
    return [*versions_default(), *[f"{arm}_s0_g4" for arm in ("multi", "match", "full")], *[f"match_s{s}_g1" for s in C.SEEDS]]


def emb_sets(species):
    """(space, version, species, source, real calls, generated calls, call names); versions without embeddings go to missing"""
    from quality import load_emb, unit
    missing = []

    def gen():
        for space in ("perch", "birdnet"):
            names, real = load_emb(space, "real")
            sp = np.array([f.split("__")[0] for f in names]); so = np.array([f.split("__")[1].split("_")[0] for f in names])
            for v in versions_emb():
                try:
                    fv, ev = load_emb(space, v)
                except FileNotFoundError:
                    missing.append(dict(space=space, version=v))
                    continue
                assert (fv == names).all(), (space, v)
                for s in species or C.SPECIES:
                    for src in ("xc", "inat"):
                        m = (sp == s) & (so == src)
                        if m.sum() >= 20:                   # as quality.prdc
                            yield space, v, s, src, unit(real[m]), unit(ev[m]), names[m]
    return gen(), missing


# ---------------------------------------------------------------- KAD
def block_ids(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).permutation(n) % JK_BLOCKS


def kad_one(real: np.ndarray, fake: np.ndarray, sigma: float, blocks: np.ndarray, Krr: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """KAD and its values with one block of calls left out (the same calls in every version, so differences stay paired)"""
    Krr = rbf(real, real, sigma) if Krr is None else Krr
    Kff, Krf = rbf(fake, fake, sigma), rbf(real, fake, sigma)
    jk = [mmd2u(Krr[np.ix_(k, k)], Kff[np.ix_(k, k)], Krf[np.ix_(k, k)]) for k in (blocks != b for b in range(JK_BLOCKS))]
    return ALPHA_KAD * mmd2u(Krr, Kff, Krf), ALPHA_KAD * np.array(jk)


def kad_compare_table(kads: pd.DataFrame, jk: dict) -> pd.DataFrame:
    """single minus multi per space x source x species x g, seeds averaged; FD next to it"""
    p = parsed(kads)
    rows = []
    for (space, source, sp, g), grp in p.groupby(["space", "source", "species", "g"]):
        mg = grp[grp.arm == "multi"]
        if mg.empty:
            continue
        for arm in ARMS:
            ag = grp[grp.arm == arm]
            if ag.empty:
                continue
            block = lambda x: np.mean([jk[space, v, sp, source] for v in x.version], 0)
            d, se = ag.kad.mean() - mg.kad.mean(), jackknife_se(block(ag) - block(mg))
            lo, hi = d - 1.96 * se, d + 1.96 * se
            by = ag.set_index("seed").kad - mg.set_index("seed").kad
            row_ = dict(space=space, source=source, species=sp, g=g, arm=arm, seeds_multi=len(mg), seeds_single=len(ag),
                        kad_multi=mg.kad.mean(), kad_single=ag.kad.mean(), delta_kad=d, se=se, lo=lo, hi=hi, verdict_kad=verdict(lo, hi, +1),
                        fd_multi=mg.fd.mean(), fd_single=ag.fd.mean(), delta_fd=ag.fd.mean() - mg.fd.mean(),
                        delta_fd_inf=ag.fd_inf.mean() - mg.fd_inf.mean(), **{f"delta_kad_s{s}": x for s, x in by.dropna().items()})
            rows.append(row_)
    r = pd.DataFrame(rows)
    if r.empty:
        return r
    key = ["space", "source", "g", "arm"]
    cols = ["seeds_multi", "seeds_single", "kad_multi", "kad_single", "delta_kad", "fd_multi", "fd_single", "delta_fd", "delta_fd_inf",
            *[c for c in r if c.startswith("delta_kad_s")]]
    m = r.groupby(key)[cols].mean().join(r.groupby(key).se.apply(lambda s: float(np.sqrt((s ** 2).sum()) / len(s)))).reset_index().assign(species=MEAN)
    m = m.assign(lo=m.delta_kad - 1.96 * m.se, hi=m.delta_kad + 1.96 * m.se)
    m["verdict_kad"] = [verdict(lo, hi, +1) for lo, hi in zip(m.lo, m.hi)]
    r = pd.concat([r, m], ignore_index=True)
    return r.assign(same_sign=(np.sign(r.delta_kad) == np.sign(r.delta_fd)).where(r.delta_fd.notna()))     # prdc.csv has no g = 4, no match at g = 1


def kad(a) -> None:
    gen, missing = emb_sets(a.species)
    ref, rows, jk = {}, [], {}
    for space, v, s, so, real, fake, _ in gen:
        if (space, s, so) not in ref:
            sigma = median_sigma(real)
            ref[space, s, so] = sigma, rbf(real, real, sigma), block_ids(len(real))
        sigma, Krr, blocks = ref[space, s, so]
        val, values = kad_one(real, fake, sigma, blocks, Krr)
        jk[space, v, s, so] = values
        rows.append(dict(space=space, version=v, species=s, source=so, n=len(real), sigma=sigma, kad=val, kad_se=jackknife_se(values)))
    pr = pd.read_csv(C.RESULTS / "prdc.csv")[["space", "version", "species", "source", "fd", "fd_inf"]]
    k = pd.DataFrame(rows).merge(pr, how="left", on=["space", "version", "species", "source"])
    k.round(5).to_csv(a.out / "kad.csv", index=False)
    t = kad_compare_table(k, jk)
    t.round(5).to_csv(a.out / "kad_compare.csv", index=False)
    pd.DataFrame(missing, columns=["space", "version"]).to_csv(a.out / "kad_missing.csv", index=False)
    print(t[t.species == MEAN][["space", "source", "g", "arm", "kad_multi", "kad_single", "delta_kad", "lo", "hi", "delta_fd", "same_sign"]].round(3).to_string(index=False))
    if missing:
        print("no embeddings:", pd.DataFrame(missing).groupby("space").version.apply(list).to_dict())


# ---------------------------------------------------------------- recall per call type
def recall_calls(gen, types: pd.Series, k: int) -> pd.DataFrame:
    parts = []
    for space, v, s, so, real, fake, names in gen:
        rec, cov = covered_calls(real, fake, k)
        parts.append(pd.DataFrame(dict(space=space, version=v, species=s, source=so, name=names, recall=rec, coverage=cov)))
    d = pd.concat(parts, ignore_index=True)
    return d.assign(call_type=d.name.map(types).astype(int))


def recall_tables(d: pd.DataFrame, B: int, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """per type: recall and coverage of every arm, single minus multi over seeds and calls (the fake set stays as it is)"""
    rng, rows = np.random.default_rng(seed), []
    size = d[d.version == d.version.iloc[0]].groupby(["space", "species", "source", "call_type"]).size().rename("n")
    tot = size.groupby(["space", "species", "source"]).transform("sum")
    share = (size / tot).rename("share")
    key = ["space", "source", "species", "call_type"]
    for v, g in d[d.version.isin(REFS)].groupby("version"):
        for k, x in g.groupby(key):
            rows.append(dict(zip(key, k), g="", arm=v, seeds=1, recall=x.recall.mean(), coverage=x.coverage.mean()))
    p = parsed(d)
    for k, grp in p.groupby([*key, "g"]):
        arms = dict(tuple(grp.groupby("arm")))
        for arm, x in arms.items():
            out = dict(zip([*key, "g"], k), arm=arm, seeds=x.seed.nunique(), recall=x.recall.mean(), coverage=x.coverage.mean(),
                       **{f"recall_s{s}": y.recall.mean() for s, y in x.groupby("seed")})
            if arm != "multi" and "multi" in arms:
                for value in ("recall", "coverage"):
                    S, M = matrix(x, value), matrix(arms["multi"], value)
                    both = S.index.intersection(M.index)
                    h, _ = two_level(S.loc[both].to_numpy(), M.loc[both].to_numpy(), B, rng)
                    lo, hi = np.quantile(h, [0.025, 0.975])
                    out |= {f"delta_{value}": S.loc[both].to_numpy().mean() - M.loc[both].to_numpy().mean(), f"lo_{value}": lo,
                            f"hi_{value}": hi, f"verdict_{value}": verdict(lo, hi, -1)}
            rows.append(out)
    r = pd.DataFrame(rows).join(size, on=["space", "species", "source", "call_type"]).join(share, on=["space", "species", "source", "call_type"])
    # rare against common types: mean over the calls of a species, then over the species
    x = pd.concat([p, d[d.version.isin(REFS)].assign(arm=lambda y: y.version, g="")], ignore_index=True)
    x = x.join(share, on=["space", "species", "source", "call_type"])
    x["types"] = np.where(x.share < RARE, "rare", "common")
    s = (x.groupby(["space", "source", "g", "arm", "species", "types"])[["recall", "coverage"]].mean().reset_index()
         .groupby(["space", "source", "g", "arm", "types"])[["recall", "coverage"]].mean().reset_index())
    return r, s


def recall_type(a) -> None:
    from quality import K
    types = pd.read_csv(C.RESULTS / "conditions.csv").set_index("name").call_type
    gen, missing = emb_sets(a.species)
    d = recall_calls(gen, types, K)
    d.to_csv(a.out / "recall_type_calls.csv.gz", index=False)
    r, s = recall_tables(d, min(a.B, 2000))
    r.round(4).to_csv(a.out / "recall_type.csv", index=False)
    s.round(4).to_csv(a.out / "recall_type_summary.csv", index=False)
    print(s.query("source == 'xc' and space == 'perch'").pivot_table(index=["g", "arm"], columns="types", values="recall").round(3).to_string())
    if missing:
        print("no embeddings:", pd.DataFrame(missing).groupby("space").version.apply(list).to_dict())


# ---------------------------------------------------------------- top-1 of Stable Audio 3
def is_target(det: str, label: str, sp: str) -> bool:
    from detect import TARGET_LABEL                    # as detect.score
    t = TARGET_LABEL[det](sp)
    return label.startswith(t) if det == "birdnet" else label == t


def top1_tables(labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """labels: detector, cond, version, species, source, top1 ('' = the detector reported nothing)"""
    key = ["detector", "cond", "version", "source", "species"]
    x = labels.assign(top1=labels.top1.astype(str).replace("", "(none)"))
    c = x.groupby([*key, "top1"]).size().rename("count").reset_index().sort_values([*key, "count", "top1"], ascending=[*[True] * 5, False, True])
    c["share"] = c["count"] / c.groupby(key)["count"].transform("sum")
    c["rank"] = c.groupby(key).cumcount() + 1
    c["is_target"] = [is_target(d, t, s) for d, t, s in zip(c.detector, c.top1, c.species)]
    c["any_of_8"] = [any(is_target(d, t, s) for s in C.SPECIES) for d, t in zip(c.detector, c.top1)]
    rows = []
    for k, g in c.groupby(key):
        tgt, heard = g[g.is_target], g[g.top1 != "(none)"]     # "most frequent" among labels: no output is not a label
        top = heard["count"].max() if len(heard) else 0
        rows.append(dict(zip(key, k), n=int(g["count"].sum()), share_target=float(tgt.share.sum()),
                         target_rank=int((heard["count"] > tgt["count"].sum()).sum()) + 1 if len(tgt) else np.nan,
                         target_most_frequent=len(tgt) > 0 and tgt["count"].sum() == top, top_labels_tied=int((heard["count"] == top).sum()),
                         top_label=heard.top1.iloc[0] if len(heard) else "(none)", top_share=float(heard.share.iloc[0]) if len(heard) else 0.0,
                         labels=len(heard), entropy_bits=float(-(g.share * np.log2(g.share)).sum()), share_any_of_8=float(g.share[g.any_of_8].sum()),
                         share_none=float(g.share[g.top1 == "(none)"].sum())))
    return c, pd.DataFrame(rows)


def top1(a) -> None:
    parts = []
    for det in ("aria", "birdnet", "perch", "birdset"):
        for cond in ("clean", "aviary"):
            for v in ("t2a_a", "t2a_b", "real"):
                z = np.load(C.WORK / "det" / det / f"{cond}__{v}.npz")
                f = pd.Series(z["files"]).str.removesuffix(".wav")
                parts.append(pd.DataFrame(dict(detector=det, cond=cond, version=v, species=f.str.split("__").str[0],
                                               source=f.str.split("__").str[1].str.split("_").str[0], top1=z["top1"])))
    labels = only(pd.concat(parts, ignore_index=True), a.species)
    c, s = top1_tables(labels)
    c.round(4).to_csv(a.out / "top1_sa3.csv", index=False)
    s.round(4).to_csv(a.out / "top1_sa3_summary.csv", index=False)
    o = (s.groupby(["detector", "cond", "version", "source"])
         .agg(species=("species", "size"), share_target_mean=("share_target", "mean"), share_target_max=("share_target", "max"),
              species_target_most_frequent=("target_most_frequent", "sum"), share_any_of_8=("share_any_of_8", "mean"),
              share_none=("share_none", "mean")).reset_index())
    o.round(4).to_csv(a.out / "top1_sa3_overall.csv", index=False)
    print(o.query("source == 'xc' and version != 'real'").round(3).to_string(index=False))


# ----------------------------------------------------------------
STEPS = dict(hier=hier, multiplicity=multiplicity, seeds=seeds, clean=clean, steps=steps, kad=kad, recall_type=recall_type, top1=top1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=[*STEPS, "all"])
    ap.add_argument("--B", type=int, default=B_DEFAULT, help="bootstrap draws")
    ap.add_argument("--species", nargs="+", default=None, choices=list(C.SPECIES), help="only these (smoke test)")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name, f in STEPS.items():
        if a.step in (name, "all"):
            print(f"== {name}", flush=True)
            f(a)


if __name__ == "__main__":
    main()
