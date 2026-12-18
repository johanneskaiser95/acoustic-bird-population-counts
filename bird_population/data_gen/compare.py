#!/usr/bin/env python3
"""WP-E-06: one U-Net per species against one for all eight, by the rule fixed before any learned model generated
(workpackages/open/WP-E-06): per call the value is averaged over the 3 training seeds (g = 2), delta = single - multi,
2 000 bootstrap draws over calls; 'besser' / 'schlechter' = the 95 % interval lies on one side of 0, else 'gleich'.

    $PY compare.py     (after detect.py score and metrics.py)  -> results/compare.csv, results/compare_main.csv,
                                                                  results/compare_guidance.csv

compare.csv: every detector x condition x source x species x arm (match, full) for detection (det, det_fpr5),
post_js and similarity to the nearest training call (nn; higher = closer to a copy).
compare_main.csv: the primary measure (ARIA, aviary, XC test) with the verdict per species.
train_runs.csv: steps, best checkpoint and held-out loss of every training run.
compare_guidance.csv: the same deltas at g = 1, 2, 4 (not fixed in advance: g = 1 flipped the order in seed 0, so g = 1 was
generated for all seeds afterwards; g = 4 exists for seed 0 only).

The WP-F series applies the same rule to any two arms at any guidance, on its own scored tables (detect.py score --out dir,
metrics.py --out dir):

    $PY compare.py pairs --dir results/wp_f/WP-F-05 --pairs multilong@g2:multi@g2 ... [--runs multilong] [--best-g multi full g1 g2 ...]
        -> compare.csv (delta = first - second), compare_main.csv (verdict as in compare_main), summary.csv (means per arm and g),
           train_runs.csv (--runs), compare_best_g.csv (--best-g)

compare_best_g.csv picks each arm's best g on the same calls it then compares, so it describes and does not test.
"""
from __future__ import annotations
import argparse, re
from pathlib import Path
import numpy as np, pandas as pd
import config as C

B = 2000
ARMS = ("match", "full")
BAD = {"det": -1, "det_fpr5": -1, "post_js": +1, "nn": +1}     # direction in which a delta is worse


def seed_mean(d: pd.DataFrame, arm: str, value: str, g: str = "g2") -> pd.Series:
    """mean over the seeds this arm has at guidance g; a call counts only if every one of them generated it"""
    v = [f"{arm}_s{s}_{g}" for s in C.SEEDS if f"{arm}_s{s}_{g}" in set(d.version)]
    g = d[d.version.isin(v)]
    n = g.groupby("name").version.nunique()
    return g[g.name.isin(n[n == len(v)].index)].groupby("name")[value].mean()


def boot(x: np.ndarray, rng) -> tuple[float, float, float]:
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def verdict(lo: float, hi: float, bad: int) -> str:
    if lo > 0 or hi < 0:
        return "schlechter" if (lo > 0) == (bad > 0) else "besser"
    return "gleich"


def deltas(d: pd.DataFrame, keys: list[str], values: list[str], g: str = "g2") -> pd.DataFrame:
    rng, rows = np.random.default_rng(0), []
    for k, grp in d.groupby(keys):
        seeds = {a: sum(f"{a}_s{s}_{g}" in set(grp.version) for s in C.SEEDS) for a in ("multi", *ARMS)}
        for value in values:
            multi = seed_mean(grp, "multi", value, g)
            for arm in ARMS:
                single = seed_mean(grp, arm, value, g)
                both = multi.index.intersection(single.index)
                if not len(both):
                    continue
                m, lo, hi = boot((single[both] - multi[both]).to_numpy(float), rng)
                rows.append(dict(zip(keys, k), arm=arm, value=value, n=len(both), seeds_multi=seeds["multi"],
                                 seeds_single=seeds[arm], multi=float(multi[both].mean()),
                                 single=float(single[both].mean()), delta=m, lo=lo, hi=hi, verdict=verdict(lo, hi, BAD[value])))
    return pd.DataFrame(rows)


def train_runs(arms: tuple = ("multi", *ARMS), out: Path = C.RESULTS) -> pd.DataFrame:
    """one row per run and species: steps, best checkpoint, its validation loss on that species, hours -> train_runs.csv"""
    rows = []
    for p in sorted((C.WORK / "models").glob("*/DONE")):
        t = p.parent.name
        if t.startswith("_"):                                     # set aside, e.g. the first full_hadada_s0 (WP-E-02)
            continue
        lg = pd.read_csv(p.parent / "log.csv")
        b = lg.loc[lg.val.idxmin()]
        arm, seed = t.split("_")[0], int(t.split("_s")[-1])
        if arm not in arms:
            continue
        for sp in (list(C.SPECIES) if "multi" in arm else ["_".join(t.split("_")[1:-1])]):
            rows.append(dict(tag=t, arm=arm, species=sp, seed=seed, steps=int(lg.step.max()), best_step=int(b.step),
                             val=round(b[f"val_{sp}"], 5), hours=round(lg.s.max() / 3600, 2)))
    r = pd.DataFrame(rows)
    r.to_csv(out / "train_runs.csv", index=False)
    return r


def pair_deltas(d: pd.DataFrame, keys: list[str], values: list[str], a: str, ga: str, b: str, gb: str) -> pd.DataFrame:
    """the E-06 rule for arm a at guidance ga against arm b at guidance gb; delta = a - b"""
    rng, rows = np.random.default_rng(0), []
    for k, grp in d.groupby(keys):
        seeds = lambda arm, g: sum(f"{arm}_s{s}_{g}" in set(grp.version) for s in C.SEEDS)
        for value in values:
            ma, mb = seed_mean(grp, a, value, ga), seed_mean(grp, b, value, gb)
            both = ma.index.intersection(mb.index)
            if not len(both):
                continue
            m, lo, hi = boot((ma[both] - mb[both]).to_numpy(float), rng)
            rows.append(dict(zip(keys, k), a=a, ga=ga, b=b, gb=gb, value=value, n=len(both), seeds_a=seeds(a, ga), seeds_b=seeds(b, gb),
                             mean_a=float(ma[both].mean()), mean_b=float(mb[both].mean()), delta=m, lo=lo, hi=hi,
                             verdict=verdict(lo, hi, BAD[value])))
    return pd.DataFrame(rows)


def main_verdicts(r: pd.DataFrame) -> pd.DataFrame:
    """primary measure (ARIA, aviary, XC) with the WP-E-06 verdict of the first arm of each pair, per species"""
    rows = []
    for (a, ga, b, gb, s), g in r.groupby(["a", "ga", "b", "gb", "species"]):
        q = {v: g.query("detector == @dd and cond == @cc and source == 'xc' and value == @v")
             for v, dd, cc in (("det", "aria", "aviary"), ("post_js", "perch", "clean"), ("nn", "perch", "clean"))}
        if any(x.empty for x in q.values()):
            continue
        q = {v: x.iloc[0] for v, x in q.items()}
        ok = q["post_js"].verdict != "schlechter" and q["nn"].verdict != "schlechter"
        rows.append(dict(a=a, ga=ga, b=b, gb=gb, species=s, mean_a=q["det"].mean_a, mean_b=q["det"].mean_b, delta=q["det"].delta,
                         lo=q["det"].lo, hi=q["det"].hi, det=q["det"].verdict, post_js=q["post_js"].verdict, nn=q["nn"].verdict,
                         result="gewinnt" if q["det"].verdict == "besser" and ok else
                                "gleichwertig" if q["det"].verdict == "gleich" and ok else "verliert"))
    return pd.DataFrame(rows)


def best_g(det: pd.DataFrame, a: str, b: str, gs: list[str]) -> pd.DataFrame:
    """a - b, each at its own best g by detection rate: per species, and over the species (their unweighted mean, as the paper)"""
    rng, rows = np.random.default_rng(0), []
    for (dt, cond, src), grp in det.groupby(["detector", "cond", "source"]):
        by = {sp: g for sp, g in grp.groupby("species")}
        means = {x: {sp: {g: seed_mean(gs_, x, "det", g) for g in gs} for sp, gs_ in by.items()} for x in (a, b)}
        rate = {x: {sp: {g: float(m[sp][g].mean()) for g in gs if len(m[sp][g])} for sp in by} for x, m in means.items()}
        for sp in by:
            if not (rate[a][sp] and rate[b][sp]):
                continue
            ga, gb = max(rate[a][sp], key=rate[a][sp].get), max(rate[b][sp], key=rate[b][sp].get)
            both = means[a][sp][ga].index.intersection(means[b][sp][gb].index)
            m, lo, hi = boot((means[a][sp][ga][both] - means[b][sp][gb][both]).to_numpy(float), rng)
            rows.append(dict(detector=dt, cond=cond, source=src, species=sp, a=a, ga=ga, b=b, gb=gb, n=len(both),
                             mean_a=rate[a][sp][ga], mean_b=rate[b][sp][gb], delta=m, lo=lo, hi=hi, verdict=verdict(lo, hi, BAD["det"])))
        pooled = {x: {g: np.mean([rate[x][sp][g] for sp in by]) for g in gs if all(g in rate[x][sp] for sp in by)} for x in (a, b)}
        if not (pooled[a] and pooled[b]):
            continue
        ga, gb = max(pooled[a], key=pooled[a].get), max(pooled[b], key=pooled[b].get)
        draws = []
        for sp in by:
            both = means[a][sp][ga].index.intersection(means[b][sp][gb].index)
            x = (means[a][sp][ga][both] - means[b][sp][gb][both]).to_numpy(float)
            draws.append(x[rng.integers(0, len(x), (B, len(x)))].mean(1))
        draws = np.mean(draws, 0)
        lo, hi = float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))
        rows.append(dict(detector=dt, cond=cond, source=src, species="all", a=a, ga=ga, b=b, gb=gb, n=len(by),
                         mean_a=pooled[a][ga], mean_b=pooled[b][gb], delta=pooled[a][ga] - pooled[b][gb], lo=lo, hi=hi,
                         verdict=verdict(lo, hi, BAD["det"])))
    return pd.DataFrame(rows)


def summary(d: Path) -> pd.DataFrame:
    """means per arm and guidance over seeds and species (XC): detection per detector and condition, the quality measures"""
    group = lambda v: re.sub(r"_s\d_", "_", v)
    det = pd.read_csv(d / "detector.csv").query("source == 'xc'")
    a = det.assign(group=det.version.map(group), col=det.detector + "_" + det.cond).pivot_table(index="group", columns="col", values="det_rate")
    met = pd.read_csv(d / "metrics.csv").query("source == 'xc'")
    b = met.assign(group=met.version.map(group)).groupby("group")[["fd", "diversity", "post_js"]].mean()
    mem = pd.read_csv(d / "memorisation.csv").query("source == 'xc'")
    c = mem.assign(group=mem.version.map(group)).groupby("group")[["nn_median", "nn_median_minus_real"]].mean()
    return a.join(b).join(c)


def pairs(a) -> None:
    det = pd.read_csv(a.dir / "detector_clips.csv.gz")
    met = pd.read_csv(a.dir / "metrics_calls.csv.gz").assign(detector="perch", cond="clean")
    keys = ["detector", "cond", "source", "species"]
    out = []
    for spec in a.pairs:
        x, g1, y, g2 = re.fullmatch(r"(\w+)@([\w.]+):(\w+)@([\w.]+)", spec).groups()
        out += [pair_deltas(det, keys, ["det", "det_fpr5"], x, g1, y, g2), pair_deltas(met, keys, ["post_js", "nn"], x, g1, y, g2)]
    r = pd.concat(out, ignore_index=True)
    n_train = pd.read_parquet(C.INPUT / "snippets.parquet").query("split == 'train'").species.value_counts()
    r["n_train"] = r.species.map(n_train)
    r.round(4).to_csv(a.dir / "compare.csv", index=False)
    m = main_verdicts(r)
    m.round(4).to_csv(a.dir / "compare_main.csv", index=False)
    print(m.round(3).to_string(index=False))
    summary(a.dir).round(4).to_csv(a.dir / "summary.csv")
    if a.runs:
        train_runs(tuple(a.runs), a.dir)
    if a.best_g:
        best_g(det, a.best_g[0], a.best_g[1], a.best_g[2:]).round(4).to_csv(a.dir / "compare_best_g.csv", index=False)


def main() -> None:
    train_runs()
    det = pd.read_csv(C.RESULTS / "detector_clips.csv.gz")
    met = pd.read_csv(C.RESULTS / "metrics_calls.csv.gz")
    a = deltas(det, ["detector", "cond", "source", "species"], ["det", "det_fpr5"])
    b = deltas(met.assign(detector="perch", cond="clean"), ["detector", "cond", "source", "species"], ["post_js", "nn"])
    r = pd.concat([a, b], ignore_index=True)
    n_train = pd.read_parquet(C.INPUT / "snippets.parquet").query("split == 'train'").species.value_counts()
    r["n_train"] = r.species.map(n_train)
    r.round(4).to_csv(C.RESULTS / "compare.csv", index=False)

    rate = det.query("detector == 'aria' and cond == 'aviary' and source == 'xc'")
    ref = rate[rate.version.isin(["real", "copy_gl", "t2a_a", "t2a_b"])].pivot_table(index="species", columns="version", values="det")
    rows = []
    for s in C.SPECIES:
        row = dict(species=s, n_train=int(n_train[s]), **{k: ref.loc[s, k] for k in ref.columns if s in ref.index})
        for arm in ARMS:
            q = {v: r.query("detector == @dd and cond == @cc and source == 'xc' and species == @s and arm == @arm and value == @v")
                 for v, dd, cc in (("det", "aria", "aviary"), ("post_js", "perch", "clean"), ("nn", "perch", "clean"))}
            if any(x.empty for x in q.values()):
                continue
            q = {v: x.iloc[0] for v, x in q.items()}
            row.update({"multi": q["det"].multi, arm: q["det"].single, f"d_{arm}": q["det"].delta,
                        f"ci_{arm}": f"{q['det'].lo:+.3f} .. {q['det'].hi:+.3f}",
                        f"det_{arm}": q["det"].verdict, f"js_{arm}": q["post_js"].verdict, f"nn_{arm}": q["nn"].verdict})
            ok = q["post_js"].verdict != "schlechter" and q["nn"].verdict != "schlechter"
            row[f"result_{arm}"] = ("gewinnt" if q["det"].verdict == "besser" and ok else
                                    "gleichwertig" if q["det"].verdict == "gleich" and ok else "verliert")
        rows.append(row)
    m = pd.DataFrame(rows)
    m.round(3).to_csv(C.RESULTS / "compare_main.csv", index=False)
    print(m.round(3).to_string(index=False))
    gd = pd.concat([pd.concat([deltas(det, ["detector", "cond", "source", "species"], ["det"], g),
                               deltas(met.assign(detector="perch", cond="clean"), ["detector", "cond", "source", "species"],
                                      ["post_js", "nn"], g)]).assign(g=g) for g in ("g1", "g2", "g4")], ignore_index=True)
    gd.round(4).to_csv(C.RESULTS / "compare_guidance.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", nargs="?", choices=["pairs"])
    ap.add_argument("--dir", type=Path)
    ap.add_argument("--pairs", nargs="+")
    ap.add_argument("--runs", nargs="*", help="arms whose training runs go into <dir>/train_runs.csv")
    ap.add_argument("--best-g", nargs="*", help="arm arm g g ...")
    args = ap.parse_args()
    pairs(args) if args.step else main()
