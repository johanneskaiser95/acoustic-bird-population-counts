#!/usr/bin/env python3
"""WP-N-01: the hand checks of the 2026-11-12 review as files. Everything here is post hoc (nachträglich): it reads frozen result
files, decides nothing, and no prereg verdict depends on it. Seconds of CPU, no models.

Estimator everywhere as stage 3: rate k = mean of feature/N over the calibration (dev) aviaries, prediction = max(round(feature/k), 0).
H1 subsets as prereg.json / synthetic/v5.py (ACTIVITY_SETS; an eval aviary in two subsets of a contrast enters with its mean error).
Self-check: the all-N H1 differences recomputed here from errors.csv, and from v5.h1 on the run folders, must equal hypotheses.csv.

    $PY analysis/review_checks.py     -> results/review_{scene_response,scene_cells,scene_recalibration,interaction_seeds,
                                                         real_vs_synth,reference_draws}.csv
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ABL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ABL / "synthetic"))
import v5  # noqa: E402  (imported, never changed; also puts ablation/ on the path)
import config as C  # noqa: E402
import s3_estimate as S3  # noqa: E402

APPR = ABL.parent
RES = ABL / "results"
SYN = ABL / "synthetic/results"
TMP = APPR / "scripts_tmp_results"
MEAN, P99 = "crnn+plain", "crnn+tail+plain"
REF_TOTAL = 6.33


def scene(path: Path, sp: str = "flamingo") -> pd.DataFrame:
    e = pd.read_csv(path)
    e = e[e.species == sp].copy()
    x = e.aviary.str.extract(r"_N(\d+)_a(\d+)_r(\d+)$").astype(int)
    e["n"], e["activity"], e["rep"] = x[0], x[1] / 100, x[2]
    assert (e.n == e.true_count).all(), "aviary name and true_count disagree"
    return e


def predict(f: pd.DataFrame, cal: pd.Index | None = None) -> pd.DataFrame:
    """stage 3 on eval rows; calibration = dev rows (or the dev rows in `cal`)"""
    dev = f[f.split == "dev"]
    if cal is not None:
        dev = dev[dev.aviary.isin(cal)]
    k = float((dev.feature / dev.n).mean())
    ev = f[f.split == "eval"]
    pred = np.maximum(np.round(ev.feature / k), 0)
    return ev.assign(rate=k, pred=pred, err=(pred - ev.n).abs()).set_index("aviary")


# ------------------------------------------------------------------ 1 scene response
def scene_response(e: pd.DataFrame) -> pd.DataFrame:
    runs = [MEAN, P99, "baseline", "plain"]
    g = e[e.run.isin(runs)]
    m = g.groupby(["run", "n", "activity"]).feature.mean().unstack()           # dev + eval, both repetitions: 4 aviaries per cell
    m.columns = [f"feature_a{int(a * 100):03d}" for a in m.columns]
    m["ratio_a100_a025"] = m.feature_a100 / m.feature_a025
    d = g[g.split == "dev"]
    m["feature_per_bird_dev"] = (d.feature / d.n).groupby([d.run, d.n]).mean()
    m["n_aviaries_per_cell"] = g.groupby(["run", "n", "activity"]).size().groupby(["run", "n"]).min()
    return m.reset_index()


# ------------------------------------------------------------------ 2 cells, main effect, interaction
CELLS = ["baseline", "crnn", "tail", "crnn+tail", MEAN, P99]


def effect_terms(f: pd.DataFrame, metric: str) -> tuple[float, float]:
    """effects.py: main effect of tail (8 on - 8 off), crnn x tail (effect of crnn with tail - without), all other switches averaged"""
    m = f.set_index(list(C.SWITCHES))[metric]
    t, c = m.index.get_level_values("tail"), m.index.get_level_values("crnn")
    main = m[t == 1].mean() - m[t == 0].mean()
    inter = (m[(c == 1) & (t == 1)].mean() - m[(c == 0) & (t == 1)].mean()) - (m[(c == 1) & (t == 0)].mean() - m[(c == 0) & (t == 0)].mean())
    return float(main), float(inter)


def scene_cells() -> pd.DataFrame:
    rows = []
    eff, inter = pd.read_csv(RES / "effects.csv"), pd.read_csv(RES / "interactions.csv")
    for name, path in (("real", RES / "factorial.csv"), ("v5", SYN / "factorial.csv"), ("v5mix", SYN / "v5mix/factorial.csv")):
        f = pd.read_csv(path)
        for sp, g in f.groupby("species", sort=False):
            assert len(g) == 16, (name, sp)
            for cell in CELLS:
                r = g[g.run == cell].iloc[0]
                rows.append(dict(set=name, species=sp, quantity=cell, dev=r.dev_mae, eval=r.eval_mae))
            (md, idv), (me, iev) = effect_terms(g, "dev_mae"), effect_terms(g, "eval_mae")
            rows += [dict(set=name, species=sp, quantity="main_tail", dev=md, eval=me),
                     dict(set=name, species=sp, quantity="interaction_crnn_x_tail", dev=idv, eval=iev)]
            if name == "real":                                                    # same formula as effects.py
                for metric, mv, iv in (("dev_mae", md, idv), ("eval_mae", me, iev)):
                    e0 = eff.query("species == @sp and metric == @metric and switch == 'tail'").main.iloc[0]
                    i0 = inter.query("species == @sp and metric == @metric and a == 'crnn' and b == 'tail'").interaction.iloc[0]
                    assert abs(e0 - mv) < 1e-3 and abs(i0 - iv) < 1e-3, (sp, metric, e0, mv, i0, iv)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 3 recalibration and H1 by N band
BANDS = {"all": lambda n: n > 0, "n_ge_52": lambda n: n >= 52, "n_le_25": lambda n: n <= 25}


def h1_delta(e: pd.DataFrame, band: str, cal_in_band: bool) -> dict[int, tuple[float, float, float, int]]:
    """per contrast: (mae mean, mae p99, p99 - mean, n eval aviaries); rate per activity subset from its dev aviaries"""
    out = {}
    for contrast, sets in v5.ACTIVITY_SETS.items():
        err = {}
        for run in (MEAN, P99):
            f = e[e.run == run]
            per = []
            for s in sets:
                fs = f[f.activity.isin(s)]
                cal = fs[(fs.split == "dev") & BANDS[band](fs.n)].aviary if cal_in_band else None
                per.append(predict(fs, pd.Index(cal) if cal is not None else None).err)
            p = pd.concat(per).groupby(level=0).mean()
            err[run] = p[BANDS[band](e.drop_duplicates("aviary").set_index("aviary").n.reindex(p.index))]
        d = (err[P99] - err[MEAN]).dropna()
        out[contrast] = (float(err[MEAN].mean()), float(err[P99].mean()), float(d.mean()), len(d))
    return out


def scene_recalibration(e: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for run in ("baseline", "plain", "tail+plain", MEAN, P99):
        f = e[e.run == run]
        big = f[(f.split == "dev") & (f.n >= 52)].aviary
        for cal_name, cal in (("prereg_all_dev", None), ("dev_n_ge_52", pd.Index(big))):
            p = predict(f, cal)
            p = p[p.n >= 52]
            rows.append(dict(part="eval_mae_n_ge_52", run=run, calibration=cal_name, contrast="", n_band="n_ge_52",
                             rate=p.rate.iloc[0], mae=p.err.mean(), n_eval_aviaries=len(p)))
    for band in BANDS:
        for cal_in_band in ((False,) if band == "all" else (False, True)):
            for contrast, (ma, mb, d, n) in h1_delta(e, band, cal_in_band).items():
                rows.append(dict(part="h1_p99_minus_mean", run=f"{P99} - {MEAN}", calibration="dev_in_band" if cal_in_band else "prereg_subset_dev",
                                 contrast=f"{contrast}x", n_band=band, mae_mean=ma, mae_p99=mb, delta_p99_minus_mean=d, n_eval_aviaries=n))
    return pd.DataFrame(rows)


def self_check(e: pd.DataFrame) -> None:
    h = pd.read_csv(SYN / "hypotheses.csv").query("hypothesis == 'H1' and species == 'flamingo' and part != 'overall'").set_index("part").delta
    mine = {f"contrast_{c}x": d for c, (_, _, d, _) in h1_delta(e, "all", False).items()}
    C.RUNS = C.ROOT / "data/data_gen/challenge_v5/ablation/runs"                     # v5.point() without its writes
    theirs = {r["part"]: r["delta"] for r in v5.h1(v5.Cells("v5"), "flamingo") if r["part"] != "overall"}
    for part, ref in h.items():
        assert abs(mine[part] - ref) < 1e-3 and abs(theirs[part] - ref) < 1e-3, (part, ref, mine[part], theirs[part])
    print("self-check H1 (all N) = hypotheses.csv:", " / ".join(f"{h[p]:+.3f}" for p in h.index))


# ------------------------------------------------------------------ 4 crnn x tail per counter seed
def interaction_seeds() -> pd.DataFrame:
    s, f = pd.read_csv(RES / "synth_seeds.csv"), pd.read_csv(RES / "factorial.csv")
    rows = []
    for (sp, arm, seed), g in s.groupby(["species", "arm", "seeds"]):
        aria = f[(f.species == sp) & (f.crnn == 0)]
        t = pd.concat([g[aria.columns.intersection(g.columns)], aria[aria.columns.intersection(g.columns)]])
        assert len(t) == 16 and t.run.nunique() == 16, (sp, arm, seed)
        (_, idv), (_, iev) = effect_terms(t, "dev_mae"), effect_terms(t, "eval_mae")
        rows.append(dict(species=sp, arm=arm, seed=seed, interaction_dev=idv, interaction_eval=iev))
    out = pd.DataFrame(rows)
    i = pd.read_csv(RES / "interactions.csv").query("a == 'crnn' and b == 'tail'").pivot(index="species", columns="metric", values="interaction")
    ref = pd.DataFrame(dict(species=i.index, arm="original_seeds_0-2_median", seed=np.nan, interaction_dev=i.dev_mae.values, interaction_eval=i.eval_mae.values))
    return pd.concat([out, ref], ignore_index=True)


# ------------------------------------------------------------------ 5 generated vs real calls, paired over counter seeds
def real_vs_synth() -> pd.DataFrame:
    r = pd.read_csv(APPR / "mix/synthaug_gen/results/seeds/runs.csv").query("species == 'flamingo' and config == @P99")
    real = r[r.generator == "real"].set_index("seed")
    rows = []
    for gen in ("multibudget_s0_g1", "multibudget_s1_g1", "multibudget_s2_g1"):
        g = r[r.generator == gen].set_index("seed")
        for metric in ("dev_mae", "eval_mae"):
            a, b = g[metric], real[metric]
            d = (a - b.reindex(a.index)).dropna()
            n, sd = len(d), d.std(ddof=1)
            hw = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
            va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
            df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
            hw_w = stats.t.ppf(0.975, df) * np.sqrt(va + vb)
            dm = a.mean() - b.mean()
            rows.append(dict(generator=gen, metric=metric, n_pairs=n, seeds=" ".join(map(str, d.index)), mean_gen=a.mean(), mean_real=b.mean(),
                             mean_diff=d.mean(), sd_diff=sd, t_halfwidth=hw, t_lo=d.mean() - hw, t_hi=d.mean() + hw,
                             welch_df=df, welch_halfwidth=hw_w, welch_lo=dm - hw_w, welch_hi=dm + hw_w))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 6 where the reference's 6.33 sits
def reference_draws() -> pd.DataFrame:
    rows = []
    fl = pd.read_csv(RES / "flamingo_flock_seeds.csv")
    fe = fl[fl.split == "eval"].groupby(["run", "seed"]).abs_err.mean().unstack(0)
    fd = fl[fl.split == "dev"].groupby(["run", "seed"]).abs_err.mean().unstack(0)
    vc = pd.read_csv(TMP / "value_check_seeds.csv").query("approach == 'new_approach' and variant == 'main' and mode == 'counter' and split == 'eval'")
    gt = pd.read_csv(APPR / "baseline/repo/eval_ground_truth.csv").set_index(["aviary_id", "common_name"])["count"]
    vc = vc.assign(err=[abs(p - gt[(a, s)]) for p, a, s in zip(vc.pred, vc.aviary, vc.species)])
    vm = vc.groupby(["species", "seed"]).err.mean()
    for seed in fe.index:                                                         # value_check's single-seed flamingo = the ablation's
        assert abs(vm[("Greater flamingo", seed)] - fe.loc[seed, P99]) < 1e-9, seed
    ib = vm.xs("Hadada ibis", level="species")
    for seed in fe.index:
        i = ib.get(seed, np.nan)
        rows.append(dict(kind="single_counter_seed", source="results/flamingo_flock_seeds.csv; value_check_seeds.csv (mode counter)",
                         seed=seed, flamingo_eval_no_flock=fe.loc[seed, P99], flamingo_eval_flock=fe.loc[seed, "crnn+tail"],
                         flamingo_dev_no_flock=fd.loc[seed, P99], flamingo_dev_flock=fd.loc[seed, "crnn+tail"], quelea_eval=0.5, ibis_eval=i,
                         total_eval_no_flock=(fe.loc[seed, P99] + 0.5 + i) / 3))
    rows.append(dict(kind="single_counter_seed_mean", source="results/flamingo_flock_seeds.csv", seed=np.nan,
                     flamingo_eval_no_flock=fe[P99].mean(), flamingo_eval_flock=fe["crnn+tail"].mean(),
                     flamingo_dev_no_flock=fd[P99].mean(), flamingo_dev_flock=fd["crnn+tail"].mean()))
    ca = pd.read_csv(TMP / "compare_all.csv").query("approach == 'new_approach' and variant == 'select_seed'")
    for r in ca.itertuples():                                                     # select.py re-run per seed (selection per seed too)
        rows.append(dict(kind="select_py_single_seed", source="scripts_tmp_results/compare_all.csv (variant select_seed)", seed=int(r.seed),
                         flamingo_eval_no_flock=r.eval_mae_flamingo, quelea_eval=r.eval_mae_quelea, ibis_eval=r.eval_mae_ibis,
                         total_eval_no_flock=(r.eval_mae_flamingo + r.eval_mae_quelea + r.eval_mae_ibis) / 3))
    ss = pd.read_csv(TMP / "seed_spread.csv").query("approach == 'new_approach'").set_index("variant")
    rows.append(dict(kind="reference", source="scripts_tmp_results/seed_spread.csv (select, ensemble seeds 0-2)", seed=np.nan,
                     flamingo_eval_no_flock=ss.loc["select", "eval_mae_flamingo_mean"], quelea_eval=ss.loc["select", "eval_mae_quelea_mean"],
                     ibis_eval=ss.loc["select", "eval_mae_ibis_mean"], total_eval_no_flock=ss.loc["select", "eval_mae_mean"]))
    # three-seed draws: value_check_draws.parquet holds clip multiplicities (clip bootstrap), seed_spread.csv single seeds and
    # ensembles -- neither holds a draw of 3 counter seeds, so the draw columns stay empty for them.
    rows.append(dict(kind="three_seed_draws", source="scripts_tmp_results/value_check_draws.parquet, seed_spread.csv", seed=np.nan,
                     note="not reproducible: no 3-of-10 seed draws in these files"))
    eb = pd.read_csv(APPR / "mix/synthaug_new/results/ensemble_bootstrap.csv")    # the file behind the note (WP-R-02, ensemble.py)
    for pool, g in eb.groupby("pool", sort=False):
        x = g.total_eval.to_numpy()
        rows.append(dict(kind="three_seed_draws", source=f"mix/synthaug_new/results/ensemble_bootstrap.csv (pool {pool})", seed=np.nan,
                         n_draws=len(x), draws_median=np.median(x), draws_p05=np.percentile(x, 5), draws_p95=np.percentile(x, 95),
                         draws_share_le_ref=float((x <= REF_TOTAL + 1e-9).mean()), draws_flamingo_eval_median=g.flamingo_eval.median(),
                         note="1000 random draws without replacement, total = (flamingo + quelea 0.5 + ibis) / 3; not an exact enumeration"))
    return pd.DataFrame(rows)


def main() -> None:
    e = scene(SYN / "errors.csv")
    self_check(e)
    out = {"review_scene_response": scene_response(e), "review_scene_cells": scene_cells(),
           "review_scene_recalibration": scene_recalibration(e), "review_interaction_seeds": interaction_seeds(),
           "review_real_vs_synth": real_vs_synth(), "review_reference_draws": reference_draws()}
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 200):
        for name, t in out.items():
            t.round(4).to_csv(RES / f"{name}.csv", index=False)
            print(f"\n== {name}.csv\n{t.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
