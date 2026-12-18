#!/usr/bin/env python3
"""Does an own approach add real value over the baseline (WP-R-02)? M1-M4 per approach x species.

Why: eval wins of one or two rows sit inside seed and sampling noise (WP-K-107: one flamingo
recipe spans 14.5-41 over counter seeds). A gain counts only if it survives (M1) paired clip
bootstrap and counter seeds, (M2) the best official result of that species, (M3) the ablation
of its own idea, and (M4) shows on dev. Criteria and procedure were written into WP-R-02 at
2026-10-06 18:17, before this file existed. Every eval number here is post-hoc: all methods
are frozen and were evaluated before; nothing below feeds back into a method.

Resampling = custom_8/resample.draw unchanged (clips with replacement within aviary x day),
so the baseline seeds of WP-K-106 (custom_8/results/resample_predictions.csv) are paired with
these. Each seed refits every dev calibration; frozen parts (shapes, rate rows, variants,
checkpoints) stay. Identity (w = 1) must reproduce the frozen predictions (asserted).

    ./value_check.py draws    -> value_check_draws.parquet (multiplicity per clip, seeds 0-9; cache)
    ./value_check.py seeds    -> value_check_seeds.csv (approach x variant x mode x seed x row)
    ./value_check.py report   -> value_check.csv (approach x species: M1-M4, verdict)
"""
from __future__ import annotations
import importlib.util, json, re, sys
from functools import lru_cache
from pathlib import Path
import numpy as np, pandas as pd
from summary_schema import approach_dir

HERE = Path(__file__).resolve().parent
APPR = HERE.parent
ROOT = APPR.parent
MODELS = APPR / "new_approach/models"
DRAWS, SEEDS_CSV, OUT = HERE / "value_check_draws.parquet", HERE / "value_check_seeds.csv", HERE / "value_check.csv"
PREREG = HERE / "value_check_prereg.json"
SEEDS = range(10)
PAT = re.compile(r"rec_(d\d+)_")
FL, QU, IB = "Greater flamingo", "Red-billed quelea", "Hadada ibis"
DEV = {FL: {"dev_aviary_2": 107, "dev_aviary_4": 161, "dev_aviary_5": 52, "dev_aviary_6": 52},
       QU: {"dev_aviary_1": 153, "dev_aviary_3": 61}, IB: {"dev_aviary_2": 6, "dev_aviary_4": 4}}
EVAL = {FL: ("eval_aviary_4", "eval_aviary_8"), QU: ("eval_aviary_1", "eval_aviary_2"), IB: ("eval_aviary_6", "eval_aviary_7")}
KEY = {FL: "flamingo", QU: "quelea", IB: "ibis"}
FLAMINGO_LIKE = ("Greater Flamingo", "American Flamingo", "Chilean Flamingo")


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


freeze = load("freeze", APPR / "archived/custom_1/freeze.py")


@lru_cache(None)
def truth() -> pd.Series:
    """Scoring only; never enters a prediction."""
    ev = pd.read_csv(APPR / "baseline/repo/eval_ground_truth.csv")
    return ev.set_index(["aviary_id", "common_name"])["count"]


# ---------------------------------------------------------------- draws
def draws():
    """Multiplicities from custom_8's pre-registered draw, keyed by file (one ARIA segment per clip)."""
    sys.path.insert(0, str(APPR / "archived/custom_8"))
    freeze.check(APPR / "archived/custom_8", "resample")                     # the draw is the frozen WP-K-106 one
    R = load("c8_resample", APPR / "archived/custom_8/resample.py")
    rows = []
    for av in R.C.DEV + R.C.EVAL:
        for s in SEEDS:
            d = R.draw(av, s)
            rows.append(pd.DataFrame(dict(aviary=av, seed=s, file=[k[0] for k in d], w=np.array(list(d.values()), np.int16))))
        print(av, flush=True)
    d = pd.concat(rows, ignore_index=True)
    assert not d.duplicated(["aviary", "seed", "file"]).any()
    d.to_parquet(DRAWS)
    print(f"-> {DRAWS.name}: {len(d)} rows")


@lru_cache(None)
def weights(av: str, seed) -> dict | None:
    if seed is None:
        return None
    d = pd.read_parquet(DRAWS, filters=[("aviary", "==", av), ("seed", "==", seed)])
    return dict(zip(d.file, d.w.astype(int)))


def w_of(files, av, seed) -> np.ndarray:
    """CRNN/coherence clips without an ARIA row (<= 15 per aviary) keep weight 1."""
    m = weights(av, seed)
    return np.ones(len(files), int) if m is None else np.array([m.get(f, 1) for f in files], int)


# ---------------------------------------------------------------- CRNN features (new_approach, custom_5, custom_7)
@lru_cache(None)
def clips(key: str, k: int, av: str) -> pd.DataFrame:
    d = pd.read_csv(MODELS / f"{key}_seed{k}/clips_{av}.csv")
    d["day"] = d.file.str.extract(PAT)[0]
    return d


def top1pct(x):
    return float(np.sort(x)[-max(1, len(x) // 100):].mean())


STAT = {"p99": lambda x: float(np.percentile(x, 99)), "mean": lambda x: float(np.mean(x)), "top1pct": top1pct}


def crnn(key, av, stat, agg, seed, ks=(0, 1, 2), day=None):
    """Median over counter seeds ks of the clip statistic on the weighted clip multiset;
    agg 'aviary' = over all clips, 'day' = mean over days (or one `day`)."""
    per = []
    for k in ks:
        d = clips(key, k, av)
        x = np.repeat(d["count"].to_numpy(float), w_of(d.file, av, seed))
        dd = np.repeat(d.day.to_numpy(), w_of(d.file, av, seed))
        if agg == "aviary":
            per.append(STAT[stat](x))
        elif day is not None:
            per.append(STAT[stat](x[dd == day]))
        else:
            per.append(float(np.mean([STAT[stat](x[dd == g]) for g in np.unique(dd)])))
    return float(np.median(per))


def rate_rule(v: dict, sp: str):
    """new_approach select.rate_scores: one rate = mean(v/N); LOO on dev, all dev for eval."""
    dev = DEV[sp]
    r = {a: v[a] / n for a, n in dev.items()}
    out = {a: max(int(round(v[a] / np.mean([r[b] for b in dev if b != a]))), 0) for a in dev}
    r_all = float(np.mean(list(r.values())))
    out.update({a: max(int(round(v[a] / r_all)), 0) for a in EVAL[sp]})
    return out


NA_FEAT = {FL: ("p99", "aviary"), IB: ("top1pct", "day")}            # select.py choice (summary.json)
NA_ABL = {FL: ("mean", "aviary"), IB: ("mean", "day")}               # ablation: the mean of the same outputs


def new_approach(seed, ks=(0, 1, 2), species=(FL, IB)):
    rows = []
    for sp in species:
        for var, (st, ag) in (("main", NA_FEAT[sp]), ("abl_mean", NA_ABL[sp])):
            v = {a: crnn(KEY[sp], a, st, ag, seed, ks) for a in [*DEV[sp], *EVAL[sp]]}
            rows += [dict(approach="new_approach", variant=var, species=sp, aviary=a, pred=p) for a, p in rate_rule(v, sp).items()]
    return rows


# ---------------------------------------------------------------- custom_5
@lru_cache(None)
def coh_clips(split: str) -> pd.DataFrame:
    d = pd.read_parquet(APPR / f"archived/custom_5/results/coherence_clips{'_eval' if split == 'eval' else ''}.parquet")
    excl = {"eval_aviary_6": {"d8"}}                                     # custom_5 directions.EXCLUDE_DAYS
    return d[[day not in excl.get(a, ()) for a, day in zip(d.aviary, d.day)]]


@lru_cache(None)
def target_files(av: str) -> frozenset:
    """custom_1 count.target_files(av, flamingo, 0.3): ARIA flamingo-like label, conf >= 0.3."""
    p = APPR / "baseline/detections" / f"{av}_detections.csv"
    d = pd.read_csv(p if p.exists() else APPR / "baseline/detections_eval" / f"{av}_detections.csv")
    return frozenset(d[d.Species.isin(FLAMINGO_LIKE) & (d.Confidence >= 0.3)].File)


def coh_med(av: str, seed) -> float:
    g = coh_clips(av.split("_")[0])
    g = g[(g.aviary == av) & g.file.isin(target_files(av))]
    return float(np.median(np.repeat(g.coh_flamingo.to_numpy(), w_of(g.file, av, seed))))


C5_ROWS = ("dev_aviary_4", "dev_aviary_6")                             # params.json rate_rows (the stereo dev rows)


def custom_5(seed, ks=(0, 1, 2), na_rows=None):
    """Flamingo stereo rows: p99 / MSC / rate; dev_2, dev_5 fall back to the reference (new_approach)."""
    n = DEV[FL]
    v = {a: crnn("flamingo", a, "p99", "aviary", seed, ks) for a in [*C5_ROWS, *EVAL[FL]]}
    rows = []
    for var, c in (("main", {a: coh_med(a, seed) for a in v}), ("abl_coh1", {a: 1.0 for a in v})):
        r = {a: v[a] / c[a] / n[a] for a in C5_ROWS}
        pred = {a: max(int(round(v[a] / c[a] / r[b])), 0) for a, b in zip(C5_ROWS, C5_ROWS[::-1])}
        pred |= {a: max(int(round(v[a] / c[a] / np.mean(list(r.values())))), 0) for a in EVAL[FL]}
        pred |= {a: na_rows[a] for a in ("dev_aviary_2", "dev_aviary_5")}
        rows += [dict(approach="custom_5", variant=var, species=FL, aviary=a, pred=p) for a, p in pred.items()]
    return rows


# ---------------------------------------------------------------- custom_7
CUR = load("c7_curves", APPR / "archived/custom_7/curves.py")
C7 = {FL: ("power", ("p99", "aviary")), IB: ("affine", ("top1pct", "day"))}  # main curve, feature (curves.SPECIES)


@lru_cache(None)
def c7_shape(sp: str, curve: str) -> tuple[float, float]:
    s = pd.read_csv(APPR / "archived/custom_7/results/shape_fit.csv")
    r = s[(s.target == sp) & (s.main) & (s.curve == curve)].iloc[0]
    return float(r.theta), float(r.cap)


def c7_predict(curve, f_train, n_train, f, sp):
    th, K = c7_shape(sp, curve)
    s, _ = CUR.fit_scale(curve, np.asarray(f_train, float), np.asarray(n_train, float), th, K)
    return float(np.round(CUR.predict(curve, f, th, s, K)))


def custom_7(seed, ks=(0, 1, 2), species=(FL, IB)):
    rows = []
    for sp in species:
        main, (st, ag) = C7[sp]
        dev = DEV[sp]
        v = {a: crnn(KEY[sp], a, st, ag, seed, ks) for a in [*dev, *EVAL[sp]]}
        for var, curve in (("main", main), ("abl_lin0", "lin0")):
            for a in dev:
                o = [b for b in dev if b != a]
                rows.append(dict(approach="custom_7", variant=var, species=sp, aviary=a,
                                 pred=c7_predict(curve, [v[b] for b in o], [dev[b] for b in o], v[a], sp)))
            for a in EVAL[sp]:
                rows.append(dict(approach="custom_7", variant=var, species=sp, aviary=a,
                                 pred=c7_predict(curve, [v[b] for b in dev], list(dev.values()), v[a], sp)))
    return rows


# ---------------------------------------------------------------- custom_3
@lru_cache(None)
def c3():
    sys.path.insert(0, str(APPR / "archived/custom_3"))
    import features as F3, model as M3          # noqa: E402  (custom_3's own modules, read-only)
    return F3, M3


@lru_cache(None)
def c3_meta():
    d = pd.read_csv(APPR / "archived/custom_3/features_all_species.csv").query("level == 'aviary'")
    e = pd.read_csv(APPR / "archived/custom_3/results/eval/features_eval.csv").query("level == 'aviary' and is_target == 1")
    return d.reset_index(drop=True), e.reset_index(drop=True)


@lru_cache(None)
def c3_clips(av: str):
    """Per clip: file, duration and the max confidence of each pair's labels (features.conf_per_clip)."""
    F3, _ = c3()
    seg, det = F3.clips(av)
    d, e = c3_meta()
    pairs = pd.concat([d, e])
    out = {}
    for r in pairs[pairs.aviary == av].itertuples():
        out[r.species] = F3.conf_per_clip(seg, det, r.aria_labels.split(";"))
    return seg.File.to_numpy(), (seg.t1 - seg.t0).to_numpy(), out


def c3_features(seed) -> tuple[pd.DataFrame, pd.DataFrame]:
    d, e = (x.copy() for x in c3_meta())
    for t in (d, e):
        for i, r in t.iterrows():
            files, dur, conf = c3_clips(r.aviary)
            w = w_of(files, r.aviary, seed)
            hours = max(float((w * dur).sum()) / 3600, 1e-8)
            t.loc[i, ["n_clips", "audio_hours", "cwr"]] = [w.sum(), hours, float((w * conf[r.species]).sum()) / hours]
    return d, e


def custom_3(seed):
    _, M3 = c3()
    d, e = c3_features(seed)
    e = e.assign(count=np.nan)
    rows = []
    for var, p in (("main", M3.predict(M3.fit(d, "C", "b", "G"), e)), ("abl_c0", M3.baseline_logic(d, e))):
        rows += [dict(approach="custom_3", variant=var, species=s, aviary=a, pred=float(np.round(x)))
                 for a, s, x in zip(e.aviary, e.species, p.pred)]
    return rows


# ---------------------------------------------------------------- seeds
def frozen_identity(rows: pd.DataFrame):
    """w = 1 must give the frozen predictions of every approach."""
    pr = lambda name: pd.read_csv(approach_dir(name) / "predictions.csv")
    got = rows.set_index(["approach", "variant", "aviary", "species"]).pred
    ref = {("new_approach", "main"): pr("new_approach").query("variant == 'select' and level == 'aviary'"),
           ("custom_5", "main"): pr("custom_5").query("variant == 'main'"),
           ("custom_7", "main"): pr("custom_7").query("variant == 'main'"),
           ("custom_7", "abl_lin0"): pr("custom_7").query("variant == 'curve_lin0'"),
           ("custom_3", "main"): pr("custom_3").query("variant == 'C-b-G' and split == 'eval'"),
           ("custom_3", "abl_c0"): pr("custom_3").query("variant == 'c0' and split == 'eval'")}
    n = 0
    for (ap, var), t in ref.items():
        for r in t.itertuples():
            k = (ap, var, r.aviary_id, r.species)
            if k in got.index:
                assert got[k] == r.predicted_count, (k, got[k], r.predicted_count); n += 1
    na = json.loads((APPR / "new_approach/summary.json").read_text())["rows"]
    for r in na:
        k = ("new_approach", "main", r["aviary_id"], r["species"])
        if k in got.index:
            assert got[k] == r["pred"], (k, got[k], r["pred"]); n += 1
    print(f"identity: {n} frozen predictions reproduced", flush=True)


def one(seed, ks=(0, 1, 2), approaches=("new_approach", "custom_5", "custom_7", "custom_3"), species=(FL, IB)):
    rows = new_approach(seed, ks, species)
    na = {r["aviary"]: r["pred"] for r in rows if r["species"] == FL and r["variant"] == "main"}
    if "custom_5" in approaches:
        rows += custom_5(seed, ks, na)
    if "custom_7" in approaches:
        rows += custom_7(seed, ks, species)
    if "custom_3" in approaches:
        rows += custom_3(seed)
    return rows


def seeds():
    freeze.check(HERE, path=PREREG, log=True)
    for ap, tag in (("custom_5", "main"), ("custom_7", "eval"), ("custom_3", "eval"), ("custom_8", "resample")):
        try:                                                             # the methods are still the frozen ones
            freeze.check(approach_dir(ap), tag)
        except freeze.Unfrozen as e:                                     # custom_5: custom_1/count.py changed later (WP-K-108);
            print(f"WARNING {e}\n  -> binding check is frozen_identity() below", flush=True)   # not used here
    out = []
    ident = pd.DataFrame(one(None))
    frozen_identity(ident)
    out.append(ident.assign(mode="resample", seed=-1))
    for s in SEEDS:
        out.append(pd.DataFrame(one(s)).assign(mode="resample", seed=s))
        print(f"resample seed {s}", flush=True)
    for k in range(10):                                                  # counter seeds: one checkpoint, no resampling
        rows = one(None, (k,), ("new_approach", "custom_5", "custom_7"), (FL, IB) if k < 5 else (FL,))
        out.append(pd.DataFrame(rows).assign(mode="counter", seed=k))
        print(f"counter seed {k}", flush=True)
    p = pd.concat(out, ignore_index=True)
    p["split"] = np.where(p.aviary.str.startswith("dev"), "dev", "eval")
    p.to_csv(SEEDS_CSV, index=False)
    print(f"-> {SEEDS_CSV.name}: {len(p)} rows")


# ---------------------------------------------------------------- report
BASE_EVAL = {FL: 73.0, QU: 0.5, IB: 2.0}                                 # baseline, own reproduction
BASE_DEV = {FL: 27.00, QU: 0.50, IB: 0.00}
OFFICIAL = {FL: (20.00, "Rang 1 Yang"), QU: (1.50, "Baseline"), IB: (3.00, "Rang 1/3, Baseline")}


def mae(p: pd.DataFrame) -> pd.DataFrame:
    """Eval species MAE per (approach, variant, mode, seed, species); truth only here."""
    e = p[p.split == "eval"].copy()
    e["err"] = [abs(x - truth()[(a, s)]) for x, a, s in zip(e.pred, e.aviary, e.species)]
    return e.groupby(["approach", "variant", "mode", "seed", "species"]).err.mean().rename("mae").reset_index()


def baseline_resample() -> pd.Series:
    b = pd.read_csv(APPR / "archived/custom_8/results/resample_predictions.csv")
    b = b[(b.variant == "baseline") & (b.flock_sample == "fixed") & (b.split == "eval")]
    return b.groupby(["seed", "species"]).abs_err.mean()


def dev_days_ibis() -> pd.DataFrame:
    """M4 for ibis: every dev day predicted with the calibration of the other dev aviary."""
    f = pd.read_csv(APPR / "archived/custom_3/features_all_species.csv").query("species == @IB")
    dev, rows = DEV[IB], []
    for a in dev:
        b = next(x for x in dev if x != a)
        av_b = f[(f.aviary == b) & (f.level == "aviary")].iloc[0]
        days = f[(f.aviary == a) & (f.level == "day")]
        fv = lambda x, day=None: crnn("ibis", x, "top1pct", "day", None, day=day)
        th, K = c7_shape(IB, "affine")
        s7, _ = CUR.fit_scale("affine", np.array([fv(b)]), np.array([dev[b]], float), th, K)
        _, M3 = c3()
        full = c3_meta()[0]
        m3 = M3.fit(full[full.aviary != a], "C", "b", "G")
        p3 = M3.predict(m3, days).pred.round()
        for (i, r), x3 in zip(days.iterrows(), p3):
            v = fv(a, r.day)
            pred = dict(baseline=max(round(r.bout_rate / (av_b.bout_rate / dev[b])), 0),
                        new_approach=max(round(v / (fv(b) / dev[b])), 0),
                        custom_7=float(np.round(CUR.predict("affine", v, th, s7, K))), custom_3=float(x3))
            rows += [dict(aviary=a, day=r.day, approach=k, pred=x, err=abs(x - dev[a])) for k, x in pred.items()]
    return pd.DataFrame(rows)


def report():
    p = pd.read_csv(SEEDS_CSV)
    m = mae(p)
    bs = baseline_resample()
    ca = pd.read_csv(HERE / "compare_all.csv")
    days = dev_days_ibis()
    day_mae = days.groupby("approach").err.mean()
    day_mae["custom_5"] = day_mae["new_approach"]                        # custom_5 ibis = reference fallback
    day_mae["custom_8"] = day_mae["baseline"]                            # custom_8 ibis = baseline detections
    c8 = pd.read_csv(APPR / "archived/custom_8/results/resample_summary.csv").query("split == 'eval' and flock_sample == 'fixed'")
    c1 = pd.read_csv(APPR / "archived/custom_1/results/hadada/eval_seeds.csv")
    rows = []

    def ca_val(ap, var, col):
        r = ca[(ca.approach == ap) & (ca.variant == var) & ca.seed.isna()]
        return float(r[col].iloc[0])

    MAIN = {"new_approach": "select", "custom_5": "main", "custom_7": "main", "custom_3": "C-b-G", "custom_8": "target_legal",
            "custom_1": None}
    COL = {FL: "flamingo", QU: "quelea", IB: "ibis"}
    OWN = {("new_approach", FL), ("new_approach", IB), ("custom_5", FL), ("custom_7", FL), ("custom_7", IB),
           ("custom_3", FL), ("custom_3", QU), ("custom_3", IB), ("custom_8", FL), ("custom_1", IB)}
    for ap in MAIN:
        for sp in (FL, QU, IB):
            r = dict(approach=ap, species=sp, own_idea=(ap, sp) in OWN)
            if ap == "custom_1" and sp != IB:
                rows.append(r | dict(verdict="n. a.", note="Flamingo No-Go (Tor 1)" if sp == FL else "nicht gebaut"))
                continue
            if ap == "custom_1":
                r |= c1_row(c1)
            else:
                r["eval_main"] = ca_val(ap, MAIN[ap], f"eval_mae_{COL[sp]}")
                r["dev_main"] = ca_val(ap, MAIN[ap], f"dev_loo_mae_{COL[sp]}")
                src = "new_approach" if (ap, sp) == ("custom_5", IB) else ap          # custom_5 ibis = reference fallback
                g = m[(m.approach == src) & (m.variant == "main") & (m.species == sp)]
                rs = g[(g["mode"] == "resample") & (g.seed >= 0)].set_index("seed").mae
                if ap == "custom_8" and sp == FL:
                    x = c8[c8.species == sp].iloc[0]
                    r |= dict(rs_better=int(x.better), rs_n=int(x.n_seeds), rs_mean=x.custom_8_mean, base_rs_mean=x.baseline_mean,
                              abl="Baseline-Detektionen", abl_eval=73.0, abl_better=int(x.better), abl_n=int(x.n_seeds))
                elif len(rs):
                    b = bs.xs(sp, level="species").reindex(rs.index)
                    r |= dict(rs_better=int((rs < b).sum()), rs_n=len(rs), rs_mean=rs.mean(), base_rs_mean=b.mean(),
                              m2_rs=int((rs <= OFFICIAL[sp][0]).sum()))
                cs = g[g["mode"] == "counter"].mae
                if len(cs):
                    r |= dict(cs_better=int((cs < BASE_EVAL[sp]).sum()), cs_n=len(cs), cs_mean=cs.mean(),
                              m2_cs=int((cs <= OFFICIAL[sp][0]).sum()))
                ab = m[(m.approach == ap) & (m.variant.str.startswith("abl")) & (m.species == sp)]
                if len(ab) and r["own_idea"]:
                    ai = ab[ab.seed == -1].mae.iloc[0]
                    ar = ab[(ab["mode"] == "resample") & (ab.seed >= 0)].set_index("seed").mae
                    r |= dict(abl=ab.variant.iloc[0], abl_eval=ai, abl_better=int((rs < ar.reindex(rs.index)).sum()), abl_n=len(ar),
                              abl_rs_mean=ar.mean())
                    ac = ab[ab["mode"] == "counter"].mae
                    if len(ac):
                        r["abl_cs_mean"] = ac.mean()
            r |= judge(r, sp, ap, day_mae)
            rows.append(r)
    v = pd.DataFrame(rows)
    v.to_csv(OUT, index=False, float_format="%.4g")
    pd.set_option("display.width", 250)
    print(v.drop(columns=["note"], errors="ignore").to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\nibis dev days (M4)\n" + days.pivot_table(index=["aviary", "day"], columns="approach", values="pred").to_string())
    print(day_mae.round(3).to_string())


def c1_row(c1: pd.DataFrame) -> dict:
    """custom_1: six encoder seeds (WP-K-109), null models as ablation, dev from compare_all seed rows."""
    m = c1[c1.variant == "eigene_Schwelle"].groupby(["family", "model"]).abs_err.mean().rename("ibis_mae").reset_index()
    own = m[m.family == "trained"]
    nulls = m[m.family != "trained"].groupby("family").ibis_mae.mean()
    return dict(eval_main=1.0, dev_main=5.8333, cs_better=int((own.ibis_mae < BASE_EVAL[IB]).sum()), cs_n=len(own),
                cs_mean=own.ibis_mae.mean(), abl="Null-Modelle (bestes)", abl_eval=float(nulls.min()),
                abl_better=int((own.ibis_mae.mean() < nulls).sum()), abl_n=len(nulls))


def judge(r: dict, sp: str, ap: str, day_mae: pd.Series) -> dict:
    ev, b = r["eval_main"], BASE_EVAL[sp]
    m1 = ev < b and (r.get("rs_better", 10) >= 8 if "rs_n" in r else True) \
        and (r["cs_better"] >= 0.8 * r["cs_n"] if "cs_n" in r else True) and ("rs_n" in r or "cs_n" in r or ev >= b)
    m2 = ev <= OFFICIAL[sp][0]
    m3 = bool(r["own_idea"]) and "abl_eval" in r and ev < r["abl_eval"] and r["abl_better"] >= 0.8 * r["abl_n"]
    if sp == IB and ap != "custom_1":
        m4, m4_how = bool(day_mae[ap] < day_mae["baseline"]), f"dev-Tage {day_mae[ap]:.2f} vs {day_mae['baseline']:.2f}"
    else:
        m4, m4_how = r["dev_main"] < BASE_DEV[sp], f"dev-LOO {r['dev_main']:.2f} vs {BASE_DEV[sp]:.2f}"
    verdict = "echter Mehrwert" if m1 and m2 and m3 and m4 else "teilweise" if m1 and m4 else "kein Mehrwert"
    if not r["own_idea"]:                     # output = reference/baseline recipe: a gain in M1 is not this approach's
        verdict = "kein Mehrwert (kein eigener Beitrag)"
    return dict(M1=m1, M2=m2, M3=m3, M4=m4, m4_basis=m4_how, official=OFFICIAL[sp][0], verdict=verdict)


if __name__ == "__main__":
    {"draws": draws, "seeds": seeds, "report": report}[sys.argv[1]]()
