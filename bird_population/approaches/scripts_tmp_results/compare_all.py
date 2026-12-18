#!/usr/bin/env python3
"""One table over every approach: dev-LOO flamingo MAE, eval MAE per species and
overall, next to the leaderboard. Reads whatever result files exist; missing
approaches show up as '-'.

Second part (WP-V-01): every approach writes approaches/<name>/predictions.csv in
one format (COLS below); the six legacy approaches are converted from their own
result files on every run, then all files are scored the same way against both
ground truths -> compare_all.csv. One row per (approach, variant, seed).
"""
from __future__ import annotations
import json, re
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
APPR = HERE.parent
LB = {"baseline": (24.50, 69.00, 1.50, 3.00), "r1": (9.17, 20.00, 4.50, 3.00), "r2": (13.33, 23.50, 6.00, 10.50),
      "r3": (22.67, 61.50, 3.50, 3.00)}
SP = ["Greater flamingo", "Red-billed quelea", "Hadada ibis"]


def eval_maes(csv: Path):
    if not csv.exists():
        return None
    m = pd.read_csv(csv)
    return (m.abs_err.mean(), *[m[m.species == s].abs_err.mean() for s in SP])


def dev_loo_flamingo(txt: Path, model: str):
    if not txt.exists():
        return None
    block = txt.read_text().split("MODEL COMPARISON for greater flamingo")[-1]
    m = re.search(rf"{model}\s+([\d.]+)", block)
    return float(m.group(1)) if m else None


f = lambda v: "-" if v is None or v != v else f"{v:.2f}"


def legacy():
    rows = []
    rows.append(("baseline", dev_loo_flamingo(APPR / "baseline/results/estimates_aria.txt", "flock_corrected_cwr"),
                 eval_maes(APPR / "baseline/results/eval_predictions.csv")))
    for sj in sorted((APPR / "r1_yang_crnn/results").glob("crnn_seed*/summary.json")):
        d = json.loads(sj.read_text())
        rows.append((f"r1 {sj.parent.name.removeprefix('crnn_')}", d["loo_mae_flamingo"], eval_maes(sj.parent / "eval_predictions.csv")))
    rj = APPR / "r2_leon_stochastic_ratio/results.json"
    if rj.exists():
        d = json.loads(rj.read_text())
        for tag in ("S3", "S2", "S1"):
            ev = d.get(f"eval_{tag}")
            e = None
            if ev:
                m = pd.DataFrame(ev); e = (m.abs_err.mean(), *[m[m.species == s].abs_err.mean() for s in SP])
            rows.append((f"r2 {tag} (local)", d["local"][f"loo_mae_{tag}"] if tag != "S1" else None, e))
        rows.append(("r2 S3 (upstream calib.)", d["upstream"]["loo_mae_S3"], None))
        # detector with the authors' settings on eval: flamingo MAE only (quelea/ibis unchanged)
        ls = d.get("eval_leon_settings", {})
        for tag, loo in (("upstream", d["upstream"]["loo_mae_S3"]), ("local", d["local"]["loo_mae_S3"]),
                         ("leon_settings", d.get("leon_settings", {}).get("loo_mae_S3"))):
            if f"{tag}_mae_S3" in ls:
                fl = ls[f"{tag}_mae_S3"]; rest = pd.read_csv(APPR / "baseline/results/eval_predictions.csv")
                q = rest[rest.species == "Red-billed quelea"].abs_err.mean(); ib = rest[rest.species == "Hadada ibis"].abs_err.mean()
                rows.append((f"r2 S3 {tag}-cal, leon-det", loo, ((2 * fl + 2 * q + 2 * ib) / 6, fl, q, ib)))

    print(f"{'approach':<26} {'dev LOO flam':>12} | {'eval all':>8} {'flamingo':>8} {'quelea':>7} {'ibis':>6} | {'leaderboard all/flam/quel/ibis'}")
    for name, loo, ev in rows:
        key = name.split()[0]
        lb = "/".join(f"{x:.2f}" for x in LB[key]) if key in LB else ""
        e = ev or (None,) * 4
        print(f"{name:<26} {f(loo):>12} | {f(e[0]):>8} {f(e[1]):>8} {f(e[2]):>7} {f(e[3]):>6} | {lb}")


# ---- WP-V-01: one prediction format, one scorer ------------------------------------------------------
import importlib.util  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
from summary_schema import COLS, approach_dir, approach_dirs  # noqa: E402  (the one definition of the format)

ROOT = APPR.parent
REF = ("new_approach", "select")                                                  # current reference system, 6.33
LB_DIR = {"baseline": "baseline", "r1_yang_crnn": "r1", "r2_leon_stochastic_ratio": "r2", "r3_you_detector_ensemble": "r3"}
KEY = dict(zip(SP, ("flamingo", "quelea", "ibis")))
N_DEV = {"Greater flamingo": 4, "Red-billed quelea": 2, "Hadada ibis": 2}


def R(aviary, species, pred, split="eval", variant="main", method="", seed=None, level="aviary", day=None):
    return dict(aviary_id=aviary, species=species, split=split, level=level, day=day, predicted_count=pred,
                lo95=None, hi95=None, seed=seed, variant=variant, method=method)


def base_dev():
    """Baseline's own per-row dev LOO of the model it selects per species (final block of its report)."""
    txt = (APPR / "baseline/results/estimates_aria.txt").read_text().split("FINAL COMBINED REPORT")[-1]
    sp = {"greater flamingo": SP[0], "red billed quelea": SP[1], "hadada ibis": SP[2]}
    pat = r"^\s+(greater flamingo|red billed quelea|hadada ibis)\s+(\S+)\s+(dev_aviary_\d+)\s+\d+\s+(-?\d+)"
    return [R(a, sp[s], int(p), "dev", method=f"{m} (LOO)") for s, m, a, p in re.findall(pat, txt, re.M)]


def base_eval():
    return [R(r.aviary_id, r.species, r.predicted_count, method=r.feature)
            for r in pd.read_csv(APPR / "baseline/results/eval_predictions.csv").itertuples()]


def as_(rows, variant, seed=None, method=None):
    return [dict(r, variant=variant, seed=seed, method=method or r["method"]) for r in rows]


def conv_baseline():
    d = pd.read_csv(APPR / "new_approach/results/baseline_ibis_perday.csv")
    day = [R(r.aviary, SP[2], int(r.pred), level="day", day=r.day, method="bout_rate_per_hour per day, rate = mean dev day")
           for r in d[d.aviary.str.startswith("eval_")].itertuples()]
    return base_dev() + base_eval() + day


def conv_r1():
    rows, qi = [], [r for r in base_dev() + base_eval() if r["species"] != SP[0]]        # quelea/ibis = baseline
    for sj in sorted((APPR / "r1_yang_crnn/results").glob("crnn_seed*/summary.json")):
        d, tag = json.loads(sj.read_text()), sj.parent.name.removeprefix("crnn_seed")
        seed, var = int(tag.split("_")[0]), "v2" if tag.endswith("_v2") else "v1"
        rows += [R(a, SP[0], v["pred"], "dev", var, "CRNN mu,sigma + OLS (LOO)", seed) for a, v in d["loo"].items()]
        ev = pd.read_csv(sj.parent / "eval_predictions.csv")
        rows += [R(r.aviary_id, SP[0], r.predicted_count, "eval", var, "CRNN mu,sigma + OLS", seed)
                 for r in ev[ev.species == SP[0]].itertuples()]
        rows += as_(qi, var, seed, "baseline recipe")
    return rows + [e for var in ("v1", "v2") for e in ens([r for r in rows if r["variant"] == var])]


def ens(rows, n_min=5):
    """WP-V-07: all-seed ensemble = median over seeds of each row's count (select.py's rule for yang_ols).
    Only when every row has the same >= n_min seeds; variant '<variant>_ens<n>', seed empty."""
    if not rows:
        return []
    d = pd.DataFrame(rows).fillna({"day": ""})
    g = d.groupby(["aviary_id", "species", "split", "level", "day", "variant", "method"], sort=False).predicted_count
    n = g.size()
    if n.nunique() != 1 or n.iloc[0] < n_min or d.seed.nunique() != n.iloc[0]:
        return []
    return [R(a, s, int(round(float(np.median(v)))), sp, f"{var}_ens{n.iloc[0]}", f"{m} · median of {n.iloc[0]} seeds",
              pd.NA, lv, dy or None) for (a, s, sp, lv, dy, var, m), v in g]


def conv_r2():
    d = json.loads((APPR / "r2_leon_stochastic_ratio/results.json").read_text())
    bd, be = base_dev(), base_eval()
    qi = [r for r in bd + be if r["species"] != SP[0]]
    rows = []
    for tag in ("S1", "S2", "S3"):                                                    # our detector for dev and eval
        var = f"{tag} local"
        rows += [R(r["aviary_id"], SP[0], r["predicted_count"], "eval", var, tag) for r in d[f"eval_{tag}"] if r["species"] == SP[0]]
        dev = [r for r in bd if r["species"] == SP[0]] if tag == "S1" else \
              [R(a, SP[0], v[tag], "dev", method=f"{tag} (LOO)") for a, v in d["local"]["loo"].items()]
        rows += as_(dev + qi, var, method=None)
    ls = d["eval_leon_settings"]
    for cal in ("upstream", "local", "leon_settings"):                               # eval with Leon's detector settings
        var = f"S3 {cal}-cal, leon-det"
        rows += [R(a, SP[0], ls[f"{cal}_{a}"]["S3"], "eval", var, "S3") for a in ("eval_aviary_4", "eval_aviary_8")]
        rows += as_([R(a, SP[0], v["S3"], "dev", method="S3 (LOO)") for a, v in d[cal]["loo"].items()] + qi, var)
    return rows


def conv_r3():
    """Flamingo estimator not specified in the report -> no rows; quelea/ibis are the baseline recipes."""
    return as_([r for r in base_dev() + base_eval() if r["species"] != SP[0]], "stack191", method="baseline recipe")


def conv_crnn_r1():
    rows = []
    extra = sorted({int(p.parent.name.rsplit("seed", 1)[1]) for p in (APPR / "archived/crnn_r1/results").glob("*_seed*/eval_predictions.csv")} - {0, 1, 2})
    for ks in ((0, 1, 2), extra):                                                     # WP-V-07 seeds after the original three
        for key, sp in (("quelea", SP[1]), ("ibis", SP[2])):
            for k in ks:
                d = APPR / f"archived/crnn_r1/results/{key}_seed{k}"
                if not (d / "eval_predictions.csv").exists():
                    continue
                loo = json.loads((d / "dev_summary.json").read_text())["loo_1param"]
                rows += [R(a, sp, v["pred"], "dev", "1param", "CRNN mu / r (LOO)", k) for a, v in loo.items()]
                rows += [R(r.aviary_id, sp, r.predicted_count, "eval", "1param", "CRNN mu / r", k)
                         for r in pd.read_csv(d / "eval_predictions.csv").itertuples()]
    return rows + ens(rows)


def na_select():
    spec = importlib.util.spec_from_file_location("na_select", APPR / "new_approach/select.py")
    S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)             # 'select' is a stdlib name
    return S


def na_rows(S, sp, c, dirs, variant="select", seed=None):
    """Dev LOO rows (and the day rows of a day-level candidate) of one select.py candidate `c`, recomputed with
    select.py's own functions on the model directories `dirs`."""
    dev, ev = S.DEV[sp], S.EVAL[sp]
    loo = lambda v, dev, h: max(round(v[h] / float(np.mean([v[a] / dev[a] for a in dev if a != h]))), 0)
    m = re.fullmatch(r"crnn (\w+) \+ (\w+)", c["name"])
    if c["name"].startswith(("baseline", "leon")):
        v = S.feats[S.feats.species == sp].set_index("aviary")[S.BASEFEAT[sp]].to_dict()
        if c["name"].startswith("leon"):
            e = json.loads((S.HERE / "estoc" / S.ESTOC_KEY[sp] / "means.json").read_text()); v = {a: v[a] * e[a] for a in [*dev, *ev]}
    elif m:
        v = S.clip_vals(dirs, [*dev, *ev], S.CLIP[m[1]], S.DAYAGG[m[2]])
    else:
        raise NotImplementedError(c["name"])
    p = {a: loo(v, dev, a) for a in dev}
    assert abs(np.mean([abs(p[a] - dev[a]) for a in dev]) - c["dev"]) < 1e-9, (sp, p, c["dev"])
    rows = [R(a, sp, x, "dev", variant, f"{c['name']} (LOO)", seed) for a, x in p.items()]
    if m and m[2] != "aviary":                                                        # day-level: same statistic per day,
        r_all = float(np.mean([v[a] / dev[a] for a in dev]))                         # median over seeds, same rate
        per = []
        for d in dirs:
            for a in ev:
                df = pd.read_csv(d / f"clips_{a}.csv"); df["day"] = df.file.str.extract(S.PAT)[0]
                per += [(a, dd, S.CLIP[m[1]](g["count"].values)) for dd, g in df.groupby("day")]
        med = pd.DataFrame(per, columns=["a", "day", "v"]).groupby(["a", "day"]).v.median()
        rows += [R(a, sp, max(int(round(x / r_all)), 0), "eval", variant, f"crnn {m[1]} per day", seed, level="day", day=dd)
                 for (a, dd), x in med.items()]
    return rows


def conv_new_approach():
    """Eval rows from summary.json; dev LOO and the ibis day rows recomputed with select.py's own functions.
    WP-V-07: select.py per seed and over all seeds, written by new_approach/select_seeds.py, appended as is."""
    S = na_select()
    summ = json.loads((APPR / "new_approach/summary.json").read_text())
    rows = [R(r["aviary_id"], r["species"], r["pred"], "eval", "select", r["method"]) for r in summ["rows"]]
    for sp, c in summ["chosen"].items():
        rows += na_rows(S, sp, c, S.CLIPDIR[sp])
    extra = APPR / "new_approach/results/seeds/rows.json"
    if extra.exists():                                                                # pd.NA keeps the int seeds unfloated
        rows = [dict(r, seed=pd.NA) if r["seed"] is None else r for r in rows + json.loads(extra.read_text())]
    return rows


CONVERT = {"baseline": conv_baseline, "r1_yang_crnn": conv_r1, "r2_leon_stochastic_ratio": conv_r2,
           "r3_you_detector_ensemble": conv_r3, "new_approach": conv_new_approach, "crnn_r1": conv_crnn_r1}


def load(p: Path) -> pd.DataFrame:
    d = pd.read_csv(p, dtype={"day": str, "variant": str, "method": str})
    miss = set(COLS) - set(d.columns)
    if miss:
        raise SystemExit(f"{p}: not the unified format, missing {sorted(miss)} (WP-V-01)")
    d["seed"] = d.seed.astype("Int64"); d["variant"] = d.variant.fillna("main")
    return d


def truth() -> pd.DataFrame:
    t = pd.concat([pd.read_csv(ROOT / "data/biodcase2026/metadata/ground_truth.csv"),
                   pd.read_csv(APPR / "baseline/repo/eval_ground_truth.csv")])
    return t.rename(columns={"common_name": "species", "count": "true_count"})[["aviary_id", "species", "true_count", "is_target"]]


def score(g: pd.DataFrame, ref_day: pd.DataFrame | None) -> dict:
    tgt = g[g.is_target == 1]
    ev, dv = [tgt[(tgt.split == s) & (tgt.level == "aviary")] for s in ("eval", "dev")]
    out = {"n_eval_rows": len(ev)}
    for sp, k in KEY.items():
        e, d = ev[ev.species == sp].err.abs(), dv[dv.species == sp].err.abs()
        out[f"eval_mae_{k}"] = e.mean() if len(e) == 2 else np.nan
        out[f"dev_loo_mae_{k}"] = d.mean() if len(d) == N_DEV[sp] else np.nan
    full = len(ev) == 6
    a = ev.err.abs()
    out.update(eval_mae=a.mean() if full else np.nan, eval_rmse=np.sqrt((ev.err ** 2).mean()) if full else np.nan,
               eval_mape=(a / ev.true_count).mean() * 100 if full else np.nan,
               dev_loo_mae=dv.err.abs().mean() if len(dv) == sum(N_DEV.values()) else np.nan)
    nt = g[(g.is_target == 0) & (g.split == "eval") & (g.level == "aviary")]
    out.update(nontarget_n=len(nt), nontarget_mae=nt.err.abs().mean() if len(nt) else np.nan)
    iv = ev.dropna(subset=["lo95", "hi95"])
    out["coverage95"] = ((iv.lo95 <= iv.true_count) & (iv.true_count <= iv.hi95)).mean() if len(iv) else np.nan
    day = tgt[(tgt.split == "eval") & (tgt.level == "day")]
    out.update(day_n=len(day), day_mae=day.err.abs().mean() if len(day) else np.nan, day_better_worse="", day_wilcoxon_p=np.nan)
    if ref_day is not None and len(day):
        p = day.merge(ref_day, on=["aviary_id", "species", "day"], suffixes=("", "_ref"))
        dlt = p.err.abs() - p.err_ref.abs()
        if len(p) and (dlt != 0).any():                                               # paired, approach vs reference
            out.update(day_better_worse=f"{(dlt < 0).sum()}/{(dlt > 0).sum()}/{len(p)}",
                       day_wilcoxon_p=wilcoxon(p.err.abs(), p.err_ref.abs()).pvalue)
    out["status"] = "ok" if full else f"unvollständig ({len(ev)}/6 Eval-Zielzeilen)"
    return out


def unified():
    for name, fn in CONVERT.items():
        pd.DataFrame(fn(), columns=COLS).to_csv(approach_dir(name) / "predictions.csv", index=False)
    T = truth()
    preds = {d.name: load(d / "predictions.csv") for d in approach_dirs() if (d / "predictions.csv").exists()}
    ref = preds[REF[0]].merge(T, on=["aviary_id", "species"])
    ref = ref[(ref.variant == REF[1]) & (ref.level == "day") & (ref.split == "eval")].assign(err=lambda d: d.predicted_count - d.true_count)
    out = []
    for name in [d.name for d in approach_dirs()]:
        lb = LB[LB_DIR[name]][0] if name in LB_DIR else np.nan
        if name not in preds:
            out.append(dict(approach=name, variant="", seed=pd.NA, status="nicht gerechnet", lb_mae=lb)); continue
        m = preds[name].merge(T, on=["aviary_id", "species"], how="left")
        m["err"] = m.predicted_count - m.true_count
        for (var, seed), g in m.groupby(["variant", "seed"], dropna=False, sort=True):
            r = score(g, None if (name, var) == REF else ref[["aviary_id", "species", "day", "err"]])
            out.append(dict(approach=name, variant=var, seed=seed, **r, lb_mae=lb))
    df = pd.DataFrame(out)
    df = df[["approach", "variant", "seed", "status"] + [c for c in df.columns if c not in ("approach", "variant", "seed", "status")]]
    for c in ("n_eval_rows", "nontarget_n", "day_n"):
        df[c] = df[c].astype("Int64")
    df.round({c: 4 for c in df.columns if c != "day_wilcoxon_p"}).to_csv(HERE / "compare_all.csv", index=False)
    print(f"\n\nunified scorer (WP-V-01) -> compare_all.csv · eval = 6 target rows · dev = LOO rows · day = eval ibis days vs {REF[0]}")
    print(f"{'approach':<26} {"variant":<30} {"seed":>4} | {'eval all':>8} {'flam':>6} {'quel':>5} {'ibis':>5} {'RMSE':>6} "
          f"{'MAPE%':>6} | {'devLOO':>6} {'flam':>6} | {'day MAE':>7} {'b/w/n':>8} {'p':>7} | {'LB':>5}")
    for r in df.itertuples():
        if r.status == "nicht gerechnet":
            print(f"{r.approach:<26} {'':<30} {'':>4} | nicht gerechnet"); continue
        s = "" if pd.isna(r.seed) else str(r.seed)
        p = "" if pd.isna(r.day_wilcoxon_p) else f"{r.day_wilcoxon_p:.1e}"
        print(f"{r.approach:<26} {r.variant:<30} {s:>4} | {f(r.eval_mae):>8} {f(r.eval_mae_flamingo):>6} {f(r.eval_mae_quelea):>5} "
              f"{f(r.eval_mae_ibis):>5} {f(r.eval_rmse):>6} {f(r.eval_mape):>6} | {f(r.dev_loo_mae):>6} {f(r.dev_loo_mae_flamingo):>6} | "
              f"{f(r.day_mae):>7} {r.day_better_worse:>8} {p:>7} | {f(r.lb_mae):>5}" + ("" if r.status == "ok" else f"  {r.status}"))


if __name__ == "__main__":             # importable without side effects (e.g. for COLS / score)
    legacy()
    unified()
