#!/usr/bin/env python3
"""Regime-split estimators (WP-807/808), the frozen combination candidates (WP-809), the synthetic
check with true vs estimated regime (WP-811) and the comparison matrix (WP-810). Only `eval` reads
eval aviaries, after freeze.check (regime_rules), with every dev choice already fixed.

Fixed before any regime-split estimate existed (WP-809, 2026-09-30T04:00):
  E  einzel  baseline feature of the species on Einzel clips, h_Audio of the subset: flamingo fCWR,
             quelea CWR, ibis bout rate. Stands in for custom_1's identity count (gate 1 No-Go).
  C  chor    reference estimator of the species on Chor clips: flamingo CRNN p99 per aviary, ibis
             CRNN top 1 % per day averaged over days (statistic per seed, median over seeds as in
             new_approach/select.py), quelea baseline CWR.
  candidates chor | einzel | max(E, C) | mix = s*C + (1 - s)*E, s = Chor share of the target clips
  rule       lowest dev-LOO MAE per species; tie (2 decimals) -> the earlier candidate
Each component gets its own one-parameter rate from the other dev aviaries (estimator.py and
select.py do the same), the combination is taken unrounded, then rounded and clipped at 0.

    ./combine.py dev         -> results/regime_baseline/loo.csv, results/regime_custom/loo.csv,
                                results/regime_candidates.csv, results/regime_confound.csv, predictions.csv
    ./combine.py synthetic   -> results/regime_synthetic.csv, results/regime_synthetic_accuracy.csv
    ./combine.py eval        -> results/regime_eval.csv, eval rows of predictions.csv (after ./subsets.py eval)
    ./combine.py compare     -> results/regime_comparison.csv, results/regime_comparison.tex

Eval (WP-810, fixed with the re-freeze before any eval number): every matrix row gets its rate from
all dev aviaries (as fitted() on synthetic data); the selected candidate per species is the dev
choice in results/regime_candidates.csv. Hadada also per day: the same statistic on the clips of one
day, the same aviary-level rate (new_approach does the same), scored against the reference's day
predictions with the paired Wilcoxon of compare_all.score.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from subsets import APPR, DEV, EVAL, PER_DAY, RES, SYN, frozen, real_regime  # noqa: E402

sys.path.insert(0, str(APPR / "scripts_tmp_results"))
from summary_schema import COLS  # noqa: E402

SPECIES = {"flamingo": "Greater flamingo", "quelea": "Red-billed quelea", "hadada": "Hadada ibis"}
CRNN = {"flamingo": "flamingo", "quelea": "quelea", "hadada": "ibis"}
STAT = {"p99": lambda v: float(np.percentile(v, 99)), "top1pct": lambda v: float(np.sort(v)[-max(1, len(v) // 100):].mean())}
TAIL = {"flamingo": ("p99", False), "quelea": ("p99", False), "hadada": ("top1pct", True)}   # (statistic, per day)
TAIL_NAME = {"flamingo": "CRNN p99 je Voliere", "quelea": "CRNN p99 je Voliere (Chor-Rezept, nicht Referenz)",
             "hadada": "CRNN obere 1 % je Tag, Tagesmittel"}
BASE = {"flamingo": "fcwr", "quelea": "cwr", "hadada": "bout_rate"}          # the unsplit baseline's choice per species
CHOR = {"flamingo": "tail", "quelea": "cwr", "hadada": "tail"}              # the reference estimator per species
CANDIDATES = ("chor", "einzel", "max", "mix")
FEATS = ("cwr", "bout_rate", "fcwr")
REF = {"flamingo": (18.25, 18.00), "quelea": (0.50, 0.50), "hadada": (0.00, 0.50)}   # reference dev-LOO / eval MAE
short = lambda a: a.replace("dev_aviary_", "dev_").replace("_aviary_", "_")


# ---- building blocks ------------------------------------------------------------------------------
def counts(sp: str, av: str, split: str | None = None) -> list[pd.DataFrame]:
    """Per-clip CRNN counts of the three seeds: real new_approach models, or the plain v3 counters."""
    fs = [APPR / f"new_approach/models/{CRNN[sp]}_seed{s}/clips_{av}.csv" for s in range(3)] if split is None else \
         [SYN(split) / f"crnn_v3/{sp}_seed{s}/clips_{av}.csv" for s in range(3)]
    return [pd.read_csv(f).assign(day=lambda d: d.file.str.extract(r"rec_(d\d+)_")[0]) for f in fs]


def tail(cs: list[pd.DataFrame], sp: str, files=None) -> float:
    """The species' tail statistic on the clips in `files` (None = all), per seed, median over seeds."""
    stat, per_day = TAIL[sp]
    out = []
    for d in cs:
        d = d if files is None else d[d.file.isin(files)]
        if not len(d):                                                  # no clip in this regime: the component is absent
            return 0.0
        out.append(float(np.mean([STAT[stat](g.values) for _, g in d.groupby("day")["count"]])) if per_day
                   else STAT[stat](d["count"].values))
    return float(np.median(out))


def base_value(r, feat: str, norm: str = "sub") -> float:
    """Baseline feature of one subset row; norm 'all' puts the rates on the audio hours of all clips
    (fCWR: CWR and occupancy rescaled, flock index unchanged)."""
    k = r.h_sub / r.h_all
    if norm == "sub" or r.subset == "all":
        return float(r[feat])
    if feat == "fcwr":
        return float(r.cwr * k * (1 + r.flock_index * (r.occupancy * k) ** 2))
    return float(r[feat] * k)


def loo(vals: dict, truth: dict) -> dict:
    """Held-out aviary -> unrounded estimate with the mean rate (value / N) of the other aviaries."""
    rate = {a: vals[a] / truth[a] for a in truth}
    out = {}
    for h in truth:
        o = [rate[a] for a in truth if a != h and np.isfinite(rate[a]) and rate[a] > 0]
        out[h] = vals[h] / np.mean(o) if o and np.isfinite(vals[h]) else np.nan
    return out


def fitted(vals: dict, truth: dict, test: dict) -> dict:
    """Rate from all calibration aviaries, applied to other aviaries (synthetic eval/test)."""
    o = [vals[a] / truth[a] for a in truth if np.isfinite(vals[a]) and vals[a] > 0]
    return {a: test[a] / np.mean(o) if o and np.isfinite(test[a]) else np.nan for a in test}


def rnd(x: float) -> float:
    return max(int(round(x)), 0) if np.isfinite(x) else np.nan


def mae(est: dict, truth: dict) -> float:
    e = [abs(rnd(est[a]) - truth[a]) for a in truth]
    return float(np.mean(e)) if np.all(np.isfinite(e)) else np.nan


def combos(E: dict, C: dict, s: dict) -> dict:
    nan = lambda f: {a: f(a) if np.isfinite(E[a]) and np.isfinite(C[a]) else np.nan for a in E}
    return {"chor": C, "einzel": E, "max": nan(lambda a: max(E[a], C[a])),
            "mix": nan(lambda a: s[a] * C[a] + (1 - s[a]) * E[a])}


def select(maes: dict) -> str:
    ok = [(round(maes[c], 2), i, c) for i, c in enumerate(CANDIDATES) if np.isfinite(maes[c])]
    return min(ok)[2] if ok else ""


def write_preds(rows: list[dict], split: str):
    """Replace the rows of one split in predictions.csv, keep the other split."""
    p = HERE / "predictions.csv"
    old = pd.read_csv(p, dtype={"day": str}) if p.exists() else pd.DataFrame(columns=COLS)
    pd.concat([old[old.split != split], pd.DataFrame(rows, columns=COLS)]).sort_values(
        ["split", "variant", "species", "level", "aviary_id", "day"], kind="stable")[COLS].to_csv(p, index=False)


def preds_str(est: dict) -> str:
    return " · ".join(f"{short(a)} {rnd(v)}" for a, v in est.items())


# ---- real dev (WP-807, WP-808, WP-809) ------------------------------------------------------------
def real_inputs():
    f = pd.read_csv(RES / "regime_baseline/features_real.csv")
    sh, tails = {}, {}
    for sp, dev in DEV.items():
        for av in dev:
            r = real_regime(av, sp)
            sh[sp, av] = (r.regime == "chor").sum() / max(1, r.target.sum())
            cs = counts(sp, av)
            tails.update({(sp, av, sub): tail(cs, sp, files) for sub, files in
                          (("all", None), ("einzel", set(r["clip"][r.regime == "einzel"])), ("chor", set(r["clip"][r.regime == "chor"])))})
    return f, sh, tails


def dev():
    f, sh, tails = real_inputs()
    stored = pd.read_csv(APPR / "baseline/features/stage2_features_aria.csv")
    base_rows, tail_rows, cand_rows, conf_rows, pred_rows = [], [], [], [], []
    for sp, truth in DEV.items():
        g = f[f.species == sp]
        row = lambda a, sub: g[(g.aviary == a) & (g.subset == sub)].iloc[0]
        # WP-807: baseline features per subset, both h_Audio normalisations
        for feat in FEATS:
            for sub in ("all", "einzel", "chor"):
                for norm in (("sub",) if sub == "all" else ("sub", "all")):
                    v = {a: base_value(row(a, sub), feat, norm) for a in truth}
                    est = loo(v, truth)
                    base_rows.append(dict(species=sp, feature=feat, subset=sub, h_audio="Teilmenge" if norm == "sub" else "alle Clips",
                                          baseline_feature=feat == BASE[sp], dev_loo_mae=mae(est, truth), preds=preds_str(est),
                                          **{f"value_{short(a)}": round(v[a], 3) for a in truth}))
        s = stored[stored.species == SPECIES[sp]].set_index("aviary")
        col = {"cwr": "confidence_weighted_rate", "bout_rate": "bout_rate_per_hour", "fcwr": "flock_corrected_cwr"}
        for feat in FEATS:                                                              # CPU recompute of 'all' vs stored (GPU) run
            print(f"check {sp:9s} {feat:9s} all (CPU/stored): " + " ".join(f"{short(a)} {row(a, 'all')[feat]:.2f}/{s.loc[a, col[feat]]:.2f}" for a in truth))
        # WP-808: CRNN tail per subset
        for sub in ("all", "einzel", "chor"):
            v = {a: tails[sp, a, sub] for a in truth}
            est = loo(v, truth)
            tail_rows.append(dict(species=sp, method=TAIL_NAME[sp], subset=sub, reference=sub == "all" and CHOR[sp] == "tail",
                                  dev_loo_mae=mae(est, truth), preds=preds_str(est), **{f"value_{short(a)}": round(v[a], 3) for a in truth}))
        for sub in ("all", "einzel", "chor"):
            tail_rows.append(dict(species=sp, method="custom_1 Identität", subset=sub, note="nicht verfügbar (Tor 1 No-Go)"))
        # WP-809: the frozen candidates
        E = {a: base_value(row(a, "einzel"), BASE[sp]) for a in truth}
        C = {a: tails[sp, a, "chor"] if CHOR[sp] == "tail" else base_value(row(a, "chor"), CHOR[sp]) for a in truth}
        s_ = {a: sh[sp, a] for a in truth}
        ests = combos(loo(E, truth), loo(C, truth), s_)
        maes = {c: mae(e, truth) for c, e in ests.items()}
        pick = select(maes)
        for c in CANDIDATES:
            cand_rows.append(dict(species=sp, candidate=c, dev_loo_mae=maes[c], selected=c == pick, preds=preds_str(ests[c]),
                                  **{f"chor_share_{short(a)}": round(s_[a], 3) for a in truth}))
        for var in (*CANDIDATES, "select"):
            c = pick if var == "select" else var
            pred_rows += [dict(aviary_id=a, species=SPECIES[sp], split="dev", level="aviary", day=None, predicted_count=rnd(x),
                               lo95=None, hi95=None, seed=None, variant=var, method=f"regime {c} (LOO)") for a, x in ests[c].items()]
        # activity confound: signed LOO error and per-bird rate, dev_2 vs dev_4
        if sp == "flamingo":
            ref = {a: tails[sp, a, "all"] for a in truth}
            fa = {a: float(row(a, "all").fcwr) for a in truth}
            for name, v in (("Referenz: CRNN p99, alle Clips", ref), ("Baseline fCWR, alle Clips", fa),
                            ("E: fCWR, Einzel-Clips", E), ("C: CRNN p99, Chor-Clips", C)):
                est = loo(v, truth)
                conf_rows.append(dict(estimator=name, **_confound(v, est, truth)))
            for c in CANDIDATES:
                conf_rows.append(dict(estimator=f"Kandidat {c}" + (" (gewählt)" if c == pick else ""),
                                      **_confound(None, ests[c], truth)))
    (RES / "regime_custom").mkdir(exist_ok=True)
    out = {"regime_baseline/loo.csv": pd.DataFrame(base_rows), "regime_custom/loo.csv": pd.DataFrame(tail_rows),
           "regime_candidates.csv": pd.DataFrame(cand_rows), "regime_confound.csv": pd.DataFrame(conf_rows)}
    for k, t in out.items():
        t.round(4).to_csv(RES / k, index=False)
    write_preds(pred_rows, "dev")
    return out


def _confound(v, est, truth) -> dict:
    """dev_2 (107, the more active aviary) against dev_4 (161): signed LOO errors, and the ratio of the
    per-bird rates (1 = the statistic ignores activity; > 1 = it reads dev_2's activity as birds)."""
    a2, a4 = "dev_aviary_2", "dev_aviary_4"
    r = dict(err_dev_2=rnd(est[a2]) - truth[a2], err_dev_4=rnd(est[a4]) - truth[a4],
             dev_loo_mae=mae(est, truth), preds=preds_str(est))
    if v is not None:
        r["rate_ratio_2_4"] = (v[a2] / truth[a2]) / (v[a4] / truth[a4])
    return r


# ---- synthetic v3 (WP-811) ------------------------------------------------------------------------
def synthetic():
    splits = [s for s in ("dev", "eval", "test") if (RES / f"regime_synthetic/features_{s}.csv").exists()]
    F = {s: pd.read_csv(RES / f"regime_synthetic/features_{s}.csv") for s in splits}
    R = {s: pd.read_csv(RES / f"regime_synthetic/regime_{s}.csv") for s in splits}
    rows, acc = [], []
    for sp in ("flamingo", "hadada"):
        V = {}                                                          # (split, key) -> {aviary: value}; truth per split
        truth = {}
        for s in splits:
            reg = R[s][R[s].species == sp]
            if not len(reg):
                continue
            truth[s] = reg.groupby("aviary").N.first().to_dict()
            f = F[s][F[s].species == sp].set_index(["aviary", "subset"])
            for av, g in reg.groupby("aviary"):
                cs = counts(sp, av, s)
                V.setdefault((s, "baseline", "all"), {})[av] = float(f.loc[(av, "all"), BASE[sp]])
                V.setdefault((s, "tail", "all"), {})[av] = tail(cs, sp)
                for src in ("true", "est"):
                    ch = g[f"chor_{src}"]
                    V.setdefault((s, f"share_{src}"), {})[av] = ch.sum() / max(1, g[f"target_{src}"].sum())
                    for sub, files in (("einzel", set(g.file[~ch])), ("chor", set(g.file[ch]))):
                        V.setdefault((s, "baseline", f"{sub}_{src}"), {})[av] = float(f.loc[(av, f"{sub}_{src}"), BASE[sp]])
                        V.setdefault((s, "tail", f"{sub}_{src}"), {})[av] = tail(cs, sp, files)
                t, e = g.chor_true.values, g.chor_est.values
                acc.append(dict(species=sp, split=s, aviary=av, N=int(g.N.iloc[0]), chor_share_true=V[(s, "share_true")][av],
                                chor_share_est=V[(s, "share_est")][av], tpr=e[t].mean() if t.any() else np.nan,
                                fpr=e[~t].mean(), bal_acc=0.5 * (e[t].mean() + (~e[~t]).mean()) if t.any() else np.nan))
        if "dev" not in truth:
            continue
        dev_t = truth["dev"]

        def estimate(s, key):                                           # LOO on dev, dev-fitted rate elsewhere
            return loo(V[("dev", *key)], dev_t) if s == "dev" else fitted(V[("dev", *key)], dev_t, V[(s, *key)])

        for s in truth:
            for m in ("baseline", "tail"):
                rows.append(dict(species=sp, split=s, regime="keine Aufteilung", estimator=f"{m} alle",
                                 mae=mae(estimate(s, (m, "all")), truth[s])))
            for src in ("true", "est"):
                for m in ("baseline", "tail"):
                    for sub in ("einzel", "chor"):
                        rows.append(dict(species=sp, split=s, regime=src, estimator=f"{m} {sub}",
                                         mae=mae(estimate(s, (m, f"{sub}_{src}")), truth[s])))
                E = estimate(s, ("baseline", f"einzel_{src}"))
                C = estimate(s, ("tail", f"chor_{src}"))                  # flamingo and hadada: C is the CRNN tail
                for c, est in combos(E, C, V[(s, f"share_{src}")]).items():
                    rows.append(dict(species=sp, split=s, regime=src, estimator=f"Kandidat {c}", mae=mae(est, truth[s])))
    t = pd.DataFrame(rows).assign(selected_on_dev=False)
    for (sp, src), g in t[t.split.eq("dev") & t.estimator.str.startswith("Kandidat")].groupby(["species", "regime"]):
        pick = select({c: g.set_index("estimator").mae.get(f"Kandidat {c}", np.nan) for c in CANDIDATES})
        t.loc[(t.species == sp) & (t.regime == src) & (t.estimator == f"Kandidat {pick}"), "selected_on_dev"] = True
    w = t[t.regime.isin(["true", "est"])].pivot_table(index=["species", "split", "estimator"], columns="regime", values="mae")
    w["cost_est_minus_true"] = w["est"] - w["true"]
    t = t.merge(w["cost_est_minus_true"].reset_index(), on=["species", "split", "estimator"], how="left")
    t.round(3).to_csv(RES / "regime_synthetic.csv", index=False)
    a = pd.DataFrame(acc)
    a.round(3).to_csv(RES / "regime_synthetic_accuracy.csv", index=False)
    return t, a.groupby(["species", "split"])[["chor_share_true", "chor_share_est", "tpr", "fpr", "bal_acc"]].mean().round(3)


# ---- eval (WP-810) ---------------------------------------------------------------------------------
SUB_DE = {"all": "alle", "einzel": "Einzel", "chor": "Chor"}


def evaluate() -> pd.DataFrame:
    frozen(log=True)
    f_dev, _, t_dev = real_inputs()
    fe = pd.read_csv(RES / "regime_baseline/features_eval.csv")
    pick = pd.read_csv(RES / "regime_candidates.csv").query("selected").set_index("species").candidate.to_dict()
    rows, pred_rows = [], []
    for sp, avs in EVAL.items():
        truth, sh, tl, units = DEV[sp], {}, {}, []
        for av in avs:
            r, cs = real_regime(av, sp), counts(sp, av)
            for u, g in [(av, r)] + ([(f"{av}@{d}", g) for d, g in r.groupby("day")] if sp in PER_DAY else []):
                units.append(u)
                sh[u] = (g.regime == "chor").sum() / max(1, g.target.sum())
                for sub, files in (("all", None if u == av else set(g["clip"])), ("einzel", set(g["clip"][g.regime == "einzel"])),
                                   ("chor", set(g["clip"][g.regime == "chor"]))):
                    tl[u, sub] = tail(cs, sp, files)

        def frow(u, sub):
            av, _, day = u.partition("@")
            return fe[(fe.aviary == av) & (fe.species == sp) & (fe.subset == (f"{sub}@{day}" if day else sub))].iloc[0]

        g = f_dev[f_dev.species == sp]
        dv, ev = {}, {}
        for sub in SUB_DE:
            dv["Baseline", sub] = {a: base_value(g[(g.aviary == a) & (g.subset == sub)].iloc[0], BASE[sp]) for a in truth}
            ev["Baseline", sub] = {u: base_value(frow(u, sub), BASE[sp]) for u in units}
            dv["CRNN-Tail", sub] = {a: t_dev[sp, a, sub] for a in truth}
            ev["CRNN-Tail", sub] = {u: tl[u, sub] for u in units}
        est = {k: fitted(dv[k], truth, ev[k]) for k in dv}
        assert CHOR[sp] in ("tail", BASE[sp])                            # quelea: C is the baseline CWR on Chor clips
        ests = combos(est["Baseline", "einzel"], est["CRNN-Tail" if CHOR[sp] == "tail" else "Baseline", "chor"], sh)
        table = {**{(m, SUB_DE[sub]): est[m, sub] for m, sub in est}, **{("kombiniert (WP-809)", c): ests[c] for c in CANDIDATES},
                 ("kombiniert (WP-809)", "gewählt"): ests[pick[sp]]}
        for (m, sub), e in table.items():
            for u, x in e.items():
                av, _, day = u.partition("@")
                rows.append(dict(Verfahren=m, Teilmenge=sub, species=SPECIES[sp], aviary_id=av, level="day" if day else "aviary",
                                 day=day or None, estimate=x, predicted_count=rnd(x)))
        for var in (*CANDIDATES, "select"):
            c = pick[sp] if var == "select" else var
            pred_rows += [dict(aviary_id=u.partition("@")[0], species=SPECIES[sp], split="eval", level="day" if "@" in u else "aviary",
                               day=u.partition("@")[2] or None, predicted_count=rnd(x), variant=var,
                               method=f"regime {c} (dev-Rate)" + (" per day" if "@" in u else "")) for u, x in ests[c].items()]
    t = pd.DataFrame(rows)
    t.round(4).to_csv(RES / "regime_eval.csv", index=False)
    write_preds(pred_rows, "eval")
    return t


def eval_scores() -> dict:
    """(Verfahren, Teilmenge) -> eval MAE per species and over the 6 rows, ibis day MAE and the paired
    Wilcoxon against the reference's day predictions (compare_all.score, the project's one scorer)."""
    if not (RES / "regime_eval.csv").exists():
        return {}
    import compare_all as CA
    T = CA.truth()
    ref = CA.load(APPR / "new_approach/predictions.csv").merge(T, on=["aviary_id", "species"])
    ref = ref[(ref.variant == "select") & (ref.level == "day") & (ref.split == "eval")].assign(err=lambda d: d.predicted_count - d.true_count)
    e = pd.read_csv(RES / "regime_eval.csv", dtype={"day": str}).assign(split="eval", lo95=np.nan, hi95=np.nan)
    e = e.merge(T, on=["aviary_id", "species"], how="left").assign(err=lambda d: d.predicted_count - d.true_count)
    out = {("Referenz (aktuelles System)", "alle"): dict(ibis_tag_mae=ref.err.abs().mean())}
    for key, g in e.groupby(["Verfahren", "Teilmenge"]):
        s = CA.score(g, ref[["aviary_id", "species", "day", "err"]])
        out[key] = {**{f"eval_{sp}": s[f"eval_mae_{k}"] for sp, k in (("flamingo", "flamingo"), ("quelea", "quelea"), ("hadada", "ibis"))},
                    "eval_alle": s["eval_mae"], "ibis_tag_mae": s["day_mae"], "ibis_tag_wilcoxon_p": s["day_wilcoxon_p"],
                    "ibis_tag_besser_schlechter_n": s["day_better_worse"]}
    return out


# ---- comparison matrix (WP-810) ---------------------------------------------------------
def compare():
    b = pd.read_csv(RES / "regime_baseline/loo.csv")
    c = pd.read_csv(RES / "regime_custom/loo.csv")
    k = pd.read_csv(RES / "regime_candidates.csv")
    sub_de = {"all": "alle", "einzel": "Einzel", "chor": "Chor"}
    rows = [dict(Verfahren="Referenz (aktuelles System)", Teilmenge="alle", **{sp: REF[sp][0] for sp in SPECIES},
                 **{f"eval_{sp}": REF[sp][1] for sp in SPECIES}, eval_alle=6.33)]
    for sub in ("all", "einzel", "chor"):
        x = b[(b.baseline_feature) & (b.subset == sub) & (b.h_audio == "Teilmenge")].set_index("species").dev_loo_mae
        rows.append(dict(Verfahren="Baseline", Teilmenge=sub_de[sub], **x.to_dict()))
    for sub in ("all", "einzel", "chor"):
        x = c[(c.subset == sub) & c.method.str.startswith("CRNN")].set_index("species").dev_loo_mae
        rows.append(dict(Verfahren="CRNN-Tail", Teilmenge=sub_de[sub], **x.to_dict()))
    for sub in ("all", "einzel", "chor"):
        rows.append(dict(Verfahren="custom_1", Teilmenge=sub_de[sub], note="nicht verfügbar (Tor 1 No-Go)"))
    for cand in CANDIDATES:
        rows.append(dict(Verfahren="kombiniert (WP-809)", Teilmenge=cand, **k[k.candidate == cand].set_index("species").dev_loo_mae.to_dict()))
    sel = k[k.selected].set_index("species")
    rows.append(dict(Verfahren="kombiniert (WP-809)", Teilmenge="gewählt: " + " / ".join(f"{sp[:3]} {sel.candidate[sp]}" for sp in SPECIES),
                     **sel.dev_loo_mae.to_dict()))
    ev = eval_scores()
    for r in rows:
        r.update(ev.get((r["Verfahren"], r["Teilmenge"].split(":")[0]), {}))
        if r["Verfahren"] == "custom_1":
            continue
        if ev and r["Verfahren"] != "Referenz (aktuelles System)":
            r["note"] = "Eval nach freeze.check regime_rules" + (" (Kopfzeile)" if r["Teilmenge"].startswith("gewählt") else "")
    t = pd.DataFrame(rows)
    n = {sp: len(DEV[sp]) for sp in SPECIES}
    t["dev_alle"] = [sum(r[sp] * n[sp] for sp in SPECIES) / sum(n.values()) if all(np.isfinite(r.get(sp, np.nan)) for sp in SPECIES)
                     else np.nan for _, r in t.iterrows()]
    for col in [*(f"eval_{sp}" for sp in SPECIES), "eval_alle", "ibis_tag_mae", "ibis_tag_wilcoxon_p", "ibis_tag_besser_schlechter_n", "note"]:
        if col not in t:
            t[col] = np.nan
    t = t.rename(columns={sp: f"dev_{sp}" for sp in SPECIES})
    cols = ["Verfahren", "Teilmenge", *(f"dev_{sp}" for sp in SPECIES), "dev_alle", *(f"eval_{sp}" for sp in SPECIES),
            "eval_alle", "ibis_tag_mae", "ibis_tag_wilcoxon_p", "ibis_tag_besser_schlechter_n", "note"]
    t = t[cols]
    t.round({c: 2 for c in cols if c != "ibis_tag_wilcoxon_p"}).to_csv(RES / "regime_comparison.csv", index=False)
    tex = t.drop(columns=["note", "ibis_tag_besser_schlechter_n"]).rename(columns=lambda x: x.replace("_", " "))
    cap = "Eval einmal nach dem Freeze, Ibis-Tagesebene gepaarter Wilcoxon gegen die Referenz" if ev else "Eval-Spalten erst nach dem Freeze"
    (RES / "regime_comparison.tex").write_text(tex.to_latex(index=False, na_rep="--", escape=True, label="tab:custom2_regime",
                                                           formatters={"ibis tag wilcoxon p": lambda v: "--" if v != v else f"{v:.3f}"},
                                                           float_format="%.2f",
                                                           caption=rf"custom\_2: Regime-Aufteilung, dev-LOO- und Eval-MAE je Art ({cap})."))
    return t


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    steps = {"dev": dev, "synthetic": synthetic, "eval": evaluate, "compare": compare}
    if cmd not in steps:
        sys.exit(__doc__)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 300, "display.max_colwidth", 80):
        r = steps[cmd]()
        for x in (r.values() if isinstance(r, dict) else r if isinstance(r, tuple) else (r,)):
            print(x, "\n")
