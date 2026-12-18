#!/usr/bin/env python3
"""Final comparison of the thesis (WP-V-04): one headline row per approach = its FROZEN main variant (summary.yaml
main_variant, never the eval-best variant), side results labelled as such, and the WP-V-04 combination v04_select.

Why beside compare_all.csv: that file holds every (approach, variant, seed); the thesis needs one row per approach and
paired statistics against the reference. Six eval rows carry little, so the table shows a bootstrap interval over the
rows instead of a test, next to the ibis day-level Wilcoxon (16 days) and the seed spread (WP-V-07).

    ./compare_all.py > compare_all.txt && ./seed_spread.py && ./comparison.py   -> comparison.csv, comparison.tex

Headline of a seeded main variant: its seed-free row (the approach's own ensemble), else the frozen eval seed
(custom_1: 1), else the mean over seeds (r1 v2, crnn_r1). delta_base = eval MAE minus that of the pipeline the approach
modifies (BASE, same rows): together with stages_changed this answers "what does each stage bring".
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np, pandas as pd, yaml
import compare_all as CA
from summary_schema import approach_dir, approach_dirs

HERE = Path(__file__).resolve().parent
APPR = HERE.parent
REF = CA.REF                                                                           # ("new_approach", "select")
FROZEN_SEED = {"custom_1": 1}
SEED_VARIANT = {REF: "select_seed"}                                                     # the reference's own per-seed runs
BASE = {**dict.fromkeys(["r1_yang_crnn", "r2_leon_stochastic_ratio", "r3_you_detector_ensemble", "crnn_r1", "new_approach",
                         "custom_1", "custom_3", "custom_8", "diarization_try"], ("baseline", "main")),
        **dict.fromkeys(["custom_2", "custom_4", "custom_5", "custom_6", "custom_7", "custom_9", "custom_10"], REF),
        "custom_11": ("custom_11", "lam0_main"),                                         # its own λ = 0 control is the exact base
        # mix variants (WP-M-11): the pipeline each one modifies
        "new_approach_new": REF, "synthaug_new": REF, "baseline_new": ("baseline", "main"), "r1_yang_new": ("r1_yang_crnn", "v2")}
LABEL = {"new_approach": "Referenz (Tail)", "baseline": "Baseline (Rang 4)", "r1_yang_crnn": "r1 Yang CRNN",
         "r2_leon_stochastic_ratio": "r2 Leon estoc", "r3_you_detector_ensemble": "r3 You Ensemble", "crnn_r1": "CRNN r1 Qu./Ib.",
         "custom_1": "c1 Identität", "custom_2": "c2 Regime", "custom_3": "c3 artübergr.", "custom_4": "c4 N-Mixture",
         "custom_5": "c5 Kohärenz", "custom_6": "c6 In-Domain", "custom_7": "c7 Kurvenform", "custom_8": "c8 Inventar",
         "custom_9": "c9 Aktivitätsnorm", "custom_10": "c10 Pegel", "custom_11": "c11 Additivität",
         "diarization_try": "Diarisierung (BirdNET)", "new_approach_new": "mix: Referenz + MCM", "baseline_new": "mix: Baseline + MCM",
         "r1_yang_new": "mix: r1 + MCM", "synthaug_new": "Referenz-Zähler + gen. Rufe"}
NOTE = {"new_approach": "3-Seed-Ensemble; Einzelseeds 5.17-11.50 (WP-V-07)", "baseline": "eigene Reproduktion, Leaderboard 24.50",
        "r1_yang_crnn": "Kopf = Mittel über 5 Seeds; OLS mit 3 Parametern auf 4 dev-Punkte",
        "r2_leon_stochastic_ratio": "dev-LOO auf den Detektor-Merkmalen der Autoren, Eval aus eigenem Lauf mit Leons Einstellungen; "
                                    "ein Detektorlauf für beides: 15.17",
        "r3_you_detector_ensemble": "Flamingo nicht reproduzierbar; Quelea/Ibis = Baseline-Rezept", "crnn_r1": "nur Quelea und Ibis",
        "custom_1": "nur Ibis, explorativ; Eval nur mit Seed 1 (eingefroren), dev 3 Encoder-Seeds",
        "custom_3": "36 Nicht-Zielpaare; 95-%-Intervalle etwa Faktor 100 breit", "custom_4": "N-Schätzung am Gitterende 500, Intervalle offen",
        "custom_5": "Kohärenz nur auf echten Stereo-Zeilen, sonst Referenz", "custom_6": "Median der 3 all-Seeds (reduziertes Seed-Schema)",
        "custom_7": "Potenzkurve (b 0.687) extrapoliert schlechter als linear", "custom_8": "American -> Greater Flamingo umgebucht",
        "custom_9": "Flamingo tail_active, Quelea det_hm, Ibis tail_active", "custom_11": "lambda 0.1 (Rückfallregel), 10 von 15 Läufen kollabiert",
        "diarization_try": "kalibrierungsfrei; kein Kandidat besteht den Kanaltest, Rückfall BirdNET/pad/L2 (No-Go)"}
ORDER = ["new_approach", "baseline", "r1_yang_crnn", "r2_leon_stochastic_ratio", "r3_you_detector_ensemble", "crnn_r1",
         *[f"custom_{k}" for k in range(1, 12)], "diarization_try"]
ORDER += [n for n in ("new_approach_new", "baseline_new", "r1_yang_new", "synthaug_new") if (APPR / "mix" / n / "summary.yaml").exists()]
SIDE = [("custom_11", "lam0_main", "c11 λ=0-Kontrolle", "Kontrolle ohne Additivitätsterm, 5-Seed-Ensemble; keine Hauptvariante"),
        ("custom_7", "curve_lin0", "c7 linear", "Referenzrezept (linear durch 0); die synthetische Regel wählte vorab die Potenz")]
V04 = [("v04_select", "Kombination (WP-V-04)", "v04_select", "je Art dev-LOO-bester Hauptansatz inkl. v04_ivw; eingefroren vor Eval"),
       ("v04_select_consistent", "Kombination, Sensitivität", "v04_select ohne r2", "gleiche Regel ohne r2 (dev-LOO nicht aus dem Eval-Lauf)"),
       ("v04_ivw", "Kombinationskandidat", "v04_ivw", "log-inverse-Varianz über c3, c4, c7 (nur geschlossene Intervalle)")]
STAGES = {"data": "D", "detector": "T", "clip": "C", "aviary": "V", "estimator": "S"}
SPK = ["flamingo", "quelea", "ibis"]
METRICS = ["n_eval_rows", "eval_mae", *[f"eval_mae_{k}" for k in SPK], "dev_loo_mae", *[f"dev_loo_mae_{k}" for k in SPK],
           "nontarget_n", "nontarget_mae", "coverage95", "day_n", "day_mae", "day_better_worse", "day_wilcoxon_p", "lb_mae"]


def with_truth(d: pd.DataFrame, T: pd.DataFrame) -> pd.DataFrame:
    m = d.merge(T, on=["aviary_id", "species"], how="left")
    return m.assign(err=m.predicted_count - m.true_count)


def rows_of(pred: pd.DataFrame, name: str, variant: str) -> tuple[pd.DataFrame, str]:
    """the rows that make the headline of (name, variant) and how they were chosen"""
    g = pred[pred.variant == variant]
    if g.seed.isna().any():
        return g[g.seed.isna()], "eigene Zeile" if not g.seed.notna().any() else f"Ensemble ({g.seed.dropna().nunique()} Seeds)"
    if name in FROZEN_SEED:
        return g[g.seed == FROZEN_SEED[name]], f"eingefrorener Seed {FROZEN_SEED[name]}"
    return g, f"Mittel über {g[g.split == 'eval'].seed.nunique()} Seeds"


def row_err(m: pd.DataFrame) -> pd.Series:
    """|err| per eval target row; seeded rows averaged over seeds (expected error of one seed)"""
    e = m[(m.split == "eval") & (m.level == "aviary") & (m.is_target == 1)]
    return e.assign(a=e.err.abs()).groupby(["aviary_id", "species"]).a.mean()


def boot(a: pd.Series, r: pd.Series, B: int = 20000) -> dict:
    k = a.index.intersection(r.index)
    x = (a[k] - r[k]).to_numpy(float)
    if not len(x):
        return {}
    d = x[np.random.default_rng(0).integers(0, len(x), (B, len(x)))].mean(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return dict(delta_ref=x.mean(), delta_ref_lo95=lo, delta_ref_hi95=hi, p_boot_better=(d < 0).mean(), n_paired_rows=len(x))


def main():
    T = CA.truth()
    ca = pd.read_csv(HERE / "compare_all.csv", dtype={"variant": str, "day_better_worse": str})
    ca["seed"] = ca.seed.astype("Int64")
    ss = pd.read_csv(HERE / "seed_spread.csv", dtype={"variant": str})
    summ = {d.name: yaml.safe_load((d / "summary.yaml").read_text(encoding="utf-8")) for d in approach_dirs() if (d / "summary.yaml").exists()}
    preds = {n: with_truth(CA.load(approach_dir(n) / "predictions.csv"), T) for n in summ if (approach_dir(n) / "predictions.csv").exists()}
    ref_seed = ca[(ca.approach == REF[0]) & (ca.variant == "select_seed")].eval_mae.dropna().to_numpy()
    ref_day = preds[REF[0]]
    ref_day = ref_day[(ref_day.variant == REF[1]) & (ref_day.level == "day") & (ref_day.split == "eval")][["aviary_id", "species", "day", "err"]]
    errs, out = {}, []

    def entry(name, variant, role, label, note, m, how, metrics):
        s = summ.get(name, {})
        e = row_err(m)
        errs[(name, variant)] = e
        r = dict(approach=name, variant=variant, role=role, label=label, stages_changed=" ".join(s.get("stages_changed", [])),
                 headline=how, **metrics, note=note)
        v7 = SEED_VARIANT.get((name, variant), variant)
        sv = ss[(ss.approach == name) & ((ss.variant == v7) | ss.variant.str.startswith(f"{v7}_ens", na=False))]
        sd, en = sv[(sv.kind == "seeds") & (sv.variant == v7)], sv[sv.kind == "ensemble"]
        if (name, variant) == REF:                                                     # its own row is the 3-seed ensemble
            en = ss[(ss.approach == name) & (ss.variant == "select_ens5")]
        if len(sd):
            x = sd.iloc[0]
            r.update(n_seeds=x.n_seeds, seed_eval_mae_mean=x.eval_mae_mean, seed_eval_mae_sd=x.eval_mae_sd,
                     seed_eval_mae_min=x.eval_mae_min, seed_eval_mae_max=x.eval_mae_max)
        if len(en):
            r.update(ensemble_eval_mae=en.iloc[0].eval_mae_mean, n_seeds=r.get("n_seeds", en.iloc[0].n_seeds))
        per_seed = ca[(ca.approach == name) & (ca.variant == variant) & ca.seed.notna()].eval_mae.dropna().to_numpy() \
            if how.startswith("Mittel") else np.array([metrics.get("eval_mae", np.nan)])
        if len(ref_seed) and metrics.get("n_eval_rows") == 6 and len(per_seed) and not np.isnan(per_seed).any():
            r["p_beats_ref"] = np.mean([(a < b) + 0.5 * (a == b) for a in per_seed for b in ref_seed])
        out.append(r)

    def from_ca(name, variant, how):
        g = ca[(ca.approach == name) & (ca.variant == variant)]
        if how.startswith("Mittel"):
            g = g[g.seed.notna()]
            ev = g[g.eval_mae.notna() | g.n_eval_rows.gt(0)]
            met = {c: ev[c].mean() if c.startswith(("eval", "nontarget", "coverage")) else g[c].mean()
                   for c in METRICS if c not in ("day_better_worse", "day_wilcoxon_p", "n_eval_rows", "day_n")}
            met.update(n_eval_rows=int(ev.n_eval_rows.max()), day_n=int(g.day_n.max()), lb_mae=g.lb_mae.iloc[0])
            return met
        g = g[g.seed.isna()] if g.seed.isna().any() else g[g.seed == FROZEN_SEED[name]]
        return {c: g.iloc[0][c] for c in METRICS}

    for name in ORDER:
        s = summ[name]
        v = s.get("main_variant")
        if name not in preds or v is None:
            out.append(dict(approach=name, variant="", role="entfällt", label=LABEL[name], stages_changed=" ".join(s["stages_changed"]),
                            headline="", note=s["rank_or_status"]))
            continue
        m, how = rows_of(preds[name], name, v)
        entry(name, v, "Referenz" if (name, v) == REF else "Hauptvariante", LABEL[name], NOTE.get(name, ""), m, how, from_ca(name, v, how))
    for name, v, label, note in SIDE:
        m, how = rows_of(preds[name], name, v)
        entry(name, v, "Nebenergebnis", label, note, m, how, from_ca(name, v, how))

    vp = with_truth(CA.load(HERE / "v04_select_predictions.csv"), T)
    rec = json.loads((HERE / "v04_select_prereg.json").read_text())["meta"]
    for v, role, label, note in V04:
        g = vp[vp.variant == v]
        met = CA.score(g, ref_day)
        met["lb_mae"] = np.nan
        key = {"v04_select": "selection", "v04_select_consistent": "selection_consistent"}.get(v)
        if key:
            sel = rec[key]
            met["dev_nested_mae"] = sum(x["nested_mae"] * CA.N_DEV[sp] for sp, x in sel.items()) / 8
            note += " · " + "; ".join(f"{CA.KEY[sp]}: {x['source'].split(' · ')[0]}" for sp, x in sel.items())
        entry(v, v, role, label, note, g, "eigene Zeile", met)
        out[-1]["stages_changed"] = ""

    df = pd.DataFrame(out)
    r_err = errs[REF]
    for i, r in df.iterrows():
        e = errs.get((r.approach, r.variant))
        if e is None:
            continue
        if (r.approach, r.variant) != REF:
            for k, x in boot(e, r_err).items():
                df.loc[i, k] = x
        b = BASE.get(r.approach)
        if b and b in errs and (r.approach, r.variant) != b:
            k = e.index.intersection(errs[b].index)
            df.loc[i, "base"] = f"{b[0]} {b[1]}"
            df.loc[i, "delta_base"] = (e[k] - errs[b][k]).mean()
    for c in ("n_eval_rows", "nontarget_n", "day_n", "n_seeds", "n_paired_rows"):
        df[c] = df[c].astype("Int64")
    cols = ["approach", "variant", "role", "label", "stages_changed", "base", "headline", "n_eval_rows", "eval_mae",
            *[f"eval_mae_{k}" for k in SPK], "dev_loo_mae", *[f"dev_loo_mae_{k}" for k in SPK], "dev_nested_mae",
            "delta_ref", "delta_ref_lo95", "delta_ref_hi95", "p_boot_better", "n_paired_rows", "delta_base",
            "day_n", "day_mae", "day_better_worse", "day_wilcoxon_p", "n_seeds", "seed_eval_mae_mean", "seed_eval_mae_sd",
            "seed_eval_mae_min", "seed_eval_mae_max", "ensemble_eval_mae", "p_beats_ref", "coverage95", "nontarget_n",
            "nontarget_mae", "lb_mae", "note"]
    df = df.reindex(columns=cols)
    df.round({c: 4 for c in cols if c != "day_wilcoxon_p"}).to_csv(HERE / "comparison.csv", index=False)
    st = stages(df)
    (HERE / "comparison.tex").write_text(tex(df, st, rec), encoding="utf-8")
    show = ["label", "variant", "n_eval_rows", "eval_mae", "eval_mae_flamingo", "eval_mae_quelea", "eval_mae_ibis", "dev_loo_mae",
            "delta_ref", "delta_ref_lo95", "delta_ref_hi95", "p_boot_better", "delta_base", "p_beats_ref", "day_better_worse", "day_wilcoxon_p"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df[show].round(2).to_string(index=False)); print(); print(st.to_string(index=False))


def stages(df: pd.DataFrame) -> pd.DataFrame:
    """per stage: the 6-row headline approaches that change it (relative to BASE); reference counted as well"""
    h = df[df.role.isin(["Hauptvariante", "Referenz"]) & (df.n_eval_rows == 6)]
    names = {"data": "Daten (D)", "detector": "Detektor (T)", "clip": "Clip-Zähler (C)", "aviary": "Voliere (V)", "estimator": "Schätzer (S)"}
    groups = [(names[st], h[h.stages_changed.str.split().apply(lambda s: st in s)], st) for st in STAGES]
    groups += [(f"ab {lab}", h[h.base == f"{b[0]} {b[1]}"], None) for b, lab in
               ((("baseline", "main"), "Baseline"), (REF, "Referenz"), (("custom_11", "lam0_main"), "c11 λ=0"))]
    out = []
    for name, g, st in groups:
        b = g.loc[g.eval_mae.idxmin()]
        only = g[g.stages_changed == st] if st else g.iloc[0:0]
        out.append(dict(stage=name, n=len(g), eval_mae_median=g.eval_mae.median(), best=f"{SHORT[b.approach]} {b.eval_mae:.2f}",
                        n_better_than_base=int((g.delta_base < 0).sum()), n_with_base=int(g.delta_base.notna().sum()),
                        delta_base_median=g.delta_base.median(),
                        only_this_stage=", ".join(f"{SHORT[r.approach]} {r.delta_base:+.2f}" for r in only.itertuples()) or "--"))
    return pd.DataFrame(out)


# ---- LaTeX (booktabs; decimal point, not comma) ---------------------------------------------------------------------
SHORT = {"new_approach": "Ref.", "baseline": "Baseline", "r1_yang_crnn": "r1", "r2_leon_stochastic_ratio": "r2", "crnn_r1": "CRNN r1",
         "r3_you_detector_ensemble": "r3", "v04_ivw": "v04_ivw", **{f"custom_{k}": f"c{k}" for k in range(1, 12)},
         "new_approach_new": "mix-Ref.", "baseline_new": "mix-Base", "r1_yang_new": "mix-r1", "synthaug_new": "gen.Rufe"}
VSHORT = {"S3 upstream-cal, leon-det": "S3 up/leon", "v04_select_consistent": "", "v04_select": "", "v04_ivw": ""}
HEAD = {"eigene Zeile": "", "eingefrorener Seed 1": "S1", "Mittel über 5 Seeds": "M5", "Ensemble (5 Seeds)": "E5"}
GROUPS = [("Referenz", "Hauptvariante", "entfällt"), ("Nebenergebnis",), ("Kombination (WP-V-04)", "Kombination, Sensitivität", "Kombinationskandidat")]
OPEN = r"\begin{table}[tbp]\centering\footnotesize\setlength{\tabcolsep}{3pt}"


def n(x, d=2, sign=False):
    if x is None or x is pd.NA or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def esc(s: str) -> str:
    return (str(s).replace("_", r"\_").replace("λ", r"$\lambda$").replace("×", r"$\times$").replace("±", r"$\pm$")
            .replace("≤", r"$\le$").replace("→", r"$\to$"))


def body(df, fmt, groups=GROUPS):
    L = []
    for gi, g in enumerate(groups):
        rows = df[df.role.isin(g)]
        if gi and len(rows):
            L.append(r"\midrule")
        L += [fmt(r) for r in rows.itertuples()]
    return [x for x in L if x]


def tex(df: pd.DataFrame, st: pd.DataFrame, rec: dict) -> str:
    L = [r"% Generated by approaches/comparison.py (WP-V-04). Needs booktabs. Decimal separator: point.",
         r"% Stages: D data, T detector, C clip, V aviary (Voliere), S estimator (Schätzer), relative to column 'base' of comparison.csv.", ""]

    def t1(r):
        if r.role == "entfällt":
            return f"{esc(r.label)} & -- & & \\multicolumn{{6}}{{l}}{{entfällt (No-Go im Vortest)}} \\\\"
        return (f"{esc(r.label)} & {esc(VSHORT.get(r.variant, r.variant))} & {esc(HEAD.get(r.headline, r.headline))} & "
                f"{n(r.eval_mae)} & {n(r.eval_mae_flamingo)} & {n(r.eval_mae_quelea)} & {n(r.eval_mae_ibis)} & {n(r.dev_loo_mae)} & {n(r.lb_mae)} \\\\")
    L += [OPEN, r"\caption{Gesamtvergleich: eingefrorene Hauptvariante je Ansatz. Eval-MAE auf den 6 Zielzeilen (je Art 2), dev-LOO "
          r"auf 8 Zeilen, LB = Leaderboard. Kopf: leer = eigene Zeile, E5 = eigenes 5-Seed-Ensemble, S1 = eingefrorener Seed 1, "
          r"M5 = Mittel über 5 Seeds. "
          r"Geänderte Stufen je Ansatz: Tabelle~\ref{tab:stufen} und \texttt{comparison.csv}. Mittlerer Block: Nebenergebnisse, "
          r"unterer Block: WP-V-04-Kombination; beide keine Hauptvarianten.}\label{tab:gesamt}",
          r"\begin{tabular}{llcrrrrrr}", r"\toprule",
          r"Ansatz & Variante & Kopf & Eval & Fl. & Qu. & Ib. & dev-LOO & LB \\", r"\midrule",
          *body(df, t1), r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    def t2(r):
        if r.role == "entfällt":
            return ""
        ci = "" if pd.isna(r.delta_ref_lo95) else f"[{n(r.delta_ref_lo95, 1, True)}; {n(r.delta_ref_hi95, 1, True)}]"
        rows = "" if pd.isna(r.n_paired_rows) else str(r.n_paired_rows)
        dw = "" if pd.isna(r.day_better_worse) else r.day_better_worse
        pw = "" if pd.isna(r.day_wilcoxon_p) else f"{r.day_wilcoxon_p:.1e}"
        d = "--" if r.role == "Referenz" else n(r.delta_ref, 2, True)
        return f"{esc(r.label)} & {rows} & {d} & {ci} & {n(r.p_boot_better)} & {dw} & {pw} & {n(r.p_beats_ref)} \\\\"
    L += [OPEN, r"\caption{Paarvergleich gegen die Referenz (Eval-MAE 6.33). $\Delta$: MAE minus Referenz auf den $z$ Zeilen des "
          r"Ansatzes; 95-\%-Bootstrap-Intervall und $P_B$ (Anteil der Ziehungen mit $\Delta<0$) aus 20\,000 Ziehungen über diese "
          r"Zeilen -- bei 6 Zeilen trägt das wenig. Ibis-Tage: besser/schlechter/Tage gegen die Referenz, $p_W$ Wilcoxon. "
          r"$p_\mathrm{ref}$: Anteil der Paare (Seed des Ansatzes, Einzelseed der Referenz), in denen der Ansatz kleiner ist "
          r"(Gleichstand \textonehalf).}\label{tab:paar}",
          r"\begin{tabular}{lrrlrlrr}", r"\toprule",
          r"Ansatz & $z$ & $\Delta$ & 95-\%-KI & $P_B$ & Ibis-Tage & $p_W$ & $p_\mathrm{ref}$ \\", r"\midrule",
          *body(df, t2), r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    def t3(r):
        if pd.isna(r.n_seeds) and pd.isna(r.coverage95) and pd.isna(r.nontarget_mae):
            return ""
        sd = "" if pd.isna(r.seed_eval_mae_sd) else f"{n(r.seed_eval_mae_mean)} $\\pm$ {n(r.seed_eval_mae_sd)}"
        mm = "" if pd.isna(r.seed_eval_mae_sd) else f"{n(r.seed_eval_mae_min)}--{n(r.seed_eval_mae_max)}"
        ns = "" if pd.isna(r.n_seeds) else str(r.n_seeds)
        return (f"{esc(r.label)} & {ns} & {sd} & {mm} & {n(r.ensemble_eval_mae)} & {n(r.coverage95)} & "
                f"{n(r.nontarget_mae)}{'' if pd.isna(r.nontarget_n) or not r.nontarget_n else f' ({r.nontarget_n})'} \\\\")
    L += [OPEN, r"\caption{Streuung und Unsicherheit. Seeds: Eval-MAE über Einzelseeds (Mittel $\pm$ SD, Spanne), Ens.: Ensemble "
          r"aller Seeds (Median je Zeile bzw. der Clip-Statistik); Referenz: Einzelseeds von \texttt{select.py}. Abd.: Anteil der "
          r"Eval-Zielzeilen im 95-\%-Intervall. Nicht-Ziel: MAE auf den Nicht-Zielpaaren (Anzahl).}\label{tab:streuung}",
          r"\begin{tabular}{lrrlrrr}", r"\toprule",
          r"Ansatz & Seeds & Mittel $\pm$ SD & Spanne & Ens. & Abd. 95\,\% & Nicht-Ziel \\", r"\midrule",
          *body(df, t3), r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    L += [OPEN, r"\caption{Was bringt welche Stufe? Hauptvarianten mit 6 Eval-Zeilen nach \texttt{stages\_changed} (relativ zum "
          r"Ausgangspunkt: Baseline, Referenz oder bei c11 die $\lambda=0$-Kontrolle). $\Delta_\mathrm{b}$: Eval-MAE minus "
          r"Ausgangspunkt. Die meisten Ansätze ändern mehrere Stufen; sauber zuordenbar sind nur Ein-Stufen-Ansätze (letzte Spalte). "
          r"Unterer Block: dieselben Ansätze nach Ausgangspunkt.}\label{tab:stufen}",
          r"\begin{tabular}{lrrlrrl}", r"\toprule",
          r"Stufe & $n$ & Median & bester & $\Delta_\mathrm{b}<0$ & Median $\Delta_\mathrm{b}$ & nur diese Stufe \\", r"\midrule"]
    for r in st.itertuples():
        if r.stage.startswith("ab ") and not st.stage.iloc[r.Index - 1].startswith("ab "):
            L.append(r"\midrule")
        L.append(f"{esc(r.stage)} & {r.n} & {n(r.eval_mae_median)} & {esc(r.best)} & {r.n_better_than_base}/{r.n_with_base} & "
                 f"{n(r.delta_base_median, 2, True)} & {esc(r.only_this_stage)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    sp_de = dict(zip(CA.SP, ("Flamingo", "Quelea", "Ibis")))
    L += [OPEN, r"\caption{Auswahlprotokoll der WP-V-04-Kombination, eingefroren vor Eval (\texttt{v04\_select\_prereg.json}): je Art "
          r"der Kandidat mit kleinstem dev-LOO unter den Hauptvarianten und \texttt{v04\_ivw}, Gleichstand $\to$ Referenz. "
          r"Genestet: Auswahl je ausgelassener dev-Voliere auf den übrigen. Eval: MAE der Art auf den 2 Eval-Zeilen.}\label{tab:v04}",
          r"\begin{tabular}{llrrrl}", r"\toprule", r"Art & gewählt & dev-LOO & genestet & Eval & nächste (dev-LOO) \\"]
    for key, var, lab in (("selection", "v04_select", "v04_select"), ("selection_consistent", "v04_select_consistent", "v04_select ohne r2")):
        ev = df[df.variant == var].iloc[0]
        L += [r"\midrule", f"\\multicolumn{{6}}{{l}}{{\\emph{{{esc(lab)}}}: Eval {n(ev.eval_mae)}, dev-LOO {n(ev.dev_loo_mae)}, "
                                                   f"genestet {n(ev.dev_nested_mae)}}} \\\\"]
        for sp, x in rec[key].items():
            a, v = x["source"].split(" · ", 1)
            nxt = ", ".join(f"{SHORT.get(y.split()[0], y.split()[0]).replace('v04_', '')} {y.split()[1]}" for y in x["runners_up"])
            dt = pd.DataFrame(rec["dev_table"])
            if key == "selection_consistent":
                dt = dt[~dt.approach.isin(["r2_leon_stochastic_ratio"])]
            ties = int(np.isclose(dt[sp].astype(float), x["dev_loo_mae"]).sum()) - 1
            nxt = f"{ties} weitere gleichauf" if ties else nxt
            L.append(f"{sp_de[sp]} & {esc(SHORT.get(a, a))} {esc(VSHORT.get(v, v))} & {n(x['dev_loo_mae'])} & "
                     f"{n(x['nested_mae'])} & {n(ev[f'eval_mae_{CA.KEY[sp]}'])} & {esc(nxt)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
