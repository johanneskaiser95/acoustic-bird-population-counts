#!/usr/bin/env python3
"""Seed spread per trained approach (WP-V-07). A single seed is one draw -- for the ibis counter the draws differ as
much as methods do -- so every trained approach is reported as a distribution over its seeds, next to its all-seed
ensemble. Reads compare_all.csv (run compare_all.py first) -> seed_spread.csv.

  kind seeds     one row per (approach, variant) with per-seed rows: eval MAE mean, SD (ddof 1), min, max
  kind ensemble  variant *_ens<n> (median over n seeds), new_approach 'select' (the reference: seeds 0-2 pooled) and
                 custom_6 'main' (median over its 3 'all' counters; reduced seed scheme, no per-seed rows)
eval_mae / dev_loo_mae here = MAE over the target rows the approach predicts (n_eval_rows; crnn_r1: quelea + ibis only).
p_beats_ref    share of (seed, reference seed) pairs with a lower eval MAE than new_approach 'select_seed', ties 1/2;
               6-row approaches only.

    ./seed_spread.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
TRAINED = ["new_approach", "r1_yang_crnn", "crnn_r1", "custom_1", "custom_6", "custom_11"]
SPK = ["flamingo", "quelea", "ibis"]
POOLED = {("new_approach", "select"): 3, ("custom_6", "main"): 3}     # seed-free main rows that pool n seeds internally
NOTE = {("new_approach", "select"): "Referenz 6,33: select.py über Seeds 0-2 (Median der Clip-Statistik je Voliere)",
        ("new_approach", "select_seed"): "select.py auf einem Seed (CLIPDIR = dieser Seed), Auswahl läuft je Seed neu",
        ("new_approach", "select_fixed"): "Diagnose: Kandidaten der Referenz fest, nur der Zähler-Seed wechselt",
        ("r1_yang_crnn", "v1"): "Sensitivitätsvariante v1, nicht auf 5 Seeds erweitert",
        ("r1_yang_crnn", "v2"): "Flamingo CRNN v2 + OLS(mu, sigma); Quelea/Ibis Baseline-Rezept (seed-unabhängig)",
        ("crnn_r1", "1param"): "nur Quelea + Ibis (4 Eval-Zeilen), Zähler mu / r",
        ("new_approach", "select_ens5"): "select.py über Seeds 0-4 (Median der Clip-Statistik), Auswahl neu auf dev",
        ("r1_yang_crnn", "v2_ens5"): "Median der 5 Seed-Vorhersagen je Zeile",
        ("crnn_r1", "1param_ens5"): "Median der 5 Seed-Vorhersagen je Zeile; nur Quelea + Ibis",
        ("custom_1", "main"): "Encoder-Seeds 0-2 (nodesc), nur Hadada-Ibis; Eval eingefroren nur mit Seed 1 (WP-505)",
        ("custom_1", "set_counter"): "Nebenvariante Set-Zähler, Encoder-Seeds 0-2, nur dev",
        ("custom_6", "main"): "reduziertes Seed-Schema (WP-C6-04): LOO-Zähler nur Seed 0, Eval = Median der 3 'all'-Seeds, keine Seed-Zeilen",
        ("custom_11", "main"): "Hauptvariante lambda 0,1; Seeds 0-4, eingefroren ist das Median-Ensemble",
        ("custom_11", "lam0_main"): "Kontrolle lambda = 0 (Nebenergebnis, keine Hauptvariante); Seeds 0-4",
        "custom_11": "Nebenvariante der Aggregation, nur dev (WP-C11-04)"}


def stats(g: pd.DataFrame, ref: np.ndarray) -> dict:
    ev = g[[f"eval_mae_{k}" for k in SPK]].mean(axis=1, skipna=True).dropna()     # 2 rows per species -> row MAE
    n_rows = int(g.n_eval_rows.max()) if g.n_eval_rows.notna().any() else 0
    out = {"n_seeds": int(g.seed.notna().sum()), "seeds": " ".join(str(int(s)) for s in g.seed.dropna()),
           "n_eval_rows": n_rows}
    dv = g[[f"dev_loo_mae_{k}" for k in SPK]]                                        # dev rows: flamingo 4, quelea 2, ibis 2
    w = dv.notna() * np.array([4, 2, 2])
    dv = ((dv.fillna(0) * w).sum(axis=1) / w.sum(axis=1).replace(0, np.nan)).dropna()
    for c, x in (("eval_mae", ev), *[(f"eval_mae_{k}", g[f"eval_mae_{k}"].dropna()) for k in SPK], ("dev_loo_mae", dv)):
        out.update({f"{c}_mean": x.mean() if len(x) else np.nan, f"{c}_sd": x.std(ddof=1) if len(x) > 1 else np.nan})
        if c == "eval_mae":
            out.update(eval_mae_min=x.min() if len(x) else np.nan, eval_mae_max=x.max() if len(x) else np.nan)
    out["p_beats_ref"] = np.mean([(a < b) + 0.5 * (a == b) for a in ev for b in ref]) if n_rows == 6 and len(ev) and len(ref) else np.nan
    out["status"] = ("ok" if len(ev) == len(g) else f"teilweise (Eval für {len(ev)} von {len(g)} Seeds)" if len(ev)
                     else "nur dev" if len(dv) else "keine Eval-Zeilen")
    return out


def main() -> None:
    ca = pd.read_csv(HERE / "compare_all.csv")
    ca["seed"] = ca.seed.astype("Int64")
    r = ca[(ca.approach == "new_approach") & (ca.variant == "select_seed")]
    ref = r[[f"eval_mae_{k}" for k in SPK]].mean(axis=1).to_numpy()
    out = []
    for a in TRAINED:
        g = ca[(ca.approach == a) & ca.variant.notna()]
        if g.empty:
            out.append({"approach": a, "variant": "", "kind": "", "status": "keine Zeilen", "note": NOTE.get(a, "")}); continue
        for var, gv in g.groupby("variant", sort=False):
            sd, en = gv[gv.seed.notna()], gv[gv.seed.isna()]
            named = var.rsplit("_", 1)[-1].startswith("ens") or (a, var) in POOLED
            if len(sd):
                out.append({"approach": a, "variant": var, "kind": "seeds", **stats(sd, ref), "note": NOTE.get((a, var), NOTE.get(a, ""))})
            if len(en) and (len(sd) or named):             # an approach's own seed-free row of a seeded variant = its ensemble
                n = len(sd) or POOLED.get((a, var)) or int(var.rsplit("ens", 1)[-1])
                out.append({"approach": a, "variant": var, "kind": "ensemble", **stats(en, ref), "n_seeds": n,
                            "seeds": " ".join(str(int(x)) for x in sd.seed) if len(sd) else f"0-{n - 1}", "note": NOTE.get((a, var), NOTE.get(a, ""))})
        if not any(o["approach"] == a for o in out):
            out.append({"approach": a, "variant": "", "kind": "", "status": "keine Seed-Zeilen", "note": NOTE.get(a, "")})
    df = pd.DataFrame(out)
    df["n_seeds"] = df.n_seeds.astype("Int64"); df["n_eval_rows"] = df.n_eval_rows.astype("Int64")
    df.round(4).to_csv(HERE / "seed_spread.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 12):
        print(df[["approach", "variant", "kind", "n_seeds", "n_eval_rows", "eval_mae_mean", "eval_mae_sd", "eval_mae_min",
                  "eval_mae_max", "dev_loo_mae_mean", "p_beats_ref", "status"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
