#!/usr/bin/env python3
"""WP-V-04 baseline combination 'v04_select', rule written in the WP before any eval: per species the candidate with
the smallest dev-LOO MAE among the frozen main variants of all approaches, plus one inverse-variance combination
('v04_ivw') of the approaches whose main variant reports 95 % intervals. The selection reads dev rows only (eval rows
are dropped on load); eval rows are assembled once, after the freeze, and never feed back.

    ./v04_select.py --freeze   dev only -> v04_select_prereg.json (custom_1/freeze.py record: sha256 + selection)
    ./v04_select.py            check the record, recompute the selection, assemble eval -> v04_select_predictions.csv

Fixed before the dev table was computed:
  candidate   summary.yaml main_variant: its seed-free rows, else the WP-V-07 all-seed ensemble '<main>_ens<n>', else
              the frozen eval seed (custom_1: 1); a candidate needs every dev and eval target row of the species.
  v04_ivw     log space, because the intervals are multiplicative (custom_7 quelea [21; 720] around 152):
              sigma = ln(hi95 / lo95) / 3.92, weight 1 / sigma^2 on ln(pred); only closed intervals (lo95 > 0, hi95
              finite) carry a variance, custom_4's open ones drop out row by row.
  selection   smallest species dev-LOO MAE; tie -> the reference if it is tied, else smaller 8-row dev-LOO, else name.
  nested      per species and held-out dev aviary, the same rule on the other rows (selection effect only: the
              components' own LOO rates still saw the held-out aviary).
  consistent  sensitivity, same rule without candidates whose dev rows come from another pipeline run than their
              eval rows (r2 main: dev-LOO on the authors' detector features, eval from our run of Leon's settings).
"""
from __future__ import annotations
import argparse, importlib.util, json
from pathlib import Path
import numpy as np, pandas as pd, yaml
from summary_schema import approach_dirs

HERE = Path(__file__).resolve().parent
APPR = HERE.parent
ROOT = APPR.parent
REC = HERE / "v04_select_prereg.json"
OUT = HERE / "v04_select_predictions.csv"
SP = ["Greater flamingo", "Red-billed quelea", "Hadada ibis"]
N_DEV = {"Greater flamingo": 4, "Red-billed quelea": 2, "Hadada ibis": 2}
REF = "new_approach"
FROZEN_SEED = {"custom_1": 1}
INCONSISTENT = {"r2_leon_stochastic_ratio": "dev-LOO aus den Detektor-Merkmalen der Autoren, Eval aus eigenem Lauf mit Leons Einstellungen"}
COLS = ["aviary_id", "species", "split", "level", "day", "predicted_count", "lo95", "hi95", "seed", "variant", "method"]
IVW = "v04_ivw"
TARGETS = {"dev": {"Greater flamingo": (2, 4, 5, 6), "Red-billed quelea": (1, 3), "Hadada ibis": (2, 4)},
           "eval": {"Greater flamingo": (4, 8), "Red-billed quelea": (1, 2), "Hadada ibis": (6, 7)}}     # the public target list


def freeze_mod():
    spec = importlib.util.spec_from_file_location("freeze", APPR / "archived/custom_1/freeze.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def candidates(split: str) -> dict[str, pd.DataFrame]:
    """approach -> its main-variant target rows of one split (aviary level; ibis day rows kept for the eval split)."""
    out = {}
    for sy in (d / "summary.yaml" for d in approach_dirs() if (d / "summary.yaml").exists()):
        s = yaml.safe_load(sy.read_text(encoding="utf-8"))
        p, v = ROOT / s["predictions"], s.get("main_variant")
        if v is None or not p.exists():
            continue
        d = pd.read_csv(p, dtype={"day": str, "variant": str, "method": str})
        d = d[(d.split == split) & d.species.isin(SP)]                                  # eval rows never reach dev code
        d = d[[a in {f"{split}_aviary_{k}" for k in TARGETS[split][sp]} for a, sp in zip(d.aviary_id, d.species)]]
        d = d.assign(seed=d.seed.astype("Int64"), variant=d.variant.fillna("main"))
        g = d[d.variant == v]
        if g.seed.isna().any():
            g = g[g.seed.isna()]
        elif ens := sorted(x for x in d.variant.unique() if x.startswith(f"{v}_ens")):
            g = d[d.variant == ens[-1]]
        elif s["name"] in FROZEN_SEED:
            g = g[g.seed == FROZEN_SEED[s["name"]]]
        else:
            continue
        out[s["name"]] = g.assign(source=f"{s['name']} · {g.variant.iloc[0] if len(g) else v}")
    return out


def targets(split: str) -> pd.DataFrame:
    t = pd.DataFrame([(f"{split}_aviary_{k}", sp) for sp, ks in TARGETS[split].items() for k in ks], columns=["aviary_id", "species"])
    if split == "dev":                                                                    # eval counts are never read here
        gt = pd.read_csv(ROOT / "data/biodcase2026/metadata/ground_truth.csv").rename(columns={"common_name": "species"})
        t = t.merge(gt[["aviary_id", "species", "count"]], on=["aviary_id", "species"], validate="1:1")
    return t


def ivw(c: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    parts = pd.concat([g[g.level == "aviary"].assign(approach=a) for a, g in c.items()
                       if (g.level == "aviary").any() and g.hi95.notna().any()])
    for (av, sp), g in parts.groupby(["aviary_id", "species"]):
        g = g[(g.lo95 > 0) & np.isfinite(g.hi95) & (g.predicted_count > 0)]
        if g.empty:
            continue
        w = 1 / (np.log(g.hi95 / g.lo95) / 3.92) ** 2
        mu, se = float((w * np.log(g.predicted_count)).sum() / w.sum()), float(1 / np.sqrt(w.sum()))
        rows.append(dict(aviary_id=av, species=sp, split=g.split.iloc[0], level="aviary", day=None,
                         predicted_count=int(round(np.exp(mu))), lo95=round(np.exp(mu - 1.96 * se), 2),
                         hi95=round(np.exp(mu + 1.96 * se), 2), seed=pd.NA, variant=IVW,
                         method="log inverse-variance: " + " + ".join(f"{a} {x:.2f}" for a, x in zip(g.approach, w / w.sum())),
                         source=f"{IVW} ({' + '.join(sorted(set(parts.approach)))})"))
    return pd.DataFrame(rows)


def dev_table() -> tuple[pd.DataFrame, dict]:
    c = candidates("dev")
    c[IVW] = ivw(c)
    t = targets("dev")
    rows = []
    for a, g in c.items():
        m = t.merge(g[g.level == "aviary"], on=["aviary_id", "species"])
        m["abs_err"] = (m.predicted_count - m["count"]).abs()
        rec = {"approach": a, "source": g.source.iloc[0] if len(g) else a}
        for sp in SP:
            e = m[m.species == sp].abs_err
            rec[sp] = float(e.mean()) if len(e) == N_DEV[sp] else np.nan
        rec["all8"] = float(m.abs_err.mean()) if len(m) == 8 else np.nan
        rows.append(rec)
    return pd.DataFrame(rows), {a: g for a, g in c.items()}


def pick(tab: pd.DataFrame, col: str) -> str:
    """smallest col; tie -> reference, else smaller 8-row dev-LOO, else name"""
    x = tab.dropna(subset=[col])
    best = x[np.isclose(x[col], x[col].min())]
    if REF in set(best.approach):
        return REF
    return best.assign(k=best.all8.fillna(np.inf)).sort_values(["k", "approach"]).approach.iloc[0]


def select(tab: pd.DataFrame, c: dict, exclude=()) -> dict:
    tab = tab[~tab.approach.isin(exclude)]
    t = targets("dev")
    out = {}
    for sp in SP:
        ok = tab.dropna(subset=[sp])
        a = pick(ok, sp)
        nested = []
        for h in t[t.species == sp].aviary_id:                                            # hold out one dev aviary
            inner = []
            for b in ok.approach:
                m = t[(t.species == sp) & (t.aviary_id != h)].merge(c[b][c[b].level == "aviary"], on=["aviary_id", "species"])
                inner.append({"approach": b, sp: float((m.predicted_count - m["count"]).abs().mean()),
                              "all8": ok.set_index("approach").all8[b]})
            ch = pick(pd.DataFrame(inner), sp)
            row = c[ch][(c[ch].aviary_id == h) & (c[ch].species == sp) & (c[ch].level == "aviary")].iloc[0]
            nested.append({"held_out": h, "chosen": ch, "abs_err": int(abs(row.predicted_count - t[(t.aviary_id == h) & (t.species == sp)]["count"].iloc[0]))})
        runner = ok[ok.approach != a].sort_values(sp).head(3)
        out[sp] = {"approach": a, "source": ok.set_index("approach").source[a], "dev_loo_mae": float(ok.set_index("approach")[sp][a]),
                   "runners_up": [f"{r.approach} {r[sp]:.2f}" for _, r in runner.iterrows()],
                   "nested": nested, "nested_mae": float(np.mean([n["abs_err"] for n in nested]))}
    return out


def assemble(sel: dict, c_eval: dict, variant: str) -> pd.DataFrame:
    parts = []
    for sp, s in sel.items():
        g = c_eval[s["approach"]]
        g = g[g.species == sp]
        parts.append(g.assign(variant=variant, method=s["source"] + " · " + g.method.fillna("")))
    return pd.concat(parts)[COLS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    fz = freeze_mod()
    tab, c = dev_table()
    sel, con = select(tab, c), select(tab, c, exclude=INCONSISTENT)
    meta = {"rule": __doc__.split("Fixed before the dev table was computed:")[1].strip(), "inconsistent": INCONSISTENT,
            "dev_table": json.loads(tab.to_json(orient="records")), "selection": sel, "selection_consistent": con}
    if ap.parse_args().freeze:
        print(fz.freeze(HERE, ["v04_select.py"], meta=meta, out=REC))
    else:
        rec = fz.check(HERE, path=REC, log=True)
        assert rec["meta"]["selection"] == json.loads(json.dumps(sel)), "dev selection changed since the freeze"
        assert rec["meta"]["selection_consistent"] == json.loads(json.dumps(con)), "dev selection changed since the freeze"
        ce = candidates("eval")
        ce[IVW] = ivw(ce)
        tgt = targets("eval")
        for a in {s["approach"] for s in [*sel.values(), *con.values()]}:
            sps = [sp for sp, x in [*sel.items(), *con.items()] if x["approach"] == a]
            got = tgt[tgt.species.isin(sps)].merge(ce[a][ce[a].level == "aviary"], on=["aviary_id", "species"])
            assert len(got) == 2 * len(set(sps)), f"{a}: eval target rows missing"
        dev = pd.concat([assemble(sel, c, "v04_select"), assemble(con, c, "v04_select_consistent"), c[IVW][COLS]])
        ev = pd.concat([assemble(sel, ce, "v04_select"), assemble(con, ce, "v04_select_consistent"), ce[IVW][COLS]])
        pd.concat([dev, ev]).to_csv(OUT, index=False)
        print(OUT)
    with pd.option_context("display.width", 200):
        print(tab.round(2).to_string(index=False))
    for name, s in (("v04_select", sel), ("v04_select_consistent", con)):
        for sp, x in s.items():
            print(f"{name:<22} {sp:<18} {x['source']:<45} dev-LOO {x['dev_loo_mae']:6.2f}  nested {x['nested_mae']:6.2f}  next: {', '.join(x['runners_up'])}")


if __name__ == "__main__":
    main()
