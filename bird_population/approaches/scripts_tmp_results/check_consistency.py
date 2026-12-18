#!/usr/bin/env python3
"""Checks that the thesis tables and the scorer show the same numbers (WP-V-06).

Why: comparison.tex goes into the thesis and derives from compare_all.csv via comparison.csv. A stale output or a
hand edit would put two numbers for the same thing into circulation. A shown number matches its source if
|shown - source| <= half a unit of its last digit (+ the 4-decimal rounding of the csv).

  tex       every cell of tab:gesamt, tab:paar, tab:streuung, tab:stufen (recomputed here) and tab:v04 against
            comparison.csv / v04_select_prereg.json; every decimal number outside tab:stufen (whose medians are
            derived, hence recomputed instead) occurs in comparison.csv / compare_all.csv
  csv       each headline, side and V-04 row of comparison.csv against compare_all.csv, seed_spread.csv and the V-04
            predictions; the WP-K-08 system against its candidate row and k08_decision.json
  rank5     no rank-5 reference in comparison.tex/.csv
Warnings (reported, never failing): stage_matrix.csv differs from stage_matrix.build(); numbers in the free-text
rank_or_status of a summary.yaml that occur in no table (superseded text).

    $PY check_consistency.py     exit 1 on any failure
"""
from __future__ import annotations
import hashlib, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
from summary_schema import approach_dirs

HERE = Path(__file__).resolve().parent
APPR = HERE.parent
SPK = ["flamingo", "quelea", "ibis"]
SPN = dict(zip(["Greater flamingo", "Red-billed quelea", "Hadada ibis"], SPK))
FORBIDDEN = re.compile(r"(?i)\b(rank|rang|platz)[\s-]*5\b|\b5th\b")
NUM = re.compile(r"(?<![\w.,])[+\-−]?\d+[.,]\d+(?:e[+-]?\d+)?")
TOL = 5e-5 + 1e-9


# ---- helpers --------------------------------------------------------------------------------------------------------
def nan(v) -> bool:
    return v is None or v is pd.NA or (isinstance(v, (float, np.floating)) and np.isnan(v))


def parse(s: str) -> tuple[float, float] | None:
    """shown text -> (value, tolerance); None for an empty / dash cell"""
    s = s.strip().replace("−", "-").replace(",", ".").replace("$", "").replace("{", "").replace("}", "")
    if s in ("", "--", "–", "-"):
        return None
    if "e" in s.lower():
        x = float(s)
        m, e = s.lower().split("e")
        return x, 0.5 * 10 ** (int(e) - (len(m.split(".")[1]) if "." in m else 0)) + 1e-12
    d = len(s.split(".")[1]) if "." in s else 0
    return float(s), 0.5 * 10 ** -d + TOL


def same(shown: str, v) -> bool:
    p = parse(shown)
    if p is None or nan(v):
        return p is None and nan(v)
    return abs(p[0] - float(v)) <= p[1]


def in_pool(shown: str, pool: np.ndarray) -> bool:
    x, t = parse(shown)
    return bool(np.any(np.abs(pool - x) <= t))


def pool_of(*frames, extra=()) -> np.ndarray:
    v = [np.asarray(extra, float)]
    for f in frames:
        for c in f.select_dtypes("number").columns:
            v.append(f[c].dropna().to_numpy(float))
    return np.unique(np.concatenate(v))


def json_numbers(o) -> list[float]:
    if isinstance(o, dict):
        return [x for v in o.values() for x in json_numbers(v)]
    if isinstance(o, list):
        return [x for v in o for x in json_numbers(v)]
    if isinstance(o, (int, float)) and not isinstance(o, bool):
        return [float(o)]
    if isinstance(o, str):
        return [parse(m)[0] for m in NUM.findall(o)]
    return []


def unesc(s: str) -> str:
    for a, b in ((r"\_", "_"), (r"$\lambda$", "λ"), (r"$\times$", "×"), (r"$\pm$", "±"), (r"$\le$", "≤"), (r"$\to$", "→")):
        s = s.replace(a, b)
    return s.strip()


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Check:
    def __init__(self, name):
        self.name, self.n, self.problems, self.warnings = name, 0, [], []

    def eq(self, ok: bool, what: str):
        self.n += 1
        if not ok:
            self.problems.append(what)

    def cell(self, shown: str, v, what: str):
        self.eq(same(shown, v), f"{what}: shown {shown!r}, source {v!r}")

    def result(self):
        return self.name, self.n, self.problems, self.warnings


def load():
    ca = pd.read_csv(HERE / "compare_all.csv", dtype={"variant": str, "day_better_worse": str})
    c = pd.read_csv(HERE / "comparison.csv", dtype={"variant": str, "day_better_worse": str})
    c["stages_changed"] = c.stages_changed.fillna("")
    ss = pd.read_csv(HERE / "seed_spread.csv", dtype={"variant": str})
    return ca, c, ss


# ---- comparison.tex --------------------------------------------------------------------------------------------------
def tex_tables(text: str) -> dict:
    out = {}
    for b in re.findall(r"\\begin\{table\}.*?\\end\{table\}", text, re.S):
        lab = re.search(r"\\label\{(tab:[^}]+)\}", b).group(1)
        body = b.split(r"\toprule", 1)[1].split(r"\midrule", 1)[1].split(r"\bottomrule")[0]
        out[lab] = [[x.strip() for x in l.strip()[:-2].split(" & ")] for l in body.splitlines() if l.strip().endswith("\\\\")]
    return out


def check_tex(ca, c) -> Check:
    k = Check("comparison.tex ↔ comparison.csv")
    text = (HERE / "comparison.tex").read_text(encoding="utf-8")
    T = tex_tables(text)
    by = {r.label: r for r in c.itertuples()}
    rows = T["tab:gesamt"]
    k.eq({unesc(r[0]) for r in rows} == set(c.label), f"tab:gesamt rows {sorted({unesc(r[0]) for r in rows} ^ set(c.label))}")
    for r in rows:
        x = by.get(unesc(r[0]))
        if x is None:
            continue
        if "multicolumn" in r[-1]:
            k.eq(x.role == "entfällt" and nan(x.eval_mae), f"tab:gesamt {x.label}: 'entfällt' but role {x.role}")
            continue
        k.eq(unesc(r[1]) in (str(x.variant), "S3 up/leon", ""), f"tab:gesamt {x.label}: variant {r[1]!r} vs {x.variant!r}")
        for s, col in zip(r[3:], ["eval_mae", "eval_mae_flamingo", "eval_mae_quelea", "eval_mae_ibis", "dev_loo_mae", "lb_mae"]):
            k.cell(s, getattr(x, col), f"tab:gesamt {x.label} {col}")
    for r in T["tab:paar"]:
        x = by[unesc(r[0])]
        k.cell(r[1], x.n_paired_rows, f"tab:paar {x.label} z")
        k.cell(r[2], np.nan if x.role == "Referenz" else x.delta_ref, f"tab:paar {x.label} delta_ref")
        ci = re.findall(r"[+\-]?\d+\.\d+", r[3])
        k.eq(len(ci) == 2 or (not ci and nan(x.delta_ref_lo95)), f"tab:paar {x.label} CI {r[3]!r}")
        if len(ci) == 2:
            k.cell(ci[0], x.delta_ref_lo95, f"tab:paar {x.label} lo95")
            k.cell(ci[1], x.delta_ref_hi95, f"tab:paar {x.label} hi95")
        k.cell(r[4], x.p_boot_better, f"tab:paar {x.label} p_boot")
        k.eq(r[5] == ("" if nan(x.day_better_worse) else x.day_better_worse), f"tab:paar {x.label} days {r[5]!r}")
        k.cell(r[6] or "--", x.day_wilcoxon_p, f"tab:paar {x.label} p_W")
        k.cell(r[7], x.p_beats_ref, f"tab:paar {x.label} p_ref")
    for r in T["tab:streuung"]:
        x = by[unesc(r[0])]
        k.cell(r[1] or "--", x.n_seeds, f"tab:streuung {x.label} n_seeds")
        ms = re.findall(r"\d+\.\d+", r[2])
        k.eq(len(ms) == 2 or (not ms and nan(x.seed_eval_mae_sd)), f"tab:streuung {x.label} mean±sd {r[2]!r}")
        for s, col in zip(ms, ["seed_eval_mae_mean", "seed_eval_mae_sd"]):
            k.cell(s, getattr(x, col), f"tab:streuung {x.label} {col}")
        for s, col in zip(re.findall(r"\d+\.\d+", r[3]), ["seed_eval_mae_min", "seed_eval_mae_max"]):
            k.cell(s, getattr(x, col), f"tab:streuung {x.label} {col}")
        k.cell(r[4], x.ensemble_eval_mae, f"tab:streuung {x.label} ensemble")
        k.cell(r[5], x.coverage95, f"tab:streuung {x.label} coverage95")
        nt = re.match(r"([\d.]+|--)(?: \((\d+)\))?", r[6])
        k.cell(nt.group(1), x.nontarget_mae, f"tab:streuung {x.label} nontarget_mae")
        if nt.group(2):
            k.eq(int(nt.group(2)) == x.nontarget_n, f"tab:streuung {x.label} nontarget_n")
    # tab:stufen, recomputed from comparison.csv without comparison.py
    h = c[c.role.isin(["Hauptvariante", "Referenz"]) & (c.n_eval_rows == 6)]
    grp = {"Daten (D)": "data", "Detektor (T)": "detector", "Clip-Zähler (C)": "clip", "Voliere (V)": "aviary",
           "Schätzer (S)": "estimator"}
    base = {"ab Baseline": "baseline main", "ab Referenz": "new_approach select", r"ab c11 λ=0": "custom_11 lam0_main"}
    for r in T["tab:stufen"]:
        st = unesc(r[0])
        g = h[h.stages_changed.str.split().apply(lambda s: grp[st] in s)] if st in grp else h[h.base == base[st]]
        k.eq(int(r[1]) == len(g), f"tab:stufen {st} n {r[1]} vs {len(g)}")
        k.cell(r[2], g.eval_mae.median(), f"tab:stufen {st} median")
        k.cell(r[3].split()[-1], g.eval_mae.min(), f"tab:stufen {st} best")
        a, b = map(int, r[4].split("/"))
        k.eq((a, b) == (int((g.delta_base < 0).sum()), int(g.delta_base.notna().sum())), f"tab:stufen {st} {r[4]}")
        k.cell(r[5], g.delta_base.median(), f"tab:stufen {st} median delta_base")
        only = g[g.stages_changed == grp.get(st, "-")]
        shown = re.findall(r"[+\-]\d+\.\d+", r[6])
        k.eq(len(shown) == len(only), f"tab:stufen {st} single-stage rows {r[6]!r}")
        for s, v in zip(shown, only.delta_base):
            k.cell(s, v, f"tab:stufen {st} single-stage")
    # tab:v04
    rec = json.loads((HERE / "v04_select_prereg.json").read_text())["meta"]
    cur = None
    for r in T["tab:v04"]:
        if r[0].startswith(r"\multicolumn"):
            lab = unesc(re.search(r"\\emph\{(.*?)\}", r[0]).group(1))
            cur = c[c.label == lab].iloc[0]
            key = "selection" if cur.variant == "v04_select" else "selection_consistent"
            for name, col in (("Eval", "eval_mae"), ("dev-LOO", "dev_loo_mae"), ("genestet", "dev_nested_mae")):
                k.cell(re.search(rf"{name} ([\d.]+)", r[0]).group(1), getattr(cur, col), f"tab:v04 {lab} {col}")
            continue
        sp = {"Flamingo": "Greater flamingo", "Quelea": "Red-billed quelea", "Ibis": "Hadada ibis"}[r[0]]
        sel = rec[key][sp]
        k.cell(r[2], sel["dev_loo_mae"], f"tab:v04 {cur.variant} {sp} dev")
        k.cell(r[3], sel["nested_mae"], f"tab:v04 {cur.variant} {sp} nested")
        k.cell(r[4], getattr(cur, f"eval_mae_{SPN[sp]}"), f"tab:v04 {cur.variant} {sp} eval")
        for s in re.findall(r"\d+\.\d+", r[5]):
            k.eq(any(s in x for x in sel["runners_up"]), f"tab:v04 {cur.variant} {sp} runner-up {s}")
    # literal WP criterion: every decimal number in the file occurs in comparison.csv / compare_all.csv (+ V-04 record)
    pool = pool_of(ca, c, extra=json_numbers(rec))
    sweep = re.sub(r"\\begin\{table\}(?:(?!\\end\{table\}).)*tab:stufen.*?\\end\{table\}", "", text, flags=re.S)
    for s in NUM.findall(sweep.replace("--", " -- ")):
        k.eq(in_pool(s, pool), f"comparison.tex: {s} occurs in no source file")
    return k


# ---- comparison.csv against its sources ------------------------------------------------------------------------------
METRICS = ["n_eval_rows", "eval_mae", *[f"eval_mae_{s}" for s in SPK], "dev_loo_mae", *[f"dev_loo_mae_{s}" for s in SPK],
           "coverage95", "nontarget_mae", "day_mae", "lb_mae"]


def check_csv(ca, c, ss) -> Check:
    k = Check("comparison.csv ↔ compare_all.csv, seed_spread.csv")
    for x in c[c.role.isin(["Referenz", "Hauptvariante", "Nebenergebnis"])].itertuples():
        g = ca[(ca.approach == x.approach) & (ca.variant == x.variant)]
        if x.headline.startswith("Mittel"):
            s = g[g.seed.notna()]
            ev = s[s.eval_mae.notna() | s.n_eval_rows.gt(0)]
            src = {m: (ev[m].mean() if m.startswith(("eval", "nontarget", "coverage")) else s[m].mean()) for m in METRICS}
            src.update(n_eval_rows=ev.n_eval_rows.max(), day_mae=np.nan if s.day_mae.isna().all() else x.day_mae)
        else:
            seed = re.search(r"Seed (\d+)", x.headline)
            s = g[g.seed == int(seed.group(1))] if seed and x.headline.startswith("eingefroren") else g[g.seed.isna()]
            k.eq(len(s) == 1, f"{x.approach} {x.variant}: {len(s)} matching rows in compare_all.csv")
            if len(s) != 1:
                continue
            src = s.iloc[0].to_dict()
            k.eq((nan(src["day_better_worse"]) and nan(x.day_better_worse)) or src["day_better_worse"] == x.day_better_worse,
                 f"{x.approach} {x.variant}: day_better_worse")
        for m in METRICS:
            v, w = getattr(x, m), src[m]
            k.eq((nan(v) and nan(w)) or (not nan(v) and not nan(w) and abs(v - w) <= 1e-3),
                 f"{x.approach} {x.variant} {m}: comparison {v} vs compare_all {w}")
        if not nan(x.seed_eval_mae_mean):
            r = ss[(ss.approach == x.approach) & (ss.kind == "seeds")]
            hit = r[np.all([np.isclose(r[f"eval_mae_{s}"], getattr(x, f"seed_eval_mae_{s}"), atol=1e-3, equal_nan=True)
                            for s in ("mean", "sd", "min", "max")], axis=0)]
            k.eq(len(hit) >= 1, f"{x.approach} {x.variant}: seed spread not in seed_spread.csv")
        if not nan(x.ensemble_eval_mae):
            r = ss[(ss.approach == x.approach) & (ss.kind == "ensemble")]
            k.eq(bool(np.isclose(r.eval_mae_mean, x.ensemble_eval_mae, atol=1e-3).any()),
                 f"{x.approach} {x.variant}: ensemble {x.ensemble_eval_mae} not in seed_spread.csv")
    # V-04 rows are not in compare_all.csv: rescore their predictions here
    sys.path.insert(0, str(HERE))
    import compare_all as CA
    T = CA.truth()
    p = pd.read_csv(HERE / "v04_select_predictions.csv", dtype={"variant": str, "day": str})
    p = p[p.level == "aviary"].merge(T, on=["aviary_id", "species"])
    p = p[p.is_target == 1].assign(a=lambda d: (d.predicted_count - d.true_count).abs())
    for x in c[c.approach.str.startswith("v04_")].itertuples():
        for split, pre in (("eval", "eval_mae"), ("dev", "dev_loo_mae")):
            g = p[(p.variant == x.variant) & (p.split == split)]
            k.eq(abs(g.a.mean() - getattr(x, pre)) <= 1e-3, f"{x.variant} {pre}: {g.a.mean()} vs {getattr(x, pre)}")
            for sp, key in SPN.items():
                v = g[g.species == sp].a.mean()
                k.eq(abs(v - getattr(x, f"{pre}_{key}")) <= 1e-3, f"{x.variant} {pre}_{key}: {v} vs {getattr(x, f'{pre}_{key}')}")
    # WP-K-08: the overall system is its frozen candidate, with the dev numbers of the decision record
    kd = json.loads((APPR / "archived/combination/k08_decision.json").read_text())
    cand = kd["overall_system"]["flamingo"]["candidate"]
    a = ca[(ca.approach == "combined") & (ca.variant == "main") & ca.seed.isna()]
    b = ca[(ca.approach == "combination") & (ca.variant == cand) & ca.seed.isna()]
    r = ca[(ca.approach == "new_approach") & (ca.variant == "select")]
    k.eq(len(a) == 1 and len(b) == 1, "combined main / chosen candidate missing in compare_all.csv")
    if len(a) == 1 and len(b) == 1:
        for m in METRICS:
            k.eq((nan(a[m].iloc[0]) and nan(b[m].iloc[0])) or abs(a[m].iloc[0] - b[m].iloc[0]) <= 1e-3, f"combined vs {cand} {m}")
        for v, w, what in ((kd["dev"]["flam_loo"], b.dev_loo_mae_flamingo.iloc[0], "flam_loo"),
                           (kd["dev"]["all8_loo"], b.dev_loo_mae.iloc[0], "all8_loo"),
                           (kd["dev"]["ref"]["flam_loo"], r.dev_loo_mae_flamingo.iloc[0], "ref flam_loo"),
                           (kd["dev"]["ref"]["all8_loo"], r.dev_loo_mae.iloc[0], "ref all8_loo"),
                           (kd["rule_checks"]["1_winner"]["flam_dev_loo"], b.dev_loo_mae_flamingo.iloc[0], "winner")):
            k.eq(abs(v - w) <= 1e-3, f"k08_decision.json {what} {v} vs compare_all.csv {w}")
    return k


def check_rank5() -> Check:
    k = Check("kein Rang 5")
    for f in (HERE / "comparison.tex", HERE / "comparison.csv"):
        if f.exists():
            hit = FORBIDDEN.search(f.read_text(encoding="utf-8"))
            k.eq(hit is None, f"{f.name}: {hit.group(0) if hit else ''}")
    return k


def warnings(ca, c, ss) -> Check:
    k = Check("Hinweise")
    sys.path.insert(0, str(APPR / "archived/combination"))
    try:
        import stage_matrix as SM
        now, old = SM.build().set_index("approach"), pd.read_csv(APPR / "archived/combination/stage_matrix.csv").set_index("approach")
        cols = ["status", *SM.STAGES]
        diff = sorted(set(now.index) ^ set(old.index)) + [a for a in now.index.intersection(old.index)
                                                          if not (now.loc[a, cols].astype(str) == old.loc[a, cols].astype(str)).all()]
        if diff:
            k.warnings.append("combination/stage_matrix.csv is older than stage_matrix.build(): "
                              + ", ".join(diff))
    except Exception as e:                                                             # noqa: BLE001
        k.warnings.append(f"stage_matrix not comparable ({type(e).__name__})")
    pool = pool_of(ca, c, ss)
    for f in (d / "summary.yaml" for d in approach_dirs() if (d / "summary.yaml").exists()):
        t = str(yaml.safe_load(f.read_text(encoding="utf-8")).get("rank_or_status", ""))
        miss = [s for s in NUM.findall(t) if not in_pool(s, pool)]
        if miss:
            k.warnings.append(f"{f.parent.name}/summary.yaml rank_or_status: {', '.join(miss)} in no table (text only)")
    return k


def run() -> list[tuple[str, int, list[str], list[str]]]:
    ca, c, ss = load()
    ks = [check_tex(ca, c), check_csv(ca, c, ss), check_rank5(), warnings(ca, c, ss)]
    return [x.result() for x in ks]


def main():
    res = run()
    print(f"compare_all.csv SHA-256 {sha256(HERE / 'compare_all.csv')}")
    for name, n, probs, warn in res:
        print(f"{'FAIL' if probs else 'ok  '} {name}: {n} checks" + (f", {len(probs)} failed" if probs else ""))
        for p in probs[:40]:
            print("     -", p)
        for w in warn:
            print("     ! ", w)
    bad = sum(len(r[2]) for r in res)
    print("GRÜN" if not bad else f"ROT: {bad} Abweichungen")
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
