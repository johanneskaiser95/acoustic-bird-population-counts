#!/usr/bin/env python3
"""Builds logbuch.ipynb in the project root: every approach with its idea, its deviation from baseline / rank 1 /
rank 2 / reference, its block diagram and its error per species (sections 1 to 3), then the rest of the repository
(sections 4 to 11, logbuch_repo.py: robustness, ablation, MCM, generated calls, scenes, work packages, written work).

Numbers: comparison.csv (the frozen headline per approach, WP-V-04) and compare_all.csv (combination candidates).
Per-aviary predictions: each predictions.csv, rows picked like comparison.py picks them. Texts: summary.yaml (title,
rank_or_status, idee, abweichung). Diagrams: the drawio exports. The notebook imports this file, so every number is read
while it runs; a new approach folder shows up on the next build under "Eigene Ansätze".

    $PY make_logbuch.py      -> logbuch.ipynb (executed in place)
"""
from __future__ import annotations
import re, sys
from datetime import date
from functools import lru_cache
from html import escape
from pathlib import Path

import numpy as np, pandas as pd, yaml
import compare_all as CA
import comparison as CMP
from summary_schema import approach_dir, approach_dirs

HERE = Path(__file__).resolve().parent
APPR = HERE.parent
ROOT = APPR.parent
NB = ROOT / "logbuch.ipynb"
DRAWIO = ROOT / "arbeiten/thesis/abbildungen/drawio"
sys.path.insert(0, str(DRAWIO / "scripts"))
from export import slug                                                               # noqa: E402  page name -> export file

SPECIES = [("flamingo", "Greater flamingo", "Rosaflamingo"), ("quelea", "Red-billed quelea", "Blutschnabelweber"),
           ("ibis", "Hadada ibis", "Hagedasch-Ibis")]
REF, BASELINE = "new_approach", "baseline"
GROUPS = [("Challenge-Einreichungen", "Die vier gewerteten Systeme, nachgebaut ab Rohaudio.",
           ["baseline", "r1_yang_crnn", "r2_leon_stochastic_ratio", "r3_you_detector_ensemble"]),
          ("Referenz", "Das System, an dem alle eigenen Ansätze gemessen werden.", ["new_approach"]),
          ("Übertragung", "Ein Verfahren der Challenge auf weitere Arten übertragen.", ["crnn_r1"]),
          ("Eigene Ansätze", "Jeder ändert mindestens eine Stufe der Pipeline.",
           ["custom_1", "custom_3", "custom_5", "custom_7", "custom_8", "diarization_try"]),
          ("Archivierte eigene Ansätze", "Deutlich schlechter als die Baseline; liegen in approaches/archived/.",
           ["custom_2", "custom_4", "custom_6", "custom_9", "custom_10", "custom_11"]),
          ("Kombinationen", "Mehrere Ansätze nach vorab festgelegten Regeln verbunden.",
           ["v04_select", "combination", "combined"])]
EXTRA = {"v04_select": dict(                                                          # a rule over approaches, no folder
    title="v04_select · je Art der dev-beste Hauptansatz", predictions="approaches/scripts_tmp_results/v04_select_predictions.csv",
    main_variant="v04_select", rank_or_status="Kombination · vor der Eval-Bewertung eingefroren (v04_select_prereg.json)",
    idee="Je Art der Hauptansatz mit dem kleinsten dev-LOO, eingefroren vor der Eval-Bewertung.",
    abweichung="Keine neue Methode, sondern eine Auswahlregel über alle Hauptansätze, einschließlich einer Mittelung nach "
               "inverser Varianz (v04_ivw).", stages_changed=[])}
BASE = {**{k: v[0] for k, v in CMP.BASE.items()}, "combination": REF, "combined": REF}
LABEL = {**CMP.LABEL, "combination": "combination (par_c5_c9)", "combined": "Gesamtsystem (combined)", "v04_select": "v04_select"}
LB = {"baseline": "baseline", "r1_yang_crnn": "r1", "r2_leon_stochastic_ratio": "r2", "r3_you_detector_ensemble": "r3"}
STAGE = {"data": "Daten", "detector": "Detektor", "clip": "Clip", "aviary": "Voliere", "estimator": "Schätzer"}
REF_BG, BASE_BG, GOOD, BAD, MUTED = "#e6f0fb", "#fdf0e6", "#1d7a3a", "#b3261e", "#6b6a66"
FORBIDDEN = re.compile(r"(?i)\b(rank|rang|platz)[\s-]*5\b|\b5th\b")                    # removed on purpose by the user


# ---- reading ---------------------------------------------------------------------------------------------------------
@lru_cache
def cmp() -> pd.DataFrame:
    return pd.read_csv(HERE / "comparison.csv", dtype={"variant": str})


@lru_cache
def ca() -> pd.DataFrame:
    d = pd.read_csv(HERE / "compare_all.csv", dtype={"variant": str, "day_better_worse": str})
    d["seed"] = d.seed.astype("Int64")
    return d


@lru_cache
def summary(name: str) -> dict:
    if name in EXTRA:
        return EXTRA[name]
    f = approach_dir(name) / "summary.yaml"
    return yaml.safe_load(f.read_text(encoding="utf-8")) if f.exists() else {}


def names() -> list[tuple[str, str, list[str]]]:
    """GROUPS plus every approach folder not listed yet (archived ones to the archived group)."""
    known = {n for _, _, ns in GROUPS for n in ns}
    new = [d for d in approach_dirs() if d.name not in known and (d / "summary.yaml").exists()]
    out = []
    for title, text, ns in GROUPS:
        add = [d.name for d in new if (d.parent.name == "archived") == title.startswith("Archiv") and title.endswith("Ansätze")]
        out.append((title, text, ns + add))
    return out


def headline(name: str) -> pd.Series | None:
    """the frozen headline row: comparison.csv, else the seed-free main-variant row of compare_all.csv"""
    c = cmp()
    r = c[(c.approach == name) & ~c.role.isin(["Nebenergebnis"])]
    if len(r):
        return r.iloc[0]
    mv = str(summary(name).get("main_variant", "main"))
    r = ca()[(ca().approach == name) & (ca().variant == mv) & ca().seed.isna()]
    return r.iloc[0] if len(r) else None


def side_results(name: str) -> pd.DataFrame:
    c = cmp()
    return c[(c.approach == name) & (c.role == "Nebenergebnis")]


@lru_cache
def truth() -> pd.DataFrame:
    """CA.truth(); in a checkout without data/ the dev counts come from the copy in the baseline repo (only eval is shown)"""
    try:
        return CA.truth()
    except FileNotFoundError:
        t = pd.concat([pd.read_csv(APPR / "baseline/repo" / f) for f in ("ground_truth.csv", "eval_ground_truth.csv")])
        return t.rename(columns={"common_name": "species", "count": "true_count"})[["aviary_id", "species", "true_count", "is_target"]]


@lru_cache
def eval_rows(name: str) -> pd.DataFrame:
    """eval target rows of the headline: aviary, species, predicted (mean over seeds where the headline is a mean), true"""
    s = summary(name)
    p = ROOT / s.get("predictions", f"approaches/{name}/predictions.csv")
    if not p.exists():
        return pd.DataFrame(columns=["aviary_id", "species", "pred", "true", "n_seeds"])
    m = CMP.with_truth(CA.load(p), truth())
    rows, _ = CMP.rows_of(m, name, str(s.get("main_variant", "main")))
    e = rows[(rows.split == "eval") & (rows.level == "aviary") & (rows.is_target == 1)]
    return (e.groupby(["aviary_id", "species"])
             .agg(pred=("predicted_count", "mean"), true=("true_count", "first"), n_seeds=("predicted_count", "size"))
             .reset_index())


def export_png(name: str) -> Path | None:
    d = summary(name).get("diagram")
    if not d or summary(name).get("diagram_status") != "vorhanden":
        return None
    p = DRAWIO / "export" / f"{slug(d['page'])}.png"
    return p if p.exists() else None


# ---- formatting ------------------------------------------------------------------------------------------------------
def nan(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA


def num(v, d: int = 2, sign: bool = False) -> str:
    if nan(v):
        return "–"
    return f"{v:+.{d}f}".replace(".", ",") if sign else f"{v:.{d}f}".replace(".", ",")


def short(v) -> str:
    """up to two decimals, no trailing zeros (94,25 · 0,5 · 73)"""
    return "–" if nan(v) else f"{v:.2f}".rstrip("0").rstrip(".").replace(".", ",")


def delta(v) -> str:
    if nan(v):
        return "–"
    color = GOOD if v < 0 else BAD if v > 0 else MUTED
    return f'<span style="color:{color}">{num(v, sign=True)}</span>'


def table(head: list[str], rows: list[list[str]], styles: list[str] | None = None, align: list[str] | None = None) -> str:
    align = align or ["left"] + ["right"] * (len(head) - 1)
    th = "".join(f'<th style="text-align:{a};padding:3px 8px;border-bottom:1px solid #999">{h}</th>'
                 for h, a in zip(head, align))
    tr = "".join(f'<tr style="{(styles or [""] * len(rows))[i]}">'
                 + "".join(f'<td style="text-align:{a};padding:3px 8px;border-bottom:1px solid #e3e3e3">{c}</td>'
                           for c, a in zip(r, align)) + "</tr>" for i, r in enumerate(rows))
    return f'<table style="border-collapse:collapse;font-size:13px;margin:4px 0 10px">' \
           f'<thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>'


def show(html: str):
    from IPython.display import HTML, display
    assert not FORBIDDEN.search(html)
    display(HTML(html))


# ---- notebook parts ----------------------------------------------------------------------------------------------------
METRIC_COLS = [*(f"eval_mae_{k}" for k, _, _ in SPECIES), "eval_mae", *(f"dev_loo_mae_{k}" for k, _, _ in SPECIES), "dev_loo_mae"]


def overview_frame() -> pd.DataFrame:
    out = []
    for group, _, ns in names():
        for n in ns:
            h = headline(n)
            out.append(dict(group=group, approach=n, label=LABEL.get(n, n),
                            **{c: (h[c] if h is not None and c in h else np.nan) for c in METRIC_COLS},
                            lb_mae=h.get("lb_mae", np.nan) if h is not None else np.nan))
    return pd.DataFrame(out)


def overview():
    """one row per approach: eval MAE per species (2 aviaries each) and dev-LOO; best value per column in bold"""
    f = overview_frame()
    best = {c: f[c].min() for c in METRIC_COLS}
    rows, styles, group = [], [], None
    for _, r in f.iterrows():
        if r.group != group:
            group = r.group
            rows.append([f"<b>{escape(group)}</b>"] + [""] * (len(METRIC_COLS) + 1))
            styles.append("background:#f4f4f2")
        cells = [f"{escape(r.label)} <span style='color:{MUTED}'>({r.approach})</span>"]
        for c in METRIC_COLS:
            v = num(r[c])
            cells.append(f"<b>{v}</b>" if not nan(r[c]) and np.isclose(r[c], best[c]) else v)
        cells.append(num(r.lb_mae))
        rows.append(cells)
        styles.append(f"background:{REF_BG}" if r.approach == REF else f"background:{BASE_BG}" if r.approach == BASELINE else "")
    head = ["Ansatz", *(f"Eval<br>{de}" for _, _, de in SPECIES), "Eval<br>gesamt",
            *(f"dev-LOO<br>{de}" for _, _, de in SPECIES), "dev-LOO<br>gesamt", "Leader-<br>board"]
    show(table(head, rows, styles) +
         f"<p style='color:{MUTED};font-size:12px'>MAE in Vögeln. Eval je Art = Mittel über die zwei gewerteten "
         f"Eval-Volieren, gesamt = über alle sechs Zeilen. dev-LOO = Leave-one-aviary-out auf den Entwicklungsvolieren. "
         f"Fett = bester Wert der Spalte. Blau = Referenz, orange = Baseline. – = nicht gerechnet.</p>")


def chart():
    """eval MAE per species, one panel per species, log axis (0,5 to 500 birds)"""
    import matplotlib.pyplot as plt
    f = overview_frame()
    f = f[f[[f"eval_mae_{k}" for k, _, _ in SPECIES]].notna().any(axis=1)].iloc[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.32 * len(f) + 1.4), sharey=True)
    for ax, (k, _, de) in zip(axes, SPECIES):
        v = f[f"eval_mae_{k}"]
        colors = ["#2a78d6" if a == REF else "#eb6834" if a == BASELINE else "#8a8984" for a in f.approach]
        ax.barh(range(len(f)), v.fillna(0).clip(lower=0.3), color=colors, height=0.7)
        for y, x in enumerate(v):
            ax.text(max(x, 0.3) * 1.08 if not nan(x) else 0.35, y, short(x), va="center", fontsize=8, color="#333")
        ax.set_xscale("log"); ax.set_xlim(0.3, 2000); ax.set_title(f"{de} · Eval-MAE", fontsize=11)
        ax.grid(axis="x", color="#e1e0d9"); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
    axes[0].set_yticks(range(len(f)), f.label, fontsize=9)
    fig.tight_layout()
    plt.show()


def header(name: str) -> str:
    """markdown of an approach section, built into the notebook (headings stay in the outline)"""
    s = summary(name)
    folder = approach_dir(name) if name not in EXTRA else HERE
    where = folder.relative_to(ROOT).as_posix()
    base = BASE.get(name)
    built = f"baut auf **{LABEL.get(base, base)}** auf" if base and base != name else ""
    stages = ", ".join(STAGE.get(x, x) for x in s.get("stages_changed", []))
    meta = " · ".join(x for x in (f"`{where}`", built, f"geänderte Stufen: {stages}" if stages else "") if x)
    lines = [f"### {s.get('title', name)}", "", meta, "",
             f"**Status:** {s.get('rank_or_status', '–')}", "",
             f"**Idee.** {s.get('idee', s.get('one_liner', '–'))}", "",
             f"**Abweichung.** {s.get('abweichung', '–')}"]
    if s.get("description"):                                                          # the rest of summary.yaml: how, what is unique, caveats
        lines += ["", f"**Umsetzung.** {' '.join(str(s['description']).split())}"]
    for label, key in (("Besonderheiten", "unique"), ("Vorbehalte", "caveats")):
        if s.get(key):
            lines += ["", f"**{label}.**", "", *(f"- {' '.join(str(x).split())}" for x in s[key])]
    return "\n".join(lines)


def section(name: str):
    """block diagram, then the error per species of the frozen headline"""
    from IPython.display import Image, display
    png = export_png(name)
    if png:
        display(Image(filename=str(png), embed=True, width=1100))
    else:
        show(f"<p style='color:{MUTED}'>Kein Blockschaltbild.</p>")
    h, e = headline(name), eval_rows(name)
    if h is None or nan(h.get("eval_mae")) and all(nan(h.get(f"eval_mae_{k}")) for k, _, _ in SPECIES):
        show(f"<p style='color:{MUTED}'>Keine Eval-Zahlen: {escape(str(summary(name).get('rank_or_status', '')))}</p>")
        return
    hb, hr = headline(BASELINE), headline(REF)
    lb = CA.LB.get(LB.get(name, ""), None)
    rows = []
    for i, (k, en, de) in enumerate(SPECIES):
        ev = e[e.species == en].sort_values("aviary_id")
        preds = " · ".join(f"{a.replace('eval_aviary_', 'eval_')}: {num(p, 0 if n == 1 else 1)} / {t:g}"
                           for a, p, t, n in zip(ev.aviary_id, ev.pred, ev.true, ev.n_seeds)) or "–"
        v = h.get(f"eval_mae_{k}")
        rows.append([de, num(h.get(f"dev_loo_mae_{k}")), f"<b>{num(v)}</b>", preds,
                     "–" if name == BASELINE else delta(v - hb[f"eval_mae_{k}"]),
                     "–" if name == REF else delta(v - hr[f"eval_mae_{k}"])] + ([num(lb[i + 1])] if lb else []))
    v = h.get("eval_mae")
    rows.append(["<b>gesamt</b>", num(h.get("dev_loo_mae")), f"<b>{num(v)}</b>", "",
                 "–" if name == BASELINE else delta(v - hb.eval_mae), "–" if name == REF else delta(v - hr.eval_mae)]
                + ([num(lb[0])] if lb else []))
    head = ["Art", "dev-LOO MAE", "Eval MAE", "Eval je Voliere: geschätzt / wahr", "Δ Baseline", "Δ Referenz"] \
        + (["Leaderboard"] if lb else [])
    note = []
    if len(e) and (e.n_seeds > 1).any():
        note.append(f"Geschätzte Zahl = Mittel über {int(e.n_seeds.max())} Seeds, der MAE ist das Mittel der Einzelfehler.")
    for _, r in side_results(name).iterrows():
        note.append(f"Nebenergebnis {escape(r.label)}: Eval {num(r.eval_mae)} (Flamingo {num(r.eval_mae_flamingo)} · "
                    f"Quelea {num(r.eval_mae_quelea)} · Ibis {num(r.eval_mae_ibis)}), dev-LOO {num(r.dev_loo_mae)}.")
    if isinstance(h.get("note"), str):
        note.append(escape(h.note))
    show(table(head, rows, align=["left", "right", "right", "left", "right", "right", "right"])
         + "".join(f"<p style='color:{MUTED};font-size:12px;margin:2px 0'>{x}</p>" for x in note))
    if name == "combination":
        candidates()


def candidates():
    """the eight pre-registered flamingo candidates of combination"""
    c = ca()[(ca().approach == "combination") & ca().seed.isna()].sort_values("eval_mae_flamingo")
    rows = [[f"{r.variant}" + (" <i>(regelgewählt)</i>" if r.variant == summary("combination").get("main_variant") else ""),
             num(r.dev_loo_mae_flamingo), num(r.eval_mae_flamingo), num(r.eval_mae)] for _, r in c.iterrows()]
    show("<p style='margin:8px 0 2px'><b>Alle acht Flamingo-Kandidaten</b> (Quelea und Ibis = Referenz)</p>"
         + table(["Kandidat", "dev-LOO Flamingo", "Eval Flamingo", "Eval gesamt"], rows))


def conclusion():
    """per species: best eval and dev-LOO among all headlines, next to reference and baseline"""
    f = overview_frame()
    rows = []

    def best(col):
        g = f[f[col].notna()]
        if not len(g):
            return "–"
        m = g[col].min()
        who = g[np.isclose(g[col], m)].label.tolist()
        who = ", ".join(who) if len(who) <= 3 else f"{len(who)} Ansätze gleichauf"
        return f"{num(m)} ({escape(who)})"

    for k, _, de in SPECIES:
        rows.append([de, best(f"eval_mae_{k}"), num(headline(REF)[f"eval_mae_{k}"]), num(headline(BASELINE)[f"eval_mae_{k}"]),
                     best(f"dev_loo_mae_{k}")])
    rows.append(["<b>gesamt</b>", best("eval_mae"), num(headline(REF).eval_mae), num(headline(BASELINE).eval_mae),
                 best("dev_loo_mae")])
    show(table(["Art", "bestes Eval (Ansatz)", "Referenz", "Baseline", "bestes dev-LOO (Ansatz)"], rows,
               align=["left", "left", "right", "right", "left"]))


# ---- build ------------------------------------------------------------------------------------------------------------
INTRO = f"""# Logbuch · Bestandsschätzung aus Volierenaudio

BioDCASE 2026 Task 6: Aus Audioaufnahmen von Zoo-Volieren wird geschätzt, wie viele Rosaflamingos, Blutschnabelweber
(Quelea) und Hagedasch-Ibisse darin leben. Gewertet werden je Art zwei Eval-Volieren, also sechs Zeilen.

Das Logbuch fasst das ganze Repository zusammen. Die Abschnitte 1 bis 3 vergleichen alle Ansätze, die Abschnitte 4 bis 11
decken ab, was außerhalb der Ansatz-Ordner liegt.

| Abschnitt | Inhalt | Ordner |
|---|---|---|
| 1 Überblick je Art | Fehler aller Ansätze in einer Tabelle | `approaches/scripts_tmp_results/` |
| 2 Ansätze | Idee, Abweichung, Blockschaltbild und Fehler je Ansatz | `approaches/` |
| 3 Fazit je Art | bester Wert je Art | |
| 4 Belastbarkeit | Nachbau, Mehrwert-Test, Seed-Streuung, Vorversuch | `approaches/scripts_tmp_results/`, `approaches/archived/experiments/` |
| 5 Ablation der Referenz | vier Schalter, Flock-Faktor, Nachprüfungen, synthetischer Prüfstand | `approaches/ablation/` |
| 6 Quellentrennung und MCM | alle Abwandlungen, eigener Separator | `approaches/mix/` |
| 7 Erzeugte Rufe | zwei Generatoren, Vocoder, Hörtest, Rufe im Zähler | `data_gen/`, `approaches/mix/synthaug_*` |
| 8 Szenen | synthetische Volieren und Challenge-Sätze | `data_gen/archive/scene/` |
| 9 Arbeitspakete | jedes Paket mit Stand und Ergebnis | `workpackages/`, `data_gen/workpackages/` |
| 10 Schriftliche Arbeiten | Masterarbeit, Paper, Literatur | `arbeiten/` |
| 11 Wo was liegt | Rechenregeln, Umgebung, Zuordnung Ordner → Abschnitt | `compute_tasks/` |

In Abschnitt 2 hat jeder Ansatz seine **Idee**, die **Abweichung** von Baseline, Rang 1, Rang 2 oder der Referenz, sein
**Blockschaltbild** und seinen **Fehler je Art**. Gezeigt wird immer die vorab eingefrorene Hauptvariante, nicht die auf
Eval beste.

- **Referenz** ist `new_approach`, das beste System dieser Arbeit; **Baseline** ist die offizielle ARIA-Baseline (Rang 4).
- **dev-LOO** = Fehler auf den Entwicklungsvolieren, jede einmal ausgelassen; **Eval** = Fehler auf den gewerteten Volieren.
- Δ < 0 (grün) heißt besser als Baseline bzw. Referenz.

Alle Zahlen werden beim Ausführen aus den Ergebnisdateien gelesen. Quellen der Abschnitte 1 bis 3:
`approaches/scripts_tmp_results/comparison.csv`, `compare_all.csv`, `approaches/*/summary.yaml`,
`approaches/*/predictions.csv`, Diagramme aus `arbeiten/thesis/abbildungen/drawio/export/`; die übrigen Abschnitte nennen
ihre Quellen selbst. Neu erzeugen: `approaches/scripts_tmp_results/make_logbuch.py` (Abschnitte 4 bis 11 aus
`logbuch_repo.py`). Stand: {date.today():%d.%m.%Y}."""
SETUP = 'import sys; sys.path.insert(0, "approaches/scripts_tmp_results")\nimport make_logbuch as L, logbuch_repo as R'


def build() -> Path:
    import nbformat as nbf
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [md(INTRO), code(SETUP), md("## 1 Überblick je Art"), code("L.overview()"), code("L.chart()"),
             md("## 2 Ansätze")]
    for k, (title, text, ns) in enumerate(names(), 1):
        cells.append(md(f"## 2.{k} {title}\n\n{text}"))
        for n in ns:
            cells += [md(header(n)), code(f'L.section("{n}")')]
    cells += [md("## 3 Fazit je Art\n\nBester Wert je Art über alle Hauptvarianten, daneben Referenz und Baseline."),
              code("L.conclusion()")]
    import logbuch_repo                                                               # sections 4 to 11: the rest of the repository
    cells += logbuch_repo.cells(md, code)
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                   "language": "python"}})
    assert not any(FORBIDDEN.search(c.source) for c in cells)
    from nbclient import NotebookClient
    NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    nbf.write(nb, NB)
    return NB


if __name__ == "__main__":
    print(build())
