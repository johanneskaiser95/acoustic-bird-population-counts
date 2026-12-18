#!/usr/bin/env python3
"""WP-F-10: task graph of review_analysis.py -> ../compute_tasks/draft/ (released by the orchestrator, see ~/projects/scheduler/TASKS.md).
Resources from the one-species slice (11 s, 0.46 GB for all steps), timeouts generous. multiplicity and clean read hier.csv."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WP = "WP-F-10"
OUT = "data_gen/results/wp_f/WP-F-10"
# step: title, depends_on, ram_gb, cpu_threads, timeout_s, outputs
STEPS = {
    "hier": ("Bootstrap über Seeds und Rufe", [], 3, 2, 3600, ["hier.csv"]),
    "multiplicity": ("Holm und BH je Vergleichsfamilie", ["hier"], 2, 1, 900, ["multiplicity.csv", "multiplicity_counts.csv", "rule_hier.csv"]),
    "seeds": ("Tabelle je Seed", [], 2, 1, 900, ["seed_table.csv"]),
    "clean": ("Spalte clean neben aviary", ["hier"], 2, 1, 900, ["clean_column.csv"]),
    "steps": ("Schritte bis zum Val-Verlust von multi, Budget je Arm", [], 2, 1, 900, ["steps.csv", "steps_summary.csv", "budget.csv"]),
    "kad": ("KAD neben FD", [], 4, 2, 3600, ["kad.csv", "kad_compare.csv", "kad_missing.csv"]),
    "recall_type": ("Recall und Coverage je Ruftyp", [], 4, 2, 3600, ["recall_type.csv", "recall_type_summary.csv", "recall_type_calls.csv.gz"]),
    "top1": ("Top-1-Verteilung von Stable Audio 3", [], 2, 1, 900, ["top1_sa3.csv", "top1_sa3_summary.csv", "top1_sa3_overall.csv"]),
}
SMOKE_OUT = "data_gen/work/wp_f10_smoke"


def task(title: str, args: list[str], depends: list[str], ram: int, threads: int, timeout: int, outputs: list[str]) -> dict:
    return dict(title=title, work_package=WP, type="python_cpu", script="data_gen/review_analysis.py", args=args, priority=60,
                depends_on=depends, resources=dict(ram_gb=ram, vram_gb=0, cpu_threads=threads, timeout_s=timeout), outputs=outputs)


def main() -> None:
    draft = ROOT / "compute_tasks/draft"
    tasks = {f"{WP}_{s}": task(f"{WP} {t}", [s], [f"{WP}_{d}" for d in deps], ram, thr, to, [f"{OUT}/{o}" for o in out])
             for s, (t, deps, ram, thr, to, out) in STEPS.items()}
    tasks[f"{WP}_smoke_slice"] = task(f"{WP} Rauchtest: alle Analysen, nur Hadada", ["all", "--species", "hadada", "--B", "200", "--out", SMOKE_OUT],
                                      [], 3, 2, 900, [SMOKE_OUT])
    for name, t in tasks.items():
        (draft / f"{name}.json").write_text(json.dumps(t, indent=2, ensure_ascii=False) + "\n")
    print(f"{len(tasks)} tasks in {draft}")


if __name__ == "__main__":
    main()
