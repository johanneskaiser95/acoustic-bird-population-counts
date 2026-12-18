#!/usr/bin/env python3
"""Scheduler-Tasks WP-D-08: Flamingo-Zähler der Variante D (data_gen/zaehler_variante_d.py), alles auf dem PC.
Ressourcen nach den gemessenen Läufen von WP-D-07 (compute_tasks/stats.json).
    python data_gen/make_tasks_variante_d.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRAFT, WP, Z = ROOT / "compute_tasks/draft", "WP-D-08", "data_gen/zaehler_variante_d.py"


def task(name, title, deps=(), vram=0, ram=16, threads=4, hours=1.0, args=()):
    t = {"title": title, "work_package": WP, "type": "python_gpu" if vram else "python_cpu", "script": Z,
         "args": [str(a) for a in args], "priority": 5, "depends_on": list(deps),
         "resources": {"ram_gb": ram, "vram_gb": vram, "cpu_threads": threads, "timeout_s": int(hours * 3600)}, "outputs": []}
    (DRAFT / f"{WP}_{name}.json").write_text(json.dumps(t, indent=2, ensure_ascii=False) + "\n")
    return f"{WP}_{name}"


if __name__ == "__main__":
    DRAFT.mkdir(parents=True, exist_ok=True)
    b = task("build", "Variante D: Pool echt + Zwillinge, Clip-Set", ram=24, threads=24, hours=2, args=["build"])
    tr = [task(f"train_s{s}", f"Variante D: Zähler Seed {s}", [b], vram=4, threads=6, args=["train", s]) for s in range(10)]
    i = task("infer", "Variante D: Clip-Zählungen auf 6 Volieren", tr, vram=10, ram=32, threads=14, hours=2, args=["infer"])
    task("score", "Variante D gegen A, B und C", [i], ram=8, threads=2, hours=0.5, args=["score"])
    print(len(list(DRAFT.glob(f"{WP}_*.json"))), "Entwürfe")
