#!/usr/bin/env python3
"""Scheduler-Tasks WP-D-07: Flamingo-Zähler aus TangoFlux-Zwillingen (data_gen/zaehler_tangoflux.py).
Ressourcen wie im Vocoder-Versuch (bird_sound_analysis/results/griffin_vs_vocoder/scripts/make_tasks.py).
    python data_gen/make_tasks_zaehler.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRAFT, WP, Z = ROOT / "compute_tasks/draft", "WP-D-07", "data_gen/zaehler_tangoflux.py"


def task(name, title, deps=(), vram=0, ram=16, threads=4, hours=2.0, args=None, command=None):
    t = {"title": title, "work_package": WP, **({"type": "shell", "command": command} if command else
         {"type": "python_gpu" if vram else "python_cpu", "script": Z, "args": [str(a) for a in args]}),
         "priority": 5, "depends_on": list(deps),
         "resources": {"ram_gb": ram, "vram_gb": vram, "cpu_threads": threads, "timeout_s": int(hours * 3600)}, "outputs": []}
    (DRAFT / f"{WP}_{name}.json").write_text(json.dumps(t, indent=2, ensure_ascii=False) + "\n")
    return f"{WP}_{name}"


if __name__ == "__main__":
    DRAFT.mkdir(parents=True, exist_ok=True)
    infers = []
    for v in ("tangofluxft", "tangoflux"):
        tw = task(f"twins_{v}", f"{v}: 4.346 Flamingo-Zwillinge", vram=12, hours=6, command=f".venv_tflux/bin/python {Z} twins {v}")
        b = task(f"build_{v}", f"{v}: Pools und Clip-Set, Arm C", [tw], ram=24, threads=16, hours=4, args=["build", v])
        tr = [task(f"train_{v}_s{s}", f"{v}: Zähler Seed {s}", [b], vram=4, threads=6, hours=4, args=["train", v, s]) for s in range(10)]
        infers.append(task(f"infer_{v}", f"{v}: Clip-Zählungen auf 6 Volieren", tr, vram=10, ram=32, threads=14, hours=10, args=["infer", v]))
    task("score", "Zählfehler TangoFlux gegen multi_conv und echte Rufe", infers, ram=8, threads=2, hours=1, args=["score"])
    print(len(list(DRAFT.glob(f"{WP}_*.json"))), "Entwürfe")
