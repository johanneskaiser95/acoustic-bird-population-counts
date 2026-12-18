#!/usr/bin/env python3
"""Scheduler-Tasks WP-D-03: Flow-Matching-Rufe (multi_conv, g = 1) mit Vocos und BigVGAN-v2 statt Griffin-Lim,
danach dieselbe Auswertung wie beim DDPM (Zeilen in Tabelle diff-mit).

Warum g = 1 und alle 3 Seeds: Das ist die Zeile, gegen die DDPM verglichen wird.
    python data_gen/make_tasks_vocoder.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRAFT, WP = ROOT / "compute_tasks/draft", "WP-D-03"
VOC_PY = Path.home() / "projects/bird_population/data_gen/work/t2a/stable-audio-3/.venv/bin/python"   # hat vocos und BigVGAN
BASE = [f"multibudget_s{k}_g1" for k in (0, 1, 2)]
VOCODERS = ("vocos", "vocos2", "bigvganft")


def task(name, title, deps=(), vram=0, ram=16, threads=4, hours=2.0, script="data_gen/ddpm.py", args=None, command=None):
    t = {"title": title, "work_package": WP, **({"type": "shell", "command": command} if command else
         {"type": "python_gpu" if vram else "python_cpu", "script": script, "args": args}),
         "priority": 5, "depends_on": [f"{WP}_{d}" for d in deps],
         "resources": {"ram_gb": ram, "vram_gb": vram, "cpu_threads": threads, "timeout_s": int(hours * 3600)}, "outputs": []}
    (DRAFT / f"{WP}_{name}.json").write_text(json.dumps(t, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    DRAFT.mkdir(parents=True, exist_ok=True)
    task("specs", "Flow Matching: Spektrogramme der Testrufe speichern", vram=10, script="data_gen/vocoder_fm.py", args=["specs", "--versions", *BASE])
    for v in VOCODERS:
        task(f"vocode_{v}", f"Flow Matching: Spektrogramme mit {v} in Audio wandeln", ["specs"], vram=8, hours=2,
             command=f"{VOC_PY} data_gen/vocoder_fm.py vocode --vocoder {v} --versions {' '.join(BASE)}")
    vs = [f"{b}+{v}" for v in VOCODERS for b in BASE]
    task("clips", "Vocoder: Clips sauber und mit Volierenhintergrund", [f"vocode_{v}" for v in VOCODERS], hours=1, args=["generate", "clips", "--versions", *vs])
    dets = (("aria", 10), ("birdnet", 4), ("perch", 8))
    for det, vram in dets:
        task(f"detect_{det}", f"Vocoder: Detektor {det}", ["clips"], vram=vram, ram=24, threads=8, hours=4, args=["detect", det, "--versions", *vs])
    task("score", "Vocoder: Erkennungsraten", [f"detect_{d}" for d, _ in dets], hours=0.5, args=["detect", "score"])
    task("metrics", "Vocoder: Fréchet Distance und Vielfalt", ["detect_perch"], hours=1, args=["metrics"])
    print(len(list(DRAFT.glob(f"{WP}_*.json"))), "Entwürfe in", DRAFT)
