#!/usr/bin/env python3
"""Scheduler-Tasks für data_gen/zaehler_doppelt.py, alles auf dem PC: WP-D-09 (E), WP-D-10 (Kontrolle A2, nur falls E besser ist als A).
    python data_gen/make_tasks_doppelt.py <E|A2>
"""
import sys
import make_tasks_variante_d as M

arm = sys.argv[1]
M.WP, M.Z = {"E": "WP-D-09", "A2": "WP-D-10"}[arm], "data_gen/zaehler_doppelt.py"
M.DRAFT.mkdir(parents=True, exist_ok=True)
b = M.task("build", f"Variante {arm}: 15.300 Trainingsclips", ram=24, threads=24, hours=2, args=["build", arm])
tr = [M.task(f"train_s{s}", f"Variante {arm}: Zähler Seed {s}", [b], vram=4, threads=6, hours=3, args=["train", arm, s]) for s in range(10)]
i = M.task("infer", f"Variante {arm}: Clip-Zählungen auf 6 Volieren", tr, vram=10, ram=32, threads=14, hours=2, args=["infer", arm])
M.task("score", f"Variante {arm} gegen A", [i], ram=8, threads=2, hours=0.5, args=["score"])
