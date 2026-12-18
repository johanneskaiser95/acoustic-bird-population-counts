#!/usr/bin/env python3
"""Scheduler-Tasks für drei Nachträge zum Generatorvergleich; Auswertung wie beim DDPM (data_gen/ddpm.py).

WP-D-04  Vocos für one_each (match) und multi_conv (multibudget) bei g = 2: fehlende Zeilen der Vocos-Tabelle.
WP-D-05  TangoFlux mit Fine-Tuning auf den Trainingsrufen (tangoflux_ft.py), Versionen tangofluxft_a / _b.
WP-D-06  BirdSet als vierter Detektor für alles, was hier noch keine BirdSet-Ausgabe hat; zum Schluss einmal
         Erkennungsraten und Maße über alle Versionen (ein gemeinsamer Abschluss, damit nie zwei Tasks dieselbe CSV schreiben).
    python data_gen/make_tasks_nachtrag.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "compute_tasks/draft"
SA_PY = Path.home() / "projects/bird_population/data_gen/work/t2a/stable-audio-3/.venv/bin/python"   # vocos, BigVGAN, BirdSet
DETS = (("aria", 10), ("birdnet", 4), ("perch", 8))
VOC = [f"{arm}_s{k}_g2" for arm in ("match", "multibudget") for k in (0, 1, 2)]


def task(wp, name, title, deps=(), vram=0, ram=16, threads=4, hours=2.0, script="data_gen/ddpm.py", args=None, command=None):
    t = {"title": title, "work_package": wp, **({"type": "shell", "command": command} if command else
         {"type": "python_gpu" if vram else "python_cpu", "script": script, "args": args}),
         "priority": 5, "depends_on": list(deps),
         "resources": {"ram_gb": ram, "vram_gb": vram, "cpu_threads": threads, "timeout_s": int(hours * 3600)}, "outputs": []}
    (DRAFT / f"{wp}_{name}.json").write_text(json.dumps(t, indent=2, ensure_ascii=False) + "\n")
    return f"{wp}_{name}"


def auswertung(wp, label, versions, dep):
    clips = task(wp, "clips", f"{label}: Clips sauber und mit Volierenhintergrund", [dep], hours=1, args=["generate", "clips", "--versions", *versions])
    # aria mit --jobs 1 (Tasks *_aria2): detect.py benennt die Zwischendatei nur nach der PID, zwei Threads überschreiben sie sich
    return clips, [task(wp, f"detect_{d}{'2' * (d == 'aria')}", f"{label}: Detektor {d}", [clips], vram=v, ram=24, threads=8, hours=4,
                        args=["detect", d, "--versions", *versions, *(["--jobs", "1"] if d == "aria" else [])]) for d, v in DETS]


if __name__ == "__main__":
    DRAFT.mkdir(parents=True, exist_ok=True)
    specs = task("WP-D-04", "specs", "Vocos-Nachtrag: Spektrogramme der Testrufe speichern", vram=10, script="data_gen/vocoder_fm.py", args=["specs", "--versions", *VOC])
    voc = task("WP-D-04", "vocode_vocos", "Vocos-Nachtrag: Spektrogramme mit Vocos in Audio wandeln", [specs], vram=8,
               command=f"{SA_PY} data_gen/vocoder_fm.py vocode --vocoder vocos --versions {' '.join(VOC)}")
    c4, d4 = auswertung("WP-D-04", "Vocos-Nachtrag", [f"{v}+vocos" for v in VOC], voc)

    train = task("WP-D-05", "train", "TangoFlux: Fine-Tuning auf den Trainingsrufen, 20.000 Schritte", vram=26, ram=32, threads=8, hours=10,
                 command=".venv_tflux/bin/python data_gen/tangoflux_ft.py --steps 20000")
    gen = task("WP-D-05", "gen", "TangoFlux mit Fine-Tuning: Rufe aus Text erzeugen", [train], vram=12, hours=6,
               command=".venv_tflux/bin/python data_gen/fremdmodelle.py tangofluxft")
    c5, d5 = auswertung("WP-D-05", "TangoFlux mit Fine-Tuning", ["tangofluxft_a", "tangofluxft_b"], gen)

    bs = task("WP-D-06", "detect_birdset", "BirdSet für alle Versionen ohne BirdSet-Ausgabe", [c4, c5], vram=8, ram=24, threads=8, hours=4,
              command=f"{SA_PY} data_gen/ddpm.py detect_birdset")
    task("WP-D-06", "score2", "Erkennungsraten über alle Versionen", [bs, *d4, *d5], hours=0.5, args=["detect", "score"])
    task("WP-D-06", "metrics2", "Fréchet Distance und Vielfalt über alle Versionen", [*d4, *d5], hours=1, args=["metrics"])
    print(sorted(p.name for p in DRAFT.glob("WP-D-0[456]_*.json")))
