#!/usr/bin/env python3
"""Scheduler-Tasks WP-D-02: vortrainierte Text-zu-Audio-Modelle erzeugen Rufe, danach dieselbe Auswertung wie beim DDPM.

Warum über ddpm.py: Der Wrapper lenkt die alten Auswerteskripte auf work/ und results/ dieses Repos; score und metrics
ohne --versions nehmen alle Versionen, die bis dahin Detektorausgaben haben.
    python data_gen/make_tasks_fremd.py audioldm [audioldm2 ...]
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRAFT, WP = ROOT / "compute_tasks/draft", "WP-D-02"
VENV = {"audioldm": ".venv_t2a", "audioldm2": ".venv_t2a2", "tangoflux": ".venv_tflux"}      # AudioLDM 2 braucht transformers 4.x


def task(name, title, deps=(), vram=0, ram=16, threads=4, hours=2.0, args=None, command=None):
    t = {"title": title, "work_package": WP, **({"type": "shell", "command": command} if command else
         {"type": "python_gpu" if vram else "python_cpu", "script": "data_gen/ddpm.py", "args": args}),
         "priority": 5, "depends_on": [f"{WP}_{d}" for d in deps],
         "resources": {"ram_gb": ram, "vram_gb": vram, "cpu_threads": threads, "timeout_s": int(hours * 3600)}, "outputs": []}
    (DRAFT / f"{WP}_{name}.json").write_text(json.dumps(t, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    DRAFT.mkdir(parents=True, exist_ok=True)
    for m in sys.argv[1:]:
        vs = [f"{m}_a", f"{m}_b"]
        task(f"gen_{m}", f"{m}: Rufe aus Text erzeugen", vram=12, hours=8, command=f"{VENV[m]}/bin/python data_gen/fremdmodelle.py {m}")
        task(f"clips_{m}", f"{m}: Clips sauber und mit Volierenhintergrund", [f"gen_{m}"], hours=1, args=["generate", "clips", "--versions", *vs])
        dets = (("aria", 10), ("birdnet", 4), ("perch", 8))
        for det, vram in dets:
            task(f"detect_{det}_{m}", f"{m}: Detektor {det}", [f"clips_{m}"], vram=vram, ram=24, threads=8, hours=4, args=["detect", det, "--versions", *vs])
        task(f"score_{m}", f"Erkennungsraten, Stand nach {m}", [f"detect_{d}_{m}" for d, _ in dets], hours=0.5, args=["detect", "score"])
        task(f"metrics_{m}", f"Fréchet Distance und Vielfalt, Stand nach {m}", [f"detect_perch_{m}"], hours=1, args=["metrics"])
