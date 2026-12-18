#!/usr/bin/env python3
"""Legt die Scheduler-Tasks des Diffusion-Nachbaus (WP-D-01) als Entwürfe in compute_tasks/draft/ an.

Warum ein Skript: 10 Tasks mit Abhängigkeiten; Format siehe ~/projects/scheduler/TASKS.md.
Seed 0 trainiert auf dem PC, die Seeds 1 bis 4 auf dem Cluster. Der Cluster-Worker ist fest an bird_population
gebunden (scheduler/source/worker/gate.sh); deshalb liegen diese Trainings als Tasks im alten Repo, und hier wartet je
ein Task gleicher ID auf das Modell. Alles Weitere läuft auf dem PC, wo Detektoren und Bezugsrufe liegen.
    python data_gen/make_tasks_ddpm.py
"""
import json, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "compute_tasks/draft"
OLD = Path.home() / "projects/bird_population"
CLUSTER_SEEDS = (1, 2, 3, 4)
WP, STEPS, SEEDS, GS = "WP-D-01", 143_000, (0, 1, 2, 3, 4), (1, 2)      # Budget von multi_conv, dem besten Flow-Matching-Generator


def task(name, title, args, deps=(), vram=0, ram=16, threads=4, hours=2.0, remote=None, outputs=(), draft=DRAFT, command=None):
    t = {"title": title, "work_package": WP, **({"type": "shell", "command": command} if command else
         {"type": "python_gpu" if vram else "python_cpu", "script": "data_gen/ddpm.py", "args": args}), "priority": 5, "depends_on": [f"{WP}_{d}" for d in deps],
         "resources": {"ram_gb": ram, "vram_gb": vram, "cpu_threads": threads, "timeout_s": int(hours * 3600)}, "outputs": list(outputs)}
    if remote:
        t["remote"] = remote
    (draft / f"{WP}_{name}.json").write_text(json.dumps(t, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    DRAFT.mkdir(parents=True, exist_ok=True)
    for k in SEEDS:
        tag = f"multiddpm_s{k}"
        args = ["train", "--species", "all", "--seed", str(k), "--tag", tag, "--steps", str(STEPS), "--resume"]
        title = f"DDPM-Generator, 8 Arten, Seed {k}, {STEPS} Schritte"
        if k not in CLUSTER_SEEDS:
            task(f"train_s{k}", title, args, vram=14, ram=14, hours=16.5, outputs=[f"data_gen/work/models/{tag}/best.pt"])
            continue
        # Der Cluster-Worker nimmt nur Tasks aus bird_population: dort trainieren (Kopie von ddpm.py), hier warten und übernehmen.
        shutil.copy2(ROOT / "data_gen/ddpm.py", OLD / "data_gen/ddpm.py")
        task(f"train_s{k}", title, args, vram=14, ram=14, hours=16.5, draft=OLD / "compute_tasks/draft",
             remote={"host": "uni", "est_h": 7, "timeout_s": 43200, "marker": "DONE",
                     "push": ["data_gen/*.py", "data_gen/results/conditions.csv", "data/data_gen/snippets.parquet",
                              "data/data_gen/waves.npy", f"data_gen/work/models/{tag}/*"], "pull": [f"data_gen/work/models/{tag}/"]})
        src, dst = OLD / f"data_gen/work/models/{tag}", ROOT / f"data_gen/work/models/{tag}"
        task(f"train_s{k}", f"DDPM Seed {k}: auf das Cluster-Training warten und Modell übernehmen", None, hours=30, ram=1, threads=1,
             command=f"until [ -f {src}/DONE ]; do sleep 60; done; mkdir -p {dst} && cp -a {src}/. {dst}/")
    # Auswertung je Seed, damit fertige Seeds nicht auf langsame warten. score und metrics ohne --versions nehmen alles,
    # was bis dahin Detektorausgaben hat (plus die echten Rufe); der letzte Lauf (alle Seeds) schreibt den Endstand.
    dets = (("aria", 10), ("birdnet", 4), ("perch", 8))
    for k in SEEDS:
        vs = [f"multiddpm_s{k}_g{g}" for g in GS]
        task(f"calls_s{k}", f"DDPM Seed {k}: Testrufe erzeugen (g = 1, 2; Griffin-Lim)", ["generate", "calls", "--versions", *vs], [f"train_s{k}"], vram=10, hours=2)
        task(f"clips_s{k}", f"DDPM Seed {k}: Clips sauber und mit Volierenhintergrund", ["generate", "clips", "--versions", *vs], [f"calls_s{k}"], hours=1)
        for det, vram in dets:
            task(f"detect_{det}_s{k}", f"DDPM Seed {k}: Detektor {det}", ["detect", det, "--versions", *vs], [f"clips_s{k}"], vram=vram, ram=24, threads=8, hours=4)
        task(f"score_s{k}", f"DDPM: Erkennungsraten, Stand nach Seed {k}", ["detect", "score"], [f"detect_{d}_s{k}" for d, _ in dets], hours=0.5)
        task(f"metrics_s{k}", f"DDPM: Fréchet Distance und Vielfalt, Stand nach Seed {k}", ["metrics"], [f"detect_perch_s{k}"], hours=1)
    task("score", "DDPM: Erkennungsraten, alle Seeds", ["detect", "score"], [f"score_s{k}" for k in SEEDS], hours=0.5, outputs=["data_gen/results/detector.csv"])
    task("metrics", "DDPM: Fréchet Distance und Vielfalt, alle Seeds", ["metrics"], [f"metrics_s{k}" for k in SEEDS], hours=1, outputs=["data_gen/results/metrics.csv"])
    print(len(list(DRAFT.glob(f"{WP}_*.json"))), "Entwürfe in", DRAFT)
