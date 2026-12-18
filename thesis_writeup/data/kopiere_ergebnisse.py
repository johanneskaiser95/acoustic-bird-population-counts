"""Kopiert die kleinen Ergebnisdateien (CSV/JSON) aus den alten Repos nach data/ergebnisse/<repo>/<originalpfad>.

Warum: Tabellen und Abbildungen dieser Arbeit sollen ohne die 1,5 TB Rohdaten nachvollziehbar sein.
Rohdaten, Modelle und Audio bleiben im alten Repo; MANIFEST.csv nennt Herkunft und sha256.
Aufruf: python3 data/kopiere_ergebnisse.py
"""
import csv, hashlib, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "ergebnisse"
PROJECTS = Path("/home/johannes/projects")
MAX_BYTES = 6_000_000
SOURCES = {  # repo -> Globs relativ zum Repo
    "bird_population": [
        "approaches/ablation/results/*.csv", "approaches/ablation/affine/results/*.csv", "approaches/ablation/results/*.json",
        "approaches/ablation/synthetic/prereg.json", "approaches/ablation/synthetic/results/*.csv",
        "approaches/ablation/synthetic/results/*.json", "approaches/new_approach/*.json",
        "approaches/new_approach/predictions.csv", "approaches/scripts_tmp_results/seed_spread.csv",
        "approaches/scripts_tmp_results/compare_all.csv", "approaches/scripts_tmp_results/value_check.csv",
        "data_gen/results/*.csv", "data_gen/results/wp_f/*/*.csv", "data_gen/results/wp_f/*/*.json",
        "data_gen/results/sota.md", "data_gen/results/sota_vocoder.md",
        "compute_tasks/stats.json",
    ],
    "bird_sound_analysis": [
        "results/griffin_vs_vocoder/results/*.csv", "results/griffin_vs_vocoder/prereg_vocoder.json",
        "experiments_2/check1_vocoder_fd/results/*.csv", "experiments_2/check2_detection_literature/results/*.csv",
    ],
}

rows = []
for repo, globs in SOURCES.items():
    for g in globs:
        for src in sorted((PROJECTS / repo).glob(g)):
            if not src.is_file() or src.stat().st_size > MAX_BYTES:
                continue
            rel = src.relative_to(PROJECTS / repo)
            dst = OUT / repo / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            rows.append([repo, str(rel), src.stat().st_size, hashlib.sha256(src.read_bytes()).hexdigest()])
with open(OUT / "MANIFEST.csv", "w", newline="") as f:
    csv.writer(f).writerows([["repo", "originalpfad", "bytes", "sha256"], *rows])
print(len(rows), "Dateien,", round(sum(r[2] for r in rows) / 1e6, 1), "MB")
