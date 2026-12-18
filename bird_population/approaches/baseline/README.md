# Baseline — BioDCASE 2026 Task 6

Reproduktion der offiziellen ARIA-Baseline auf den sechs dev-Volieren, von den
Rohaufnahmen an. Referenz: `repo/README.md` (Upstream, unverändert) und
[github.com/ml4biodiversity/biodcase-population-estimation](https://github.com/ml4biodiversity/biodcase-population-estimation).

## Lauf

```bash
./run_baseline.py                  # alle Stufen, überspringt vorhandene Ergebnisse
./run_baseline.py --steps 34       # nur Features + Schätzer
./run_baseline.py --jobs 3         # Volieren parallel (Default 3)
```

Ergebnis: `results/estimates_aria.txt` — je Zielart die fünf Baseline-Modelle
mit LOO-Kreuzvalidierung über die dev-Volieren.

## Warum es so aussieht

**Die venv liegt außerhalb.** `aria-inference` braucht einen CUDA-Stack, der für
sm_120 (RTX 5090) geflickt ist: ohne die beiden Patches in
`scripts/apply_gpu_patches.py` lädt birdnetlib tflite-runtime vor der
TF-GPU-Initialisierung, `list_physical_devices("GPU")` bleibt leer, und PERCH v2
rechnet still auf der CPU-Variante — rund 25× langsamer. Diese Umgebung existiert
im Nachbarprojekt bereits; `BASELINE_VENV` zeigt darauf und kann umgebogen werden.
`scripts/setup_cuda_env.sh` hält zusätzlich torchs cu13-cuDNN von
`LD_LIBRARY_PATH` fern, weil es sonst TFs cu12-Kopie verdeckt.

**Parallel über Volieren, nicht über Dateien.** `aria-inference` bietet kein
Batching und keinen Worker-Pool — es verarbeitet eine Datei nach der anderen,
BirdNET als tflite auf der CPU, PERCH v2 und die Fusion auf der GPU. Die GPU
liegt dabei bei ~15 % Auslastung. Statt den Baseline-Code anzufassen, laufen
mehrere Volieren als eigene Prozesse; `TF_FORCE_GPU_ALLOW_GROWTH` verhindert,
dass der erste Prozess die Karte komplett belegt (7,7 GB statt 29 GB). Drei
Spuren schaffen ~68 Dateien/s, die 140.899 dev-Dateien also in gut einer halben
Stunde. Vier Spuren passen nicht mehr in die 32 GB.

**Stufe 2 ist Pflicht, keine Kosmetik.** `aria-inference` schreibt
`File name,Start (s),…`, der Feature-Builder erwartet `File,Segment,Start,…,Status`.
Ohne die Normalisierung liefert Stufe 3 null Zeilen statt eines Fehlers.

**Kein Wiederaufsetzen mitten in einer Voliere.** Die Detektions-CSV wird erst
nach der letzten Datei geschrieben. Ein abgebrochener Lauf verliert die
angefangene Voliere komplett; fertige CSVs werden beim nächsten Lauf übersprungen.

## Wo was liegt

| Pfad | Inhalt |
|---|---|
| `repo/` | Upstream-Baseline: `feature_builder.py`, `estimator.py`, `ground_truth.csv`, `aviary_config.json` |
| `models/` | ARIA-Gewichte: ZooCustom-tflite, PERCH-v2-Fusionsmodell, Species-Mapping |
| `scripts/` | GPU-Patches, CUDA-Umgebung, Detektions-Normalisierung |
| `detections/` | Stufe 1: eine CSV je Voliere |
| `features/` | Stufe 2/3: `stage2_features_aria.csv` |
| `results/` | Logs je Stufe und der Schätzer-Report |

Audio kommt aus `data/biodcase2026/` im Projekt-Root (`BIODCASE_DATA` überschreibt).
