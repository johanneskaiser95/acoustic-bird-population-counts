# synthaug_new · Referenz-Zähler mit generierten Rufen (WP-G-10)

G-02 hat gezeigt, wie sich generierte Rufe auf selbst gebauten Testclips auswirken. Hier geht es um die eigentliche
Zielgröße, den Volieren-MAE. Die CRNN-Zähler der Referenz werden neu trainiert, und alles andere bleibt die Referenz:
Clip-Rezept, Training, Inferenz und Pipeline (`../../ablation`, Stufen 1–4). Ein Unterschied ist damit dem Rufmaterial
zuzuordnen.

## Arme

| Arm | Rufpool im Training | Zweck |
|---|---|---|
| A | Original (Rezept neu trainiert) | misst das Rauschen des Neutrainings |
| B | jede Rufposition echt oder ihr generierter Zwilling, 1:1 | WING Exp. 2 |
| C | jede Rufposition ihr Zwilling | rein synthetisch |

**Zwilling:** ein Ruf aus `data_gen` (`cfm_g2`), erzeugt mit Ruftyp, Dauer und Stimme des echten Trainingsrufs, den er ersetzt.
- Der Pool behält Größe, Reihenfolge und Aufnahme-IDs. Deshalb ziehen die importierten Original-Builder in jedem Arm dieselben
  Hintergründe, Störrufe, Pegel und Positionen. Nur die Rufe unterscheiden sich.
- Ein so gebautes A ist Byte für Byte der Original-Clipsatz (`tests/test_build.py`).
- Der val-Teil bleibt in allen Armen echt und identisch. So stoppt jedes Training auf denselben echten Clips.
- Bedingungen stammen nur aus Trainingsaufnahmen des Clipsatzes. Aufnahmen aus dem data_gen-Testsplit geben keine ab
  (Flamingo 438, Quelea 112, Ibis 100 Rufe). Ihr Zwilling übernimmt die Bedingungen eines zufälligen erlaubten Rufs.

## Warum so und nicht anders

- **Builder und Training werden importiert, nicht kopiert.** Ihr Datenordner wird umgebogen (`SYN` bzw. `SPECIES[sp]['data']`).
  `crnn_r1/train.py` hat kein Ausgabe-Argument und schreibt neben sein `__file__`. Deshalb wird `__file__` in einen
  Staging-Ordner gelegt, dessen `results/<sp>_seed<s>` ein Symlink auf den Modellordner ist. So bleiben die
  Referenz-Checkpoints unangetastet.
- **Quelea ohne Ibis-Störrufe:** Der Quelea-Satz auf der Platte wurde gemischt, bevor es Ibis-Schnipsel gab. `build.py` stellt
  diese Lücke nach, sonst wäre A nicht das Original.
- **Bewertung** (`evaluate.py`): `ablation/run.run()` unverändert. Dessen `config` zeigt auf die Zähler eines Arms
  (Symlink-Ordner `data/mix/synthaug/views/<arm>/`).
  - Einzelseed: S1 mit `SEEDS=(s,)`. System: Median über die Seeds 0–2, wie in der Referenz.
  - Mit den Original-Checkpoints kommt die Referenz exakt heraus: Flamingo 18,25 / 18,0, Ibis 0,00 / 0,50, Quelea-CRNN 93 / 39
    (`tests/test_reference.py`).
- **Reihenfolge:** `prereg.json` friert Arme, Seeds, Regel und die Hashes aller Skripte vor dem ersten Training ein.
  - `evaluate.py dev` entscheidet nur auf dev und friert die Entscheidung ein (`results/decision.json`).
  - Erst danach schreibt `evaluate.py eval` die eval-Zahlen.

## Ablage

- Code und kleine Ergebnisse hier (`results/`, `predictions.csv`, `prereg.json`).
- Alles Große unter `data/mix/synthaug/`:
  - `pools/<art>/{conditions.csv, gen/, A|B|C/calls.csv}`
  - `clips/<art>/<arm>/`
  - `models/<art>_<arm>_seed<s>/{best.pt, log.csv, time.json, clips_<voliere>.csv}`
  - `eval/`, `logs/`

## Volllauf

`PY=/home/johannes/projects/birds_counting/.venv/bin/python`, im Ordner `approaches/mix/synthaug_new/`. Jeder Schritt
überspringt Fertiges. `./run_all.sh` fährt alles. Einzeln:

```bash
$PY prereg.py                                            # 1. einfrieren, vor jedem Training
CUDA_VISIBLE_DEVICES=0 $PY pools.py                      # 2. Zwillinge (Ibis, Quelea fertig; Flamingo 4 346 Rufe)
for sp in flamingo quelea ibis; do for arm in A B C; do $PY build.py $sp $arm; done; done   # 3. CPU, je < 1 min
./run_all.sh train                                       # 4. 41 Läufe, 3 parallel
./run_all.sh infer                                       # 5. Clip-Zählungen, jede Voliere einmal gelesen je Arm
$PY evaluate.py dev                                      # 6. Entscheidung auf dev
$PY evaluate.py eval --factorial                         # 7. eval einmal + Tabellen
CUDA_VISIBLE_DEVICES=0 $PY -m pytest -q tests            # Tests (test_infer braucht die GPU)
```

Seeds: 0–2 je Art und Arm, Flamingo in A und B zusätzlich 3–9 (41 Läufe). Dauer: siehe WP-G-10, Abschnitt Zwischenstand.

## Ergebnis (2026-10-09)

Vollauf: 41 Trainings (Flamingo A/B je 10 Seeds, sonst 3), Inferenz auf allen Clips der gewerteten Volieren, Entscheidung auf dev
(`results/decision.json`), danach eval einmal (`results/runs.csv`, `seeds.csv`, `factorial.csv`).

| Art | A: Original neu trainiert (dev / eval) | B: ½ generiert | C: nur generiert | Entscheidung |
|---|---|---|---|---|
| Flamingo, 10 Seeds | 23,0 ± 4,6 / 27,2 ± 12,4 | 21,5 ± 7,0 / 21,3 ± 4,0 (6/10 besser) | 45,1 / 51,2 (3 Seeds) | B ersetzt |
| Ibis, 3 Seeds | 0,67 / 0,83 | 0,33 / 0,83 (2/3) | 0,67 / 1,50 | B ersetzt |
| Quelea, 3 Seeds (CRNN-Tail) | 47,5 / 26,2 | 32,2 / 17,0 (2/3) | 61,7 / 27,7 | nein, Baseline-CWR 0,5 bleibt |

- System nach der Regel (3-Seed-Median): Flamingo 20,0, Quelea 0,5, Ibis 0,5 → eval **7,00**. Zum Vergleich: Arm A als System 7,33,
  Original-Referenz 6,33. Die generierten Rufe helfen gegenüber dem neu trainierten Original. Die Original-Checkpoints liegen am guten
  Rand der Seed-Streuung (A über 10 Seeds: eval 27,2 ± 12,4 beim Flamingo).
- Halb generiert senkt beim Flamingo vor allem die Streuung (eval-SD 4,0 statt 12,4). Nur generiert ist beim Flamingo klar schlechter,
  passend zu G-02 (Clip-MAE 4,6 gegen 3,5).
- `predictions.csv` ist das einheitliche Format (`../compare.py`, Varianten `arm_A/B/C`, `synthaug_system`). Die Detailausgabe des einen
  eval-Laufs liegt unter `results/predictions_arms.csv`; `evaluate.py` würde sie bei einem erneuten Lauf wieder als `predictions.csv` schreiben.

## Seed-Ensemble und Bootstrap (WP-R-02, nachträglich)

`ensemble.py` → `results/ensemble.csv`, `results/ensemble_bootstrap.csv`. Referenzrezept je Art, Clip-Statistik als Median über eine Seed-Menge;
Quelea immer Baseline-CWR (0,5). Nachträglich, weil die eval-Werte der Einzel-Seeds seit G-10 bekannt sind: Berichtet wird Streuung, keine neue Referenz.

| Flamingo | dev | eval |
|---|---:|---:|
| Original-Checkpoints 0–2 (= Referenz) | 18,25 | 18,0 |
| Original, alle 10 Seeds | 20,00 | 23,5 |
| A (Original neu trainiert), 10 Seeds | 23,75 | 27,5 |
| B (½ generiert), 10 Seeds | 20,75 | 18,5 |

3-Seed-Systeme (1000 Ziehungen ohne Zurücklegen), eval gesamt über die 6 Zeilen, 5. / 50. / 95. Perzentil:
Original 5,83 / **7,50** / 10,00 · A 5,33 / 8,33 / 15,50 · B 5,50 / **6,83** / 9,17.
Nur 9,7 % der Original-Ziehungen erreichen 6,33 oder besser (B: 32,5 %). Die 6,33 der Referenz ist ein günstiges Los. Typisch sind 7,5.
Mit halb generierten Rufen ist der Zähler besser und stabiler.
