# Code zur Masterarbeit „Akustische Analyse von Vogelbestandsschätzungen“

Englischer Titel: *Acoustic analysis of bird population counts*. Grundlage ist Aufgabe 6 der BioDCASE-Challenge 2026,
die Schätzung von Vogelbeständen in Zoo-Volieren aus Audioaufnahmen.

Das Repository enthält den Code, mit dem die Zahlen, Tabellen und Abbildungen der Arbeit entstanden sind. Datensätze,
Modelle und Ergebnisdateien sind nicht enthalten.

## Aufbau

Gerechnet wurde in drei Arbeits-Repositories. Jedes liegt hier als eigener Ordner, und die Pfade darin sind
unverändert. So passen Pfadangaben in Code, READMEs und Ergebnisdateien weiterhin.

| Ordner | Inhalt |
|---|---|
| `bird_population/` | Hauptteil: Baseline, Nachbauten, vorgeschlagenes System, Ablation, Rufgenerator, Zähler |
| `thesis_writeup/` | spätere Versuche zur Rufgenerierung (TangoFlux, Variante D, Vocoder), die Skripte für Tabellen und Abbildungen und der Scheduler |
| `bird_sound_analysis/` | Prüfungen zum Vocoder und zu Erkennungsraten aus der Literatur |

## Abschnitte der Arbeit und ihr Code

| Abschnitt | Code |
|---|---|
| 4.2 Arbeitsweise für rechenintensive Aufgaben | `thesis_writeup/scheduling/` (Scheduler, Dashboard, Worker für den Uni-Cluster, eigene README) |
| 5.3 Offizielle Baseline | `bird_population/approaches/baseline/` (`repo/` ist der offizielle Code unter MIT-Lizenz) |
| 5.4 Submissions, Nachbau von Rang 1 und 2 | `bird_population/approaches/r1_yang_crnn/`, `bird_population/approaches/r2_leon_stochastic_ratio/` |
| 6.1 Vorgeschlagenes System | `bird_population/approaches/new_approach/` (Flamingo), `bird_population/approaches/archived/crnn_r1/` (Zähler für Quelea und Ibis), `bird_population/approaches/scripts_tmp_results/` (Vergleich, Seed-Ziehungen) |
| 6.2 Ablation der Stufen | `bird_population/approaches/ablation/` |
| 6.2 Synthetische Volieren | `bird_population/approaches/ablation/synthetic/`, Szenen in `bird_population/data_gen/archive/scene/` |
| 6.3 Rufgeneratoren | `bird_population/data_gen/` (Flow-Matching-U-Net, Erzeugung, Detektoren, Maße, Vocoder), `thesis_writeup/data_gen/` (TangoFlux, Stable Audio 3, Vocos), `bird_sound_analysis/` |
| 6.4 Erzeugte Rufe im Training des Zählers | `bird_population/approaches/mix/synthaug_new/`, `synthaug_mb/`, `synthaug_gen/` (Varianten A bis C), `thesis_writeup/data_gen/zaehler_*.py` (Variante D, TangoFlux, doppelte Clipzahl) |
| Anhang A, weitere Ansätze | `bird_population/approaches/archived/`: Stereo `custom_5`, Inventar `custom_8`, Kurvenform `custom_7`, hierarchische Kalibrierung `custom_3`, Stimm-Identität `custom_1`, N-Mixture `custom_4` |
| Tabellen und Abbildungen | `thesis_writeup/approaches/tabelle_*.py`, `thesis_writeup/data_gen/tabelle*.py`, `thesis_writeup/drawings/scripts/` |

`archived/custom_2` und `archived/experiments` sind nicht Teil der Arbeit. Sie liegen bei, weil `custom_1` und
`new_approach/synthetic` Module daraus laden.

`*prereg*.json` enthält Regeln und Kriterien, die vor der Auswertung festgelegt wurden.

## Umgebung

- Python 3.12. `requirements.txt` ist der vollständige Paketstand der verwendeten Umgebung.
- Stable Audio 3, TangoFlux und das BirdSet-Modell liefen in eigenen Umgebungen unter `data_gen/work/`. Sie sind nicht
  enthalten und kommen aus ihren eigenen Repositories.
- Die Skripte setzen Pfade relativ zum Repository-Ordner, einige Konfigurationen aber absolut auf
  `/home/johannes/projects/<repo>`. Für einen anderen Rechner sind diese Wurzeln in den `config.py` anzupassen.
- Rechenaufwändige Schritte liefen als Tasks über einen eigenen Scheduler (Abschnitt 4.2, `thesis_writeup/scheduling/`).
  Die `make_tasks_*.py` legen diese Tasks an.

## Nicht enthalten

| Was | Woher |
|---|---|
| BioDCASE-2026-Daten, Aufgabe 6 (Audio, Bestände) | https://biodcase.github.io/challenge2026/task6 |
| Rufe von Xeno-canto und iNaturalist | über deren APIs. Den Xeno-canto-Schlüssel liest der Code aus `bird_population/configs/.env` (`xeno_api_key=…`) |
| Erzeugte Rufe, synthetische Volieren, Embeddings (rund 1,5 TB) | mit dem Code hier neu zu erzeugen |
| Modelle und Checkpoints | durch das Training hier, vortrainierte Detektoren aus ihren Paketen |
| Ergebnisdateien (CSV, JSON) | liegen bei der Arbeit |
