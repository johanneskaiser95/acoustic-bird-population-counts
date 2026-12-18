# ablation — welcher Baustein von new_approach trägt wie viel

Baseline und Referenz (`../new_approach/`, 6,33) teilen denselben Schätzer: eine Rate pro Individuum,
gemittelt über die dev-Volieren. Sie unterscheiden sich nur darin, was in diesen Schätzer hineingeht. Diese
Unterschiede sind hier vier Schalter. Gerechnet werden alle 16 Kombinationen, je Art getrennt bewertet.

| Schalter | aus (Baseline) | an |
|---|---|---|
| `crnn` | ARIA-Konfidenzsumme je Segment | CRNN-Rufzahl je Clip, Median über 3 Seeds |
| `tail` | zeitgewichtetes Mittel (= CWR) | oberer Rand: Flamingo/Quelea p99, Ibis obere 1 % |
| `days` | ganze Voliere | je Tag, dann Mittel über die Tage |
| `plain` | Flamingo × (1 + Flock-Index · Belegung²), Ibis zählt Bouts | nacktes Signal (Quelea: ohne Wirkung) |

Referenz = Flamingo `crnn+tail+plain`, Ibis `crnn+tail+days+plain`, Quelea `baseline`.

## Stufen und Ablage

| Stufe | Skript | schreibt nach `runs/<lauf>/` |
|---|---|---|
| 1 Clip-Signal | `s1_clips.py aria\|crnn` | `01_clips` → Verweis auf `runs/_shared/clips_<quelle>/` (nur `crnn` wirkt hier) |
| 2 Volieren-Merkmal | `s2_aviary.py <lauf>` | `02_aviary/<art>.csv` (Statistik, Flock-Faktor, Merkmal, je Seed) |
| 3 Schätzer | `s3_estimate.py <lauf>` | `03_estimate/<art>.csv` (Rate, Kalibriervolieren, Vorhersage) |
| 4 Bewertung | `s4_score.py <lauf>` | `predictions.csv`, `metrics.json` |

`run.py --all` rechnet alles (ca. 10 s, Stufe 1 einmalig ca. 45 s), `run.py crnn+tail` einzelne Läufe;
`effects.py` → `results/effects.csv`, `results/interactions.csv`; `seeds.py` → Flock-Effekt je Flamingo-Seed. Nichts wird trainiert: Die CRNN-Zählungen sind die
von `new_approach/models/`, Flock-Index und Belegung kommen aus `baseline/features/` (der Index braucht scikit-maad).

`tests/` belegt die Exaktheit: Stufe 1 = `feature_builder` (CWR, Bouts, Belegung), `baseline` = Baseline-Merkmale
und -Vorhersagen, Referenzläufe = `new_approach`, alle CRNN-Läufe mit `plain` = die Kandidaten aus `select.py`.

## Ergebnis (MAE dev-LOO / eval)

| Lauf | Flamingo | Quelea | Ibis | eval gesamt |
|---|---:|---:|---:|---:|
| `baseline` | 27,00 / 73,00 | 0,50 / 0,50 | 0,00 / 2,00 | 25,17 |
| `plain` | 41,25 / 80,50 | 0,50 / 0,50 | 1,00 / 2,50 | 27,83 |
| `days` | 27,25 / 73,00 | 1,50 / 5,50 | 0,50 / 3,00 | 27,17 |
| `days+plain` | 41,25 / 80,50 | 1,50 / 5,50 | 1,50 / 2,50 | 29,50 |
| `tail` | 38,75 / 79,00 | 92,00 / 46,00 | 0,00 / 2,00 | 42,33 |
| `tail+plain` | 51,50 / 92,00 | 92,00 / 46,00 | 0,00 / 2,00 | 46,67 |
| `tail+days` | 38,75 / 79,00 | 92,00 / 46,00 | 1,00 / 2,50 | 42,50 |
| `tail+days+plain` | 51,50 / 92,00 | 92,00 / 46,00 | 1,00 / 2,50 | 46,83 |
| `crnn` | 47,75 / 17,00 | 155,50 / 45,50 | 0,00 / 1,50 | 21,33 |
| `crnn+plain` | 40,00 / 37,00 | 155,50 / 45,50 | 0,50 / 1,50 | 28,00 |
| `crnn+days` | 45,50 / 18,00 | 158,50 / 29,50 | 0,00 / 1,50 | 16,33 |
| `crnn+days+plain` | 38,25 / 38,00 | 158,50 / 29,50 | 1,00 / 1,50 | 23,00 |
| `crnn+tail` | 13,75 / 11,50 | 93,00 / 39,00 | 2,00 / 1,00 | 17,17 |
| `crnn+tail+plain` | 18,25 / 18,00 | 93,00 / 39,00 | 0,00 / 0,50 | 19,17 |
| `crnn+tail+days` | 13,00 / 13,00 | 78,50 / 31,50 | 2,00 / 0,50 | 15,00 |
| `crnn+tail+days+plain` | 18,50 / 17,00 | 78,50 / 31,50 | 0,00 / 0,50 | 16,33 |

- **Flamingo: CRNN und Tail wirken nur zusammen.** CRNN allein verschlechtert dev (27 → 47,75), Tail allein auch
  (→ 38,75); beide zusammen 13,75 (Wechselwirkung −38 auf dev). Auf eval trägt das CRNN fast alles (73 → 17).
- **Flamingo: `plain` ist die falsche Wahl der Referenz.** Die Flock-Korrektur zurück auf die CRNN-Tail-Werte senkt
  dev 18,25 → 13,75 *und* eval 18,0 → 11,5; über die einzelnen Zähler-Seeds 0–9 (`seeds.py`) auf jedem Seed, dev
  20,90 → 15,90, eval 21,65 → 10,50. Der Gewinn sitzt in `eval_aviary_4` (11 Tiere): geringe Belegung, Faktor 1,51
  statt 2,2–3,2, Vorhersage ~40 → ~22. `select.py` hatte die Kombination nie als Kandidaten. Vorbehalt: gefunden
  mit bekanntem eval; Index und Belegung kommen aus ARIA und scikit-maad.
- **`days` ist beim Flamingo und in der Ibis-Referenz wirkungslos** (Ibis-Referenz mit/ohne: 0,00 / 0,50 beide).
- **Quelea: jeder Schalter schadet**, CRNN und Tail um 45 auf eval. Die Baseline bleibt richtig.
- **Ibis: alle Effekte ≤ 2 Tiere**, das ist eine Voliere um ein Tier; der Gewinn 2,0 → 0,5 ist kein Bausteinbeleg.

Folgeanalysen zur Tageszeit und zum Tail (WP-R-03, R-04) liegen in `hours/` (`run.py`, `tail.py`, Ergebnisse in `hours/results/`).

Vorregistrierte Prüfungen: `synthetic/` (WP-A-01 bis A-04: `prereg.json` samt `prereg.sha256`, `occupancy.py`, `v5.py`, `counters_v5.py`) und `confirm/` (WP-P-01 bis P-05 aus `PAPER_ASSESSMENT.md`, Schalter `synth`). Die Szenen liegen in `data/data_gen/challenge_v5*`, erzeugt von `data_gen/archive/scene/challenge.py` (`CHALLENGE_TAG=v5|v5mix`).
