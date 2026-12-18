# approaches/ — Reproduktion der Task-6-Einreichungen

Ein Ordner je Einreichung, benannt nach Leaderboard-Rang. Jeder Ordner hat
ein eigenes README mit den Entscheidungen, die das jeweilige Paper offen ließ.

| Ordner | Einreichung | Leaderboard | hier reproduziert (Eval-MAE) |
|---|---|---:|---|
| [baseline/](baseline/) | `official_aria_baseline` — flock_corrected_cwr / bout_rate / cwr | 24,50 | **25,17** von Rohaudio (Flamingo 73 / Quelea 0,5 / Ibis 2) |
| [r1_yang_crnn/](r1_yang_crnn/) | `Yang_WHU_task6_1` — Two-Stage CRNN auf synthetischen Daten | 9,17 | **9,7 / 10,8 / 15,0** (3 Seeds, v2) — aber dev-LOO 52–116 statt 1,50 |
| [r2_leon_stochastic_ratio/](r2_leon_stochastic_ratio/) | `Leon_UFAM_task6_3` — fCWR × estoc_banda, linear | 13,33 | **9,00** mit Leons Koeffizienten + Leons Detektor-Settings; konsistent kalibriert 15,17 |
| [r3_you_detector_ensemble/](r3_you_detector_ensemble/) | `You_PKU_task6_2` — Detektor-Ensemble, gestackt | 22,67 | nicht spezifiziert; Quelea/Ibis = Baseline |

## Eigene Systeme

| Ordner | Ansatz | Eval-MAE (6 Zeilen) |
|---|---|---:|
| [new_approach/](new_approach/) | **aktuelle Referenz** — je Art der auf dev beste Kandidat: CRNN + Tail-Statistik für Flamingo und Ibis, CWR für Quelea | **6,33** |
| [ablation/](ablation/) | new_approach in vier Schaltern ab Baseline, alle 16 Kombinationen je Art (CRNN, Tail, Tage, Baseline-Extras) | Analyse, keine eigene Zeile |
| [archived/experiments/](archived/experiments/) | Ibis allein, acht Rezepte und die Tail-Aggregation | Ibis 0,50–2,00 |
| [archived/custom_1/](archived/custom_1/) | Zählen über Stimm-Identität: Ruf-Encoder je Art + Set-Zähler / Clustering, ohne dev-Kalibrierung | explorativ, Ibis 0,75 ± 0,27 |
| [archived/custom_2/](archived/custom_2/) | Schwarm- und Einzel-Clips getrennt schätzen (Identität bzw. Tail/fCWR), vorab festgelegte Kombination | 32,50 |
| [archived/custom_3/](archived/custom_3/) | Artübergreifende hierarchische Kalibrierung über alle 95 gezählten Art-Voliere-Paare | 26,83 |
| [archived/custom_4/](archived/custom_4/) | N-Mixture-Modell auf Wiederholungszählungen, ohne dev-Kalibrierung | 388,83 |
| [archived/custom_5/](archived/custom_5/) | Räumliche Quellenzählung und Diffusität aus Stereo (13 von 16 Volieren zweikanalig) | 12,67 |
| [archived/custom_6/](archived/custom_6/) | In-Domain-Synthese aus Volieren-Rufen, Zähler bis 200 Rufe/Clip | 63,67 |
| [archived/custom_7/](archived/custom_7/) | Kurvenform aus Simulation, Skala aus dev, Vorhersageintervalle | 23,17 |
| [archived/custom_8/](archived/custom_8/) | Inventar als Negativ-Information: Detektionen fehlender Arten filtern bzw. der verwechselten Art zuschlagen | 22,67 |
| [archived/custom_9/](archived/custom_9/) | Zielaktivität durch die Aktivität der Mitbewohner normieren | 38,67 |
| [archived/custom_10/](archived/custom_10/) | Chor-Pegel mit physikalisch fester Steigung (10 dB/Dekade) | No-Go im Vortest |
| [archived/custom_11/](archived/custom_11/) | CRNN-Zähler mit Additivitäts-Selbstüberwachung auf ungelabelten Volieren-Clips | 34,50 |
| [archived/crnn_r1/](archived/crnn_r1/) | Yangs Verfahren auf Quelea und Ibis übertragen | Quelea 10,5–46 · Ibis 1,5–2,0 |

Rang 4 ist die Baseline selbst. `archived/` hält alle eigenen Ansätze außer der Referenz (seit 2026-10-08,
vorher nur die auf eval deutlich schlechteren); sie bleiben in allen Vergleichstabellen. Gemeinsame Skripte und ihre Ergebnisse
(Scorer, Vergleich, Konsistenzprüfung, Notebook-Generator) liegen in `scripts_tmp_results/`.

## Gemeinsame Grundlage

Alle Ansätze außer r1 laufen auf `aria-inference` (BirdNET + PERCH v2 + Fusion),
alle Eval-Zahlen werden gegen `baseline/repo/eval_ground_truth.csv` gerechnet
(nach der Challenge veröffentlicht: Quelea 153 / 61, Flamingo 11 / 195, Ibis 4 / 4).
Quelea und Ibis sind in allen vier Einreichungen die Baseline-Rezepte — die
Einreichungen unterscheiden sich ausschließlich im Rosaflamingo.

`scripts_tmp_results/compare_all.py` sammelt alle Varianten in eine Tabelle (`compare_all.txt`).

## Was die Reproduktion zeigt

Drei der vier Einreichungen lassen sich auf Eval in die Nähe des Leaderboards
bringen, aber keine aus dem im Paper genannten Grund. Rang 1 ordnet die
dev-Volieren falsch (μ(107) > μ(161)) und trifft Eval per Extrapolation. Rang 2
reproduziert exakt, sobald man Leons Koeffizienten mit Leons Detektor-Settings
paart — mit *einem* Detektor für dev und Eval bleibt Flamingo-MAE 43 statt 23,5.
Gemeinsam ist allen: vier dev-Punkte, davon zwei derselbe Bestand, tragen keine
LOO-Aussage, und der Rosaflamingo ist die einzige Zeile, die zählt.

## Mehrwert der eigenen Ansätze

`scripts_tmp_results/value_check.py` → `value_check.csv` (WP-R-02; Kriterien vorab im WP, Freeze `value_check_prereg.json`).
Eval-Anteile sind post-hoc. **M1** eval besser als Baseline (73,0 / 0,5 / 2,0) im Punktwert, in ≥ 8/10
gepaarten Clip-Bootstrap-Seeds (Ziehung = custom_8/WP-K-106) und ≥ 80 % der Zähler-Seeds; **M2** ≤ bestes
offizielles Leaderboard-Ergebnis der Art (Flamingo 20,0 · Quelea 1,5 · Ibis 3,0); **M3** besser als die
eigene Ablation (Punkt + ≥ 8/10 Seeds); **M4** dev besser als Baseline (Ibis: dev-Tage, Baseline 1,67).

| Ansatz | Art | Eval | M1 Resampl. / Zähler | M2 | M3 Ablation | M4 dev | Urteil |
|---|---|---:|---|:-:|---|---|---|
| new_approach | Flamingo | 18,0 | ✓ 10/10 · 10/10 | ✓ | ✓ Mittel statt Tail 37,0 (10/10) | ✓ 18,25 | **echter Mehrwert** |
| new_approach | Ibis | 0,5 | ✓ 10/10 · 5/5 | ✓ | ✓ Mittel 1,5 (10/10) | ✓ Tage 0,67 | **echter Mehrwert** |
| custom_5 | Flamingo | 37,0 | ✓ 10/10 · 10/10 | ✗ | ✗ MSC ≡ 1 35,0 (0/10) | ✓ 14,25 | teilweise |
| custom_8 | Flamingo | 65,5 | ✓ 10/10 · – | ✗ | ✓ ohne Remap 73,0 (10/10) | ✓ 25,50 | teilweise |
| custom_7 | Flamingo | 67,0 | ✗ 10/10 · 4/10 | ✗ | ✗ lin0 19,5 (0/10) | ✓ 17,25 | kein |
| custom_7 | Ibis | 2,0 | ✗ 5/10 · 1/5 | ✓ | ✗ lin0 0,5 (0/10) | ✗ Tage 2,83 | kein |
| custom_3 | Flamingo | 75,0 | ✗ 0/10 | ✗ | ✓ c0 75,5 (9/10) | ✗ 38,75 | kein |
| custom_3 | Quelea | 3,5 | ✗ 0/10 | ✗ | ✗ c0 0,5 (0/10) | ✗ 19,50 | kein |
| custom_3 | Ibis | 2,0 | ✗ 4/10 | ✓ | ✗ c0 2,5 (1/10) | ✗ Tage 2,33 | kein |
| custom_1 | Ibis | 1,0 | ✓ – · 6/6 Encoder | ✓ | ✓ Null-Modelle ≥ 2,5 | ✗ 5,83 vs 0,00 | kein |

Ohne eigenen Beitrag (Ausgabe = Referenz- oder Baseline-Rezept) und damit *kein Mehrwert*: Quelea bei
new_approach, custom_5, custom_7, custom_8 (alle 0,5 = Baseline-CWR); Ibis bei custom_5 (= new_approach) und
custom_8 (= Baseline). custom_1 Flamingo No-Go, Quelea nicht gebaut.

- **new_approach** — der einzige echte Mehrwert, und er liegt im Tail der CRNN-Ausgaben, nicht im Netz
  allein: Mittel statt p99/top1pct auf denselben Ausgaben verliert in jedem Seed. Flamingo-M2 ist knapp:
  Zähler-Seeds nur 5/10 ≤ 20,0 (Mittel 21,65; 10-Seed-Ensemble 23,5, WP-K-107). Ibis: eval_6/eval_7 sind
  Zwillinge (ein Punkt); dev-Tage 0,67 gegen Baseline 1,67.
- **custom_5** — der Gewinn gegenüber der Baseline ist der geerbte CRNN-Tail; die Kohärenz selbst
  schadet auf eval (konstante MSC 35,0 gegen 37,0, 0/10 Seeds), obwohl dev sie stützt (14,25 vs 18,25).
- **custom_8** — kleiner, robuster, mechanistisch belegter Gewinn (Remap American → Greater Flamingo,
  −7,6 ± 0,8, 10/10); nur gegenüber der Baseline, weit über Rang 1.
- **custom_7** — die Potenzkurve ist auf eval der Fehler (eval_8 311 statt 195); lineare Kurve 19,5.
- **custom_3** — Pooling über Arten hilft nirgends, wo es zählt; c0 (Baseline-Logik) ist bei Quelea besser.
- **custom_1** — eval schlägt Baseline und Null-Modelle, dev nicht (5,83; ohne Kalibrierung, kein Plateau,
  WP-K-108): kein belegter Mechanismus.
