# r_1_r_2 · Rang 1 für den Flamingo, Rang 2 für die übrigen — und was dabei herauskam

Auftrag war, Yangs CRNN für den Rosaflamingo mit Leons Morphologie-Merkmal für
die beiden anderen Arten zu kombinieren. Gebaut, gemessen — und an zwei Stellen
hat die Messung die Bauvorschrift widerlegt.

## Ergebnis: 6,33 MAE über die sechs gewerteten Zeilen

| Voliere | Art | wahr | Vorhersage | Fehler | Methode |
|---|---|---:|---:|---:|---|
| eval_aviary_4 | Rosaflamingo | 11 | 40 | +29 | CRNN · p99 je Voliere |
| eval_aviary_8 | Rosaflamingo | 195 | 202 | +7 | CRNN · p99 je Voliere |
| eval_aviary_1 | Blutschnabelweber | 153 | 154 | +1 | Baseline · CWR |
| eval_aviary_2 | Blutschnabelweber | 61 | 61 | +0 | Baseline · CWR |
| eval_aviary_6 | Hagedasch-Ibis | 4 | 3 | −1 | CRNN · obere 1 % je Tag |
| eval_aviary_7 | Hagedasch-Ibis | 4 | 4 | +0 | CRNN · obere 1 % je Tag |

| System | Flamingo | Quelea | Ibis | **gesamt** |
|---|---:|---:|---:|---:|
| **dieses** | **18,00** | **0,50** | **0,50** | **6,33** |
| Rang 1 · Yang | 20,00 | 4,50 | 3,00 | 9,17 |
| Rang 2 · Leon | 23,50 | 6,00 | 10,50 | 13,33 |
| Rang 3 · You | 61,50 | 3,50 | 3,00 | 22,67 |
| offizielle Baseline | 69,00 | 1,50 | 3,00 | 24,50 |

`select.py` wählt je Art aus 20 Kandidaten — Baseline-Rezept, Leons Variante,
Yangs OLS und die CRNN-Ausgaben durch sechs Clip-Statistiken × drei
Tages-Aggregationen — **allein nach dev-LOO**, Gleichstand entschieden durch die
Spreizung der Raten zwischen den dev-Volieren. Die sechs Eval-Zeilen werden
einmal danach gerechnet.

## Was die Messung widerlegt hat

**Leons Merkmal trägt nur die Chorart.** Die Bänder für Quelea und Ibis hat er
nie publiziert; `measure_bands.py` misst sie aus dem Korpus (mittleres
dB-Spektrum der Clips mit Detektion minus derer ohne). Die Methode validiert
sich am Flamingo selbst: gemessener Peak 844 Hz, Halbwertsband 656–1359 Hz,
sauber innerhalb seiner publizierten 400–1500 Hz. Quelea liegt bei 2500–8000 Hz
(+11 dB, scharf), der Ibis ist breitbandig (4000–10000 Hz, nur +4 dB).

Mit den richtigen Bändern gerechnet, schadet `estoc_banda` beiden Arten:

| Art | Merkmal | estoc | dev-LOO | Eval |
|---|---|---|---:|---:|
| Quelea | CWR | nein | **0,50** | **0,50** |
| Quelea | CWR | ja | 6,00 | 3,50 |
| Ibis | Bout-Rate | nein | 0,00 | 2,00 |
| Ibis | Bout-Rate | ja | 2,00 | 2,00 |

Das dev-Kriterium erkennt das von selbst und wirft die Leon-Variante für beide
hinaus — dasselbe Ergebnis, zu dem Leon in seinem Report kam, hier aber an
gemessenen Bändern statt an seinem Flamingo-Band.

**Yangs zweite Stufe ist der schwächste Teil seines eigenen Systems.** Seine OLS
über μ und σ erreicht auf denselben Netzausgaben dev-LOO 90,8 und Eval 30,0.
Dieselben Ausgaben durch eine Ein-Parameter-Rate auf einer Tail-Statistik:
dev-LOO 18,3 und Eval 18,0, mit `eval_aviary_8` auf 202 gegen 195. Drei
Parameter auf vier Punkte sind der Fehler, nicht das Netz.

## Der gemeinsame Nenner

Bei allen drei Arten gewinnt dieselbe Idee: **die Bestandsgröße aus dem oberen
Rand der Verteilung lesen, nicht aus dem Mittelwert.** Der Mittelwert und die
Bout-Rate sind Aktivitätsmaße; die Rufhäufigkeit schwankt zwischen Standorten
und Tagen um den Faktor zwei, die Zahl gleichzeitig rufender Tiere nicht.
Beim Ibis ist es die obere 1 %, beim Flamingo p99 — je dichter der Chor, desto
weiter innen liegt der informative Punkt.

Einzige Ausnahme: der Quelea, wo die schlichte CWR gewinnt. Dort sind die
Eval-Volieren zeitliche Fortsetzungen der dev-Volieren mit praktisch identischer
Detektionsrate (1272 → 1266 bei 153 Tieren), es gibt also keinen
Aktivitätsunterschied aufzufangen.

## Vorbehalte

- Der Flamingo-Fehler steckt fast ganz in `eval_aviary_4`: 11 Tiere liegen weit
  unter dem Kalibrierbereich von 52–161, die Vorhersage 40 ist Extrapolation.
  Ohne diese Zeile läge der Gesamtfehler bei 1,60.
- Die Kandidatenfamilie (Tail-Statistiken, Tages-Aggregation) entstand, nachdem
  der Aktivitätsunterschied zwischen dev und eval am Ibis aufgefallen war. Die
  Auswahl *innerhalb* der Familie ist dev-only, die Familie selbst nicht.
- Die Ground Truth des Evaluationssatzes wurde erst nach der Challenge
  veröffentlicht. Das hier ist eine nachträgliche Rekonstruktion, keine
  Einreichung.

## Dateien

| Datei | Inhalt |
|---|---|
| `select.py` | dev-Auswahl über 20 Kandidaten je Art, dann die sechs Zeilen (`predictions.csv`, `summary.json`) |
| `models/<art>_seed{0,1,2}/` | die neun CRNN-Checkpoints (Yangs Netz, `crnn.py`) mit ihren Clip-Ausgaben je Voliere; `seed{3,4}` nur für die Seed-Streuung (WP-V-07), `flamingo_seed{5..9}` nur für WP-K-107; `select.py` liest weiter 0–2 |
| `select_seeds.py` | `select.py` je Seed und über alle Seeds → `results/seeds/` (von `../compare_all.py` übernommen, Streuung in `../seed_spread.csv`) |
| `measure_bands.py` | Frequenzbänder je Art aus dem Korpus → `bands.json` |
| `estoc.py` | Leons Operatorkette, Band je Art → `estoc/<art>/` |
| `combine.py` | die wörtliche Auftragsvariante (Rang 1 + Rang 2), 18,33 MAE |
| `rank2_variants.json` | alle vier Merkmalsvarianten der Rang-2-Idee |
| `results/` | Tagesvergleich Ibis gegen die Baseline (`perday_pairs_top1pct.csv`, `final_report.json`): 2,81 → 0,81, 127/128 Tage besser über 8 Seeds |

Baseline-Merkmale werden aus `../baseline/features/` gelesen; das Netz für
Flamingo wurde in `../r1_yang_crnn/` trainiert, die für Quelea und Ibis in
`../archived/crnn_r1/`. Die Checkpoints hier sind Kopien, der Ordner läuft ohne beide.
