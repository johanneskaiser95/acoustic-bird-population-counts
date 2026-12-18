# crnn_r1 · Rang-1-Ansatz auf Quelea und Ibis

Yang et al. haben ihr CRNN nur für den Rosaflamingo gebaut und die beiden
anderen Zielarten auf den Baseline-Rezepten gelassen. Hier wird derselbe Ansatz
auf sie übertragen — **ein eigenes Netz je Art**, weil sich ihre Rufdichten um
zwei Größenordnungen unterscheiden. Der Flamingo-Lauf bleibt in
[../../r1_yang_crnn/](../../r1_yang_crnn/); die Architektur wird von dort importiert,
damit es im Projekt nur eine Definition davon gibt.

Alles läuft **ausschließlich auf dem Entwicklungssatz**. Kein Eval-Audio.

## Lauf

```bash
./prepare.py quelea download convert    # Xeno-Canto (einmalig, Netzwerk)
./run_all.sh quelea                     # Filter → Schnipsel → Mischung → 3 Seeds → dev-Auswertung
./run_all.sh ibis
```

Ergebnisse in `results/<art>_seed<k>/`: `best.pt`, `log.csv`, `clips_<voliere>.csv`,
`dev_summary.json`.

## Warum je Art ein eigenes Netz

| | Rosaflamingo | Blutschnabelweber | Hagedasch-Ibis |
|---|---:|---:|---:|
| Bestände im Devset | 52, 52, 107, 161 | 153, 61 | 6, 4 |
| Clips mit Detektion | 66–83 % | 33–60 % | 0,9–1,4 % |
| Detektionen pro Stunde | 786–999 | 399–720 | 10–16 |
| Label-Bereich hier | 0…50 | 0…50 | **0…10** |
| Clips je N (Training) | 150 | 150 | **700** |

Ein gemeinsamer Bereich 0…50 würde beim Ibis fast die gesamte Auflösung in eine
Region legen, die das Korpus nie erreicht — bei 4 Tieren enthält ein Clip null
oder einen Ruf. Die Clipzahl je N steigt gegenläufig, damit beide Datensätze
etwa gleich groß bleiben (≈ 7 700 Trainingsclips).

Xeno-Canto-Material ist der zweite Grund: 448 Aufnahmen (13,4 h) für den
Flamingo, 292 (2,5 h) für den Ibis, aber nur **50 (0,6 h)** für den Quelea.
Deshalb steht dessen Filterschwelle bei 0,7 statt 0,9 — mit 0,9 bliebe zu wenig
übrig. Was tatsächlich herauskommt, steht im Lauf-Log.

## Was hier nicht geht, und warum es trotzdem läuft

Yangs zweite Stufe ist `Ĉ = w₁·μ + w₂·σ + b`, also **drei Parameter**. Beide
Arten haben **zwei** Kalibriervolieren. Das System ist unterbestimmt — nicht
ungenau, sondern nicht lösbar; `evaluate_dev.py` fittet es deshalb nicht,
sondern meldet es als solches. Stattdessen zwei Auswertungen, die auf zwei
Punkten definiert sind:

- **Proportionalitätstest.** μ(N₁)/μ(N₂) gegen N₁/N₂, ausgedrückt als Exponent
  b = ln(μ-Verhältnis) / ln(Bestandsverhältnis). b ≈ 1 heißt proportional,
  b < 1 sättigend. Braucht keine Kalibrierung und ist der falsifizierbare Teil.
- **Ein-Parameter-LOO.** `Ĉ = μ / r`, r aus der jeweils *anderen* Voliere. Eine
  echte Held-out-Vorhersage — mit genau einem Trainingspunkt je Fold.

Für den Ibis kommt hinzu, dass die Prämisse des Verfahrens nicht zutrifft: der
Ansatz existiert, weil Detektionen bei synchronem Chor sättigen, und bei vier
Tieren gibt es nichts zu sättigen. Die Baseline erreicht dort dev-LOO 0,00. Das
Ergebnis ist deshalb als Gegenprobe zu lesen, nicht als Schätzer.

## Aufbau

| Datei | Inhalt |
|---|---|
| `config.py` | Bestände, Label-Bereich, Filterschwelle je Art |
| `prepare.py` | download · convert · filter (GPU) · snippets · background |
| `build_synthetic.py` | die Mischung; Störrufe = 27 Nicht-Zielarten **plus die beiden anderen Zielarten** |
| `train.py` | Training, Architektur aus `../../r1_yang_crnn/crnn.py` |
| `evaluate_dev.py` | μ/σ je Voliere, Proportionalitätstest, Ein-Parameter-LOO |

Die synthetischen Datensätze liegen unter `data/synthetic_quelea/` und
`data/synthetic_ibis/` im Projekt-Root, parallel zu `data/synthetic_flamingo/`.
