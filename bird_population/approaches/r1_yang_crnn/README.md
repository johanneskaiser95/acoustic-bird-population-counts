# Rang 1 · Yang et al. (WHU / BJTU / Tampere) — Two-Stage CRNN

Quelle: [Report](../../arbeiten/literature/biodcase_2026/r1_Yang_task6_technical_report.pdf),
deutsche Übersetzung im Chatverlauf. Kein Code veröffentlicht.

Synthetischer Datensatz → Mel-CRNN regressiert Rufe je 3-s-Clip → (μ, σ) je
Voliere → OLS auf vier dev-Punkten. Quelea und Ibis bleiben Baseline.

## Lauf

```bash
scripts/download_xeno_canto.py       # 449 Rosaflamingo-Aufnahmen (Paper: 429; Archiv gewachsen)
scripts/download_interference.py     # Nicht-Zielarten der dev-Volieren
scripts/prepare_sources.py convert|filter|snippets|background
scripts/build_synthetic.py           # -> data/synthetic_flamingo/{train,val}/, labels.csv
./crnn.py train --seed 0             # -> results/crnn_seed0/
./infer_aggregate.py --checkpoint results/crnn_seed0/best.pt
```

`run_chain.sh` fährt das alles nacheinander, wartet auf Downloads und GPU;
`SYN_VARIANT=v2 …` bzw. `run_chain_v2.sh` baut und trainiert die zweite Variante.
Der synthetische Datensatz liegt unter `data/synthetic_flamingo/` im Projekt-Root.

## Zwei Schnipsel-Varianten

Der ≥0,9-Filter behält fast alles: 96 % der 3-s-Fenster überlappen ihren
Nachbarn, zusammengelegt sind es 676 Regionen mit 12,7 von 13,5 h Audio — viele
Xeno-Canto-Aufnahmen sind durchgehender Kolonie-Chor. Eine reine Schwelle
schneidet daraus jeden Burst:

| | v1 (`snippets_flamingo.csv`) | **v2** (`snippets_flamingo_v2.csv`) |
|---|---|---|
| Fenster | einzeln (Rufe doppelt) | zu Regionen zusammengelegt |
| Schwelle | Floor + 6 dB, Peak − 20 dB | Floor + 12 dB, Peak − 12 dB |
| Isolation | keine | 150 ms Stille vor und nach dem Ruf |
| Flamingo-Schnipsel | 103.984 aus 410 Aufnahmen | 4.867 aus 303 |
| Paper | | 2.587 aus 429 |

v2 ist die Reproduktion („isolated call snippets"); v1 läuft als
Sensitivitätsvergleich mit. Ergebnisse in `results/crnn_seed<k>[_v2]/`.

## Was das Paper festlegt — und was hier entschieden wurde

Festgelegt und übernommen: Fenster 3 s / 50 % Überlappung, Filter BirdNET+PERCH
≥ 0,9, Schnipsel 0,12–1,50 s, Split nach XC-Aufnahme-ID, 32 kHz mono, N ∈ 0..50,
150/10 Clips je N, n_interf ∈ {0,1,2,3}, Gains U[−10,+10] dB, die vollständige
Architektur (Frontend, 3 Conv-Blöcke, BiGRU, Kopf, Softplus), AdamW 3e-4 / 1e-4,
Batch 32, Clip 5, √MSE-Loss, Plateau ×0,5, Early-Stop 10, OLS auf (μ, σ).

Offen gelassen und hier fixiert (Details in den Skript-Köpfen):
- **Filter** = `aria-inference` (dasselbe BirdNET+PERCH-Ensemble wie die Baseline).
- **Hüllkurven-Schwelle**: 20. Perzentil + 6 dB, mindestens Peak − 20 dB.
- **Interferenz-Arten** = die 27 Nicht-Zielarten der dev-Volieren.
- **Pegel**: Komponenten auf gleiche RMS normiert, dann der Zufallsgain.
- **Hintergrund**: Clips ohne Flamingo-Detektion aus allen sechs dev-Volieren,
  von 2,75 auf 3,0 s **gekachelt**, nicht mit Stille gefüllt.

## Zwei Fallen aus dem Nachbarprojekt

Alle Korpus-Dateien sind 2,75 s lang — außer `dev_aviary_2` mit 5,25 s. Wer auf
3 s zero-padded, gibt der 107er-Voliere als einziger echte drei Sekunden Audio;
das verschiebt ihr μ um rund ein Viertel. Deshalb liest `infer_aggregate.py`
überall die ersten 2,75 s und füttert ungepolstert. Und: die μ-Ordnung der
Volieren ist nicht lauf-stabil — deshalb drei Seeds, nicht einer.

## Befund

Die Eval-Zahlen von v2 (Gesamt-MAE 9,7–15,0 über drei Seeds, Leaderboard 9,17)
liegen nahe an der Einreichung — aber nicht aus dem Grund, den das Paper nennt.
Die dev-LOO ist mit 52–116 katastrophal (Paper: 1,50), weil μ die dev-Volieren
falsch ordnet: μ(107) ≈ 2,3 > μ(161) ≈ 1,5, in allen drei Seeds, auch ohne
Padding-Artefakt. Die OLS auf vier Punkten bekommt dadurch ein negatives
μ-Gewicht und ein großes σ-Gewicht; dass eval_8 (μ ≈ 3,6, weit außerhalb des
dev-Bereichs 0,6–2,5) trotzdem bei 230–280 landet, ist Extrapolationsglück, kein
Modell. v1 (Chor-Fragmente statt isolierter Rufe) ordnet dev ebenso falsch und
trifft Eval schlechter (17–25,5). Die Zahl 1,50 aus dem Paper ist mit der
publizierten Beschreibung nicht erreichbar; was im Nachbarprojekt als
„Sättigung des gelernten Zählers" beschrieben ist, zeigt sich hier als
Inversion zwischen den beiden großen Volieren.
