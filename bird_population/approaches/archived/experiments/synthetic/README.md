# experiments/synthetic · quellengetrennte synthetische Volieren

Frage: trägt „Bestand aus dem oberen Rand der Clip-Verteilung lesen" (siehe
`../../../new_approach/`) über die drei Challenge-Arten hinaus, und wo sättigt es?
Auf den echten Volieren ist das nicht messbar — fünf Bestandswerte beim Flamingo,
zwei beim Ibis. Hier sind die Bestände frei wählbar und exakt.

Damit Kalibrierung und Test keine Aufnahme teilen, kommt jede Teilmenge aus einem
anderen Portal: **dev** Xeno-Canto, **eval** iNaturalist, **test** Observation.org.
Hintergründe stammen aus dev- bzw. eval-Volieren des Korpus. Warum diese Arten
und Portale: Gedächtnisnotiz `sound-source-portals`; kurz: Schnittmenge aus den
87 Labels des ARIA-Detektors (sonst kann die Baseline nichts zählen) und ≥100 /
≥100 / ≥50 Aufnahmen auf den drei Portalen.

## Ablauf

```
download.py all                 Rohaufnahmen, 400 je Art und Portal
prepare.py <split> convert filter snippets background
build.py clips dev              Yang-Klipsatz je Art (Training)
build.py aviaries <split>       virtuelle Volieren, 3 Tage × 1000 Clips
baseline_synth.py <split>       ARIA + Stage-2-Merkmale der offiziellen Baseline   [GPU]
crnn_synth.py train <art> --seed s · crnn_synth.py infer <split>                  [GPU]
evaluate.py                     Baseline / Rang 1 / neuer Ansatz, dev-kalibriert → results/
```

Alles Erzeugte liegt unter `data/synthetic_<split>/` (`raw/`, `wav32/`,
`snippets/`, `background/`, `clips/`, `aviaries/`, `baseline/`, `crnn/`, `logs/`),
hier nur Code und `results/`.

## Was in den virtuellen Volieren steckt

Je Tag zwei versteckte Parameter — Aktivitätswahrscheinlichkeit *a* und
Rufwahrscheinlichkeit je Vogel *q* — damit der Mittelwert der Rufe **keine**
Funktion des Bestands allein ist. Genau diese Störgröße soll die Tail-Statistik
überleben; Bereiche in `build.py`. Bestände unterscheiden sich zwischen den
Splits, damit kein N in Kalibrierung und Test zugleich vorkommt.

Der neue Ansatz ist vorab festgelegt (`evaluate.py`, `PREREG`): Chor/Trupp → p99
je Voliere, sparse → obere 1 % je Tag. Die dev-gewählte Variante wird zusätzlich
berichtet, um die Kosten der Auswahl zu zeigen.

## Ergebnis des ersten Durchlaufs (2026-09-16)

Der vorregistrierte Tail-Ansatz schlägt die Baseline hier **nicht** (eval MAE 13,9
gegen 12,4; test 17,8 gegen 14,7; kein Paarvergleich signifikant). Die r1_r2-Regel
wählt für alle Chorarten Yangs OLS und landet beim niedrigsten MAE (7,7 / 10,4),
aber mit schlechterem Medianfehler als die Baseline. Tabellen: `results/`.

Drei gemessene Gründe, die vor einem zweiten Durchlauf zu beheben sind:

1. **Der Generator variiert q**, die Rufwahrscheinlichkeit je Vogel, um den Faktor 10
   pro Tag. Bei k ~ Binomial(P, q) skaliert der obere Rand mit P·q — der Tail kann q
   per Konstruktion nicht wegmitteln, nur die Aktivität *a*. Der reale Befund am Ibis
   war das Gegenteil: q stabil, a variabel. Ein v2-Generator hält q je Art fest.
2. **Zähler-Deckel**: Netze mit n_max = 50 sättigen bei ≈47 Rufen je Clip, die
   Chor-Clips erreichen bis 128. p99 ist ab P ≈ 100 flach.
3. **Quellenwechsel**: das auf Xeno-Canto trainierte Netz liefert auf iNaturalist- und
   Observation.org-Audio nur etwa den halben Rufwert bei hohem N (Korrelation je Clip
   bleibt > 0,9). Der ARIA-Detektor der Baseline zeigt diese Verschiebung nicht.
