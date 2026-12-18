# Check 2 · Erkennungsrate erzeugter Rufe im Vergleich mit der Literatur

**Frage:** Wie erkennbar sind die erzeugten Rufe dieser Arbeit im Vergleich mit den Generatoren aus 3.3?
**Wo:** [compare_rates.py](compare_rates.py) → [results/rates_vs_literature.csv](results/rates_vs_literature.csv).

**Warum das Verhältnis:** Absolute Raten sind nicht vergleichbar (Klassifikator, Klassenzahl, Hintergrund, Schwelle).
Am ehesten vergleichbar ist Rate erzeugt / Rate echt mit demselben Klassifikator. Ein grober Vergleich, kein Test.

## Ergebnis (2026-11-29)

| Studie | Generator | Klassifikator, Klassen | Bedingung | erzeugt | echt | Verhältnis |
|---|---|---|---|---|---|---|
| diese Arbeit | `multi_conv`, g = 1 | ARIA, vortrainiert, offen (Tausende Arten) | Volierenhintergrund | 0,346 | 0,393 | 0,88 |
| | | | sauber (Rauschboden) | 0,521 | 0,565 | 0,92 |
| diese Arbeit | `multi_species`, g = 2 | dito | Volierenhintergrund | 0,356 | 0,393 | 0,91 |
| | | | sauber | 0,540 | 0,565 | 0,96 |
| diese Arbeit | Stable Audio 3 (wiss. / Trivialname) | dito | Volierenhintergrund | 0,021 / 0,036 | 0,393 | 0,05 / 0,09 |
| | | | sauber | 0,008 / 0,018 | 0,565 | 0,01 / 0,03 |
| Song et al. 2026 | BirdDiff | ResNet50 auf eigenen echten Daten, 12 Kategorien geschlossen (Rate 8 %) | Testclips 2 s | 0,701 | > 0,90 | < 0,78 |
| Song et al. 2026 | DiffWave | dito | dito | 0,359 | > 0,90 | < 0,40 |
| Deng et al. 2026 | TangoFlux ohne Fine-Tuning | AVEX/BEATs auf echtem Audio, 42 Lautanker über 6 Arten (~7 je Art, Rate ~14 %) | Testset | 0,179 | 0,885 | 0,20 |
| Deng et al. 2026 | TangoFlux mit Fine-Tuning | dito | dito | 0,599 | 0,885 | 0,68 |
| Deng et al. 2026 | Event-Aware, nur Zebrafink | dito | dito | 0,758 | 0,856 | 0,89 |

Top-1 statt „ARIA meldet die Art“ ändert die eigenen Verhältnisse kaum (0,90 / 0,92 / 0,90 / 0,98), siehe CSV.

**Lesart:**
- Die trainierten Generatoren dieser Arbeit erreichen 0,88 bis 0,96 der Rate echter Rufe. Das liegt über BirdDiff
  (< 0,78) und über TangoFlux mit Fine-Tuning (0,68), etwa auf der Höhe des Zebrafinken bei Deng et al. (0,89).
- Stable Audio 3 ohne Anpassung (0,05–0,09) liegt deutlich unter TangoFlux ohne Fine-Tuning (0,20). Ein Grund kann
  die Aufgabe sein: ARIA wählt aus Tausenden Arten, der Klassifikator von Deng et al. aus etwa sieben Ankern je Art.
- Ohne Volierenhintergrund steigen die eigenen Raten, das Verhältnis steigt leicht (0,88 → 0,92).

**Grenzen:** Andere Klassifikatoren (vortrainiert und offen gegen eigens trainiert und geschlossen), andere Klassen
(Arten gegen Lautanker), andere Hintergründe; BirdDiff nennt für echte Rufe nur „über 90 %“, das Verhältnis ist daher
eine Obergrenze. Ein FD-Vergleich mit fremden Arbeiten ist nicht möglich, ohne deren Audio selbst neu zu messen
(gleiches Embedding, gleiche Referenzmenge, gleiche Rufzahl je Art, feste Projektionsbasis).

**Quellen:** `writings/literature/generative_models/song2026_birddiff.pdf` (PDF S. 3 Datensatz, S. 10 Klassifikator,
S. 11 Tab. 2), `deng2026_behavior_conditioned.pdf` (S. 3 Abschnitt 4.1, S. 4 Tab. 2 und 3). Eigene Raten:
`bird_population/data_gen/results/wp_f/WP-F-05_budget/detector.csv`, `data_gen/results/detector.csv` (ARIA, xc,
Mittel über 8 Arten und 3 Generator-Seeds).
