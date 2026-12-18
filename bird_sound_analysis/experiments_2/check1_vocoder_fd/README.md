# Check 1 · Fréchet Distance und Vielfalt mit Griffin-Lim, Vocos und BigVGAN-FT

**Frage:** Ändert der Vocoder die Verteilungsmaße der erzeugten Rufe, und hält die FD-Rangfolge der Generatoren,
auf die sich B2.4 stützt?
**Wo:** [fd_vocoder.py](fd_vocoder.py) → [results/](results/). Liest nur die fertigen Perch-2.0-Ausgaben des alten Repos
(`data_gen/work/det/perch/clean__<version>.npz`); Laufzeit ~13 min auf dem PC.

**Eingaben:**
- Generatoren `multi_species` und `one_each_conv` bei g = 1 und 2, je 3 Generator-Seeds. Vocoder: Griffin-Lim (64 It.),
  Vocos (`+vocos`, das Modell aus 6.2.5), Vocos weitertrainiert (`+vocos2`, WP-F-01), BigVGAN-v2 mit Fine-Tuning.
- Referenz: die echten Xeno-canto-Testrufe (112–300 je Art), unverändert, gepaart über den Rufnamen.
- Clips: Ruf auf einem Rauschboden 60 dB unter REF_RMS (`clean`), **nicht** mit Volierenhintergrund (`generate.py clips`).

**Nicht gerechnet:** `multi_conv` mit Vocos/BigVGAN. Seine Spektrogramme wurden nie gespeichert (`work/spec/` hat keine
`multibudget_*`); dafür müssten Generator, Vocoder, Clips und Perch neu laufen (Code des alten Repos, Scheduler).
Genau dieser Generator (`multi_conv`, g = 1, Seeds 0–2, laut `results/griffin_vs_vocoder/prereg_vocoder.json`) steht
hinter den Vocoder-Zählern in 7.2.

## Ergebnis (2026-11-29)

Mittel über 8 Arten und 3 Seeds. (a) Basis aus echten + erzeugten Rufen wie Tab. 6.12, (b) feste Basis aus den echten Rufen.

| Generator | FD (a) GL / Vocos / BigVGAN-FT | FD (b) GL / Vocos / BigVGAN-FT | Vielfalt GL / Vocos / BigVGAN-FT |
|---|---|---|---|
| `one_each_conv`, g = 1 | 3,63 / 3,74 / 3,51 | 2,76 / 2,82 / 2,66 | 0,896 / 0,888 / 0,890 |
| `multi_species`, g = 1 | 3,93 / 4,08 / 3,88 | 2,94 / 3,05 / 2,89 | 0,924 / 0,908 / 0,918 |
| `one_each_conv`, g = 2 | 4,42 / 4,57 / 4,18 | 3,27 / 3,40 / 3,07 | 0,919 / 0,906 / 0,913 |
| `multi_species`, g = 2 | 4,67 / 4,70 / 4,44 | 3,60 / 3,68 / 3,42 | 0,836 / 0,824 / 0,829 |
| echt durch den Vocoder | 0,13 / 0,62 / 0,12 | 0,11 / 0,50 / 0,10 | 0,998 / 0,963 / 0,982 |
| `multi_conv`, g = 1 / g = 2 (nur GL) | 3,07 / 3,77 | 2,28 / 2,79 | 0,951 / 0,918 |

- **Reproduktion:** Spalte GL (a) gibt Tab. 6.12 exakt wieder (Prüfung im Skript); die Pipeline ist dieselbe.
- **Rangfolge:** Mit jedem Vocoder und beiden Basen gleich: `one_each_conv` g1 < `multi_species` g1 <
  `one_each_conv` g2 < `multi_species` g2. Die Vielfalt ordnet ebenfalls in allen Vocodern gleich.
- **Vocoder-Effekt, gepaart gegen GL** (feste Basis, 95-%-Bootstrap über Rufe, 2.000 Ziehungen,
  [bootstrap_vs_gl.csv](results/bootstrap_vs_gl.csv)): BigVGAN-FT senkt die FD um 0,05 bis 0,19, alle Intervalle unter
  null; Vocos hebt sie um 0,06 bis 0,13, alle Intervalle über null; `vocos2` liegt dazwischen (+0,02 bis +0,06).
  Die Verschiebungen sind klein gegen die Abstände zwischen den Generatoren (0,3 bis 1,0).
- **Anteil des Generators:** FD(erzeugt) minus FD(echt durch denselben Vocoder) liegt bei 2,3 bis 3,5 (feste Basis,
  [generator_share.csv](results/generator_share.csv)); die Vocoder-Decke ist 0,1 (GL, BigVGAN-FT) bis 0,5 (Vocos).
  Der Abstand zu echten Rufen kommt also fast ganz aus dem Generator.
- **Spearman gegen den Flamingo-eval-Fehler** (deskriptiv, die Zähler sahen nur GL-Rufe; [spearman.csv](results/spearman.csv)):
  mit `multi_conv` (12 Generatoren, nur GL) FD +0,90, Vielfalt −0,85 wie im Text. Ohne `multi_conv` (9 Generatoren)
  FD (a) +0,77 (GL), +0,82 (Vocos), +0,75 (BigVGAN-FT); feste Basis +0,78 / +0,88 / +0,90; Vielfalt −0,68 in allen.

**Lesart für B2.4:** Die FD-Rangfolge der Generatoren ist kein Griffin-Lim-Artefakt. Ob `multi_conv` mit einem
neuronalen Vocoder dieselbe Stellung behält, ist offen (nicht gerechnet).
