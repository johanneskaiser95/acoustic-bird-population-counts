# custom_5 — Räumliche Quellenzählung aus Stereo

Alle bisherigen Pipelines mischen auf Mono. Dabei sind 13 von 16 Volieren echtes
Zweikanal-Audio (gemessen 2026-09-30, 20 Clips je Voliere):

| Kanäle | Volieren |
|---|---|
| identisch (Doppel-Mono) | dev_1, dev_5, eval_1 |
| zwei Kanäle, Korrelation 0,03–0,40 | alle übrigen 13, darunter **eval_4** und eval_8 |
| auffällig | dev_2: Pegelunterschied 41,5 dB (ein Kanal fast stumm?) |

Stereo liefert zwei Signale, die Mono nicht hat:

1. **Richtung/Laufzeit** je Ruf (GCC-PHAT-TDOA, ILD). Gleichzeitig rufende
   Vögel an verschiedenen Orten sind trennbar. Daraus ergibt sich eine
   Untergrenze für die Zahl der Rufer pro Clip.
2. **Diffusität** (interaurale Kohärenz im Zielband). Ein Chor vieler Vögel
   klingt diffuser als wenige Rufer.

**Einzigartig:** Der einzige Ansatz, der den zweiten Kanal nutzt.
`dev_5` (Mono) und `dev_6` (Stereo) haben denselben Bestand von 52 Vögeln. Das
ergibt eine natürliche Kontrolle.

**Risiken:** Die Mikrofongeometrie ist unbekannt. Die Richtung zählt Orte,
nicht Vögel (ein sitzender Schwarm = ein Ort). Die Mono-Volieren brauchen einen
Fallback.

Arbeitspakete: WP-C5-01–07.

**Inventur 2026-09-30 (500 Clips je Voliere):** dev_2 hat einen toten Kanal
(ILD 56 dB), eval_6 an Tag d8 ebenso. Alle 12 Stereo-Volieren sind Abstandspaare
mit ≈ 0,17 m Mikrofonabstand, keines ist koinzident. Anwendbar ist custom_5 auf
9 von 14 Ziel-Zeilen: `results/applicable.csv`, `results/geometry.csv`.

**Dev 2026-09-30 (WP-C5-03–05):** `directions.py` (Richtung je Ereignis),
`coherence.py` (MSC je Clip), `devtest.py` (dev-LOO, `predictions.csv`,
`results/params.json`). Die Richtungszahl bleibt klein (p99 ≤ 3) und greift nie
als Untergrenze. Die Flamingo-Kohärenz fällt mit N (0,35 bei 161 gegen 0,58 bei 52
Vögeln). Als Divisor des Referenzmerkmals senkt sie dev-LOO Flamingo von
18,25 auf 14,25, gemessen an nur zwei Stereo-Zeilen. Details in den WP-Dateien.
