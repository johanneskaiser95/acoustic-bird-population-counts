# custom_2 — Schwarm und Einzelvogel getrennt behandeln

Der Datensatz wird in zwei Regime geteilt, und jedes Regime bekommt den
Schätzer, der dort funktionieren kann:

- **Einzel** (höchstens eine Zielstimme): Identitätszählung aus
  [custom_1](../custom_1/) und Baseline-Merkmale nur auf diesen Clips.
- **Schwarm/Chor** (mehrere überlappende Stimmen): CRNN-Tail aus
  [new_approach](../new_approach/) und fCWR nur auf diesen Clips.

Danach werden beide Schätzungen nach einer Regel kombiniert, die vorab
festgelegt wird (WP-809). Verglichen wird gegen „keine Aufteilung“, jeweils mit
und ohne Baseline (WP-810).

Die Aufteilung greift an zwei Stellen:

| Ebene | Was geteilt wird | Signal |
|---|---|---|
| Trainingsmaterial | XC-Aufnahmen: single / small / flock | `type`/`rmk` der XC-Datensätze, akustische Überlappung |
| Reale Volieren | Clips: Einzel / Chor | CRNN-Zählung pro Clip, Ereignis-Überlappung, ARIA-Konfidenz |

## Ist die Trennung möglich? (Stand 2026-09-30)

- **XC:** Laut Text sind 15 % der Flamingo-, 14 % der Hadada- und 58 % der
  Quelea-Pool-Aufnahmen Schwarm- oder Paaraufnahmen (`flock.py`). Eine
  Schwarmgröße nennen nur 19 Flamingo-Aufnahmen (2–500). Das reicht als
  Prüfsatz (WP-804), nicht als Trainingslabel.
- **Reale Clips:** Der Anteil Flamingo-Clips mit einer CRNN-Zählung ≥ 2 beträgt
  3 % (11 Vögel) · 8–9 % (52) · 23 % (161) · 39 % (107) · 49 % (195). Die
  Regime sind also trennbar. Der Anteil folgt N aber nicht monoton
  (dev_2 > dev_4), er trägt also auch Aktivität. Das ist das Hauptrisiko: Die
  Aufteilung kann den Aktivitäts-Confound wieder hereinholen (WP-806).

**Nachtrag (WP-102/801/804/805):** Das akustische Überlappungs-Kriterium auf
XC-Aufnahmen ist invertiert (κ gegen Text ≤ 0; im dichten Chor sieht der
Segmentierer kaum Ereignisse). Laut Spektrogramm-Sichtung zeigen 18 von 20
Flamingo- und 14 von 20 Hadada-Pool-Aufnahmen mehr als eine Stimme — der
Text-Flag unterschätzt das stark. Auf realen Clips trennt nur die CRNN-Zählung
(balanced accuracy 0,65 Flamingo / 0,69 Hadada auf synthetischen Labels),
Ereignis-Überlappung liegt bei Zufall. Details in den WP-Dateien.

| Datei | Wo |
|---|---|
| `flock.py` | XC-Text-Flag, akustisches Kriterium, Klassen single/small/flock, Spektrogramm-Sichtung → `xc_details.csv`, `results/flock_*.csv`, `results/regime_check/` |
| `pools.py` | Pool-Varianten als Filter über `custom_1.synth.Pool` → `results/pool_variants.csv` |
| `stated_n.py` | Externer Prüfsatz XC mit Größenangabe (WP-804) → `results/xc_stated_n*.csv` |
| `regime.py` | Einzel/Chor je realem Clip und Anteile je Tag (WP-805/806) → `results/regime/`, `results/regime_*.csv` |
| `subsets.py` | Baseline-`feature_builder.py` unverändert auf Einzel-/Chor-Teilmengen (WP-807, WP-811) → `results/regime_baseline/`, `results/regime_synthetic/` |
| `combine.py` | Tail je Teilmenge, eingefrorene Kombinationskandidaten, synthetische Prüfung, Eval, Vergleichsmatrix (WP-808–811) → `results/regime_*.csv`, `predictions.csv` |
| `crnn_chorus.py` | Schwarmaufnahmen als Chor-Schicht (Label 0) im CRNN-Training, dev-Vergleich gegen das unveränderte Rezept (WP-803) → `results/flamingo/crnn_chorus_material/`, `data/synthetic_flamingo_chorus/` |
| `arbeiten/thesis/abbildungen/drawio/scripts/diagram_custom_2.py` | Blockschaltbild aus den Ergebnisdateien (WP-708) → `arbeiten/thesis/abbildungen/drawio/approaches/custom_2_BlockDiagrams.drawio` |

**Ergebnis dev (WP-807–811):** Die Aufteilung schadet beim Flamingo (dev-LOO 31,25 gegen
Referenz 18,25) und bei Quelea (23,0 gegen 0,5), beim Ibis gleichauf (0,0). Auf synthetischen
Volieren hilft sie auch mit wahrem Regime nicht; der Klassifikator kostet dort Flamingo weitere
6,7–8,3 Tiere. Kandidaten und Regel sind vorab eingefroren (`results/regime_rules/`).

**Eval (WP-810, einmal nach dem Re-Freeze mit Eval-Pfad):** gewählte Kombination 32,50 über 6 Zeilen
(Flamingo 83,0 · Quelea 11,5 · Ibis 3,0) gegen Referenz 6,33; Ibis je Tag 2,62 gegen 0,94, auf 16 von 16 Tagen
schlechter (Wilcoxon p 0,0003). Kein Kandidat und keine Teilmenge schlägt die ungeteilte Referenz.
Vergleichsmatrix: `results/regime_comparison.csv` / `.tex`.

**Chor-Material (WP-803, nur dev):** Schwarmaufnahmen als zusätzliche Hintergrundschicht mit Label 0 ändern die
Flamingo-dev-LOO nicht nachweisbar (Seed-Median 19,25 gegen 18,25; Seeds 18,25 ± 6,31 gegen 19,58 ± 6,24). Die Decke
bei ≈ 46 Rufen/Clip bleibt. Die Schicht dreht aber die μ-Inversion dev_2/dev_4 um, und zwar zu weit.

custom_1 bleibt unverändert. custom_2 importiert dessen Module und filtert nur.

Arbeitspakete: WP-102, WP-708, WP-801–811 in [workpackages/](../../workpackages/).
