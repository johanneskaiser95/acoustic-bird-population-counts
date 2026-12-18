# custom_7 — Kurvenform aus Simulation, Skala aus dev

Alle Einreichungen fitten die Abbildung Merkmal → N auf 2–4 dev-Punkten, meist
linear. Außerhalb von 52–161 extrapolieren sie deshalb falsch:
`eval_aviary_4` (11) und `eval_aviary_8` (195) tragen fast den ganzen Fehler.

custom_7 trennt **Form** und **Skala**:

- Die **Form** der Kurve (Sättigung, Krümmung, Achsenabschnitt) kommt aus
  synthetischen Volieren mit bekanntem N über 1–250 (Generator v3,
  Aktivitätskontrast).
- Die **Skala** (ein Parameter) kommt aus dev.
- Dazu kommen **Vorhersageintervalle** aus einem Tages-Bootstrap mit
  Parameterunsicherheit, und die Abdeckung wird geprüft.

**Einzigartig:** Kein anderer Ansatz modelliert die Kurvenform unabhängig von
den dev-Punkten, und keiner gibt Unsicherheit an. Der Ansatz ist zu jedem
Merkmal kombinierbar (fCWR, CRNN-p99, custom_6).

**Risiken:** Die Form transferiert nur, wenn das Merkmal auf synthetischen und
echten Volieren gleich entsteht. Die Lücke zwischen Synthese und Realität
(siehe v1–v3) ist genau hier die Frage.

Arbeitspakete: WP-C7-01–07.

## Wo was liegt

| Datei | WP |
|---|---|
| `curves.py` — Kurvenfamilie + Auswahlregel, eingefroren (`results/curves/`) | C7-01 |
| `features.py` — ein Code-Pfad für synthetische und echte Merkmale | C7-02 |
| `shape.py` — Form auf XC, Stabilität auf iNat/Obs | C7-03 |
| `devtest.py` — dev-LOO, Ränder, `predictions.csv` | C7-04 |
| `uncertainty.py` — Intervalle und Abdeckung | C7-05 |

Ergebnisse und Zahlen: `workpackages/done/WP-C7-0*.md`.
