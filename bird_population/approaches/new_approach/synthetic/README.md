# new_approach/synthetic · zweiter Durchlauf der quellengetrennten Volieren

Der erste Durchlauf (`../../archived/experiments/synthetic/`, Ergebnis dort im README) hat
die Tail-Statistik nicht bestätigt — aus drei gemessenen Gründen, die hier behoben
sind. Alles andere (Rohdaten, Schnipsel, Hintergründe, Mixer, Baseline-Lauf,
Auswertung) wird aus dem ersten Durchlauf importiert; `SYN_VARIANT=v2` legt die
Ausgaben daneben ab (`clips_v2/`, `aviaries_v2/`, `baseline_v2/`, `crnn_v2/`,
`crnn_ft_v2/` unter `data/synthetic_<split>/`).

| Befund aus Durchlauf 1 | Änderung |
|---|---|
| q (Rufwahrscheinlichkeit je Vogel) schwankte ×10 pro Tag — der Tail kann q nicht wegmitteln | q ist Artkonstante (`generator_v2.Q`); pro Tag variieren nur Aktivität *a* und Synchronie κ |
| Zähler sättigen bei 47 Rufen, Clips hatten bis 128 | n_max 100 für Chor/Trupp, Rufe je Clip gekappt und gezählt (`capped`) |
| Netz liefert auf fremdem Portal die halbe Skala | `finetune.py`: Anpassung je Portal auf 15 % der Aufnahmen, die den Volieren entzogen sind |

Ergebnisse: `results_v2/` (Zähler ohne Anpassung) und `results_v2_ft/` (mit) in
`../../archived/experiments/synthetic/`. Reihenfolge der Schritte im Protokoll
`data/synthetic_dev/logs/pipeline_v2.txt`.

## Ergebnis (2026-09-17)

| System | eval | eval +Anpassung | test | test +Anpassung |
|---|---:|---:|---:|---:|
| Baseline | 11,63 | 11,63 | 17,32 | 17,32 |
| Tail, vorregistriert | 15,50 | 12,48 | 21,41 | 17,03 |
| Tail, dev-gewählt | 13,53 | **8,30** | 19,77 | **12,41** |
| r1_r2-Regel | 12,63 | 12,88 | 18,03 | 18,15 |
| Yang OLS | 11,53 | 12,40 | 17,12 | 17,56 |

Kein Paarvergleich signifikant. **Die Portal-Anpassung ist der eine klare Gewinn**;
sie halbiert die Skalenverschiebung des Zählers. Für die sparse Arten schadet sie,
deren Anpassungssätze sind zu klein.

Der Tail verliert erneut — und `when_tail_wins.py` zeigt warum. Die Monte-Carlo über
den reinen Zählprozess (ohne Audio, ohne Netz) lokalisiert den Umschlagpunkt: der
obere Rand schlägt den Mittelwert erst, wenn sich Standorte um **mindestens Faktor 2**
darin unterscheiden, *wie oft* sie rufen. Der reale Korpus liegt bei 2,7 und dort
halbiert der Rand den Fehler (10,70 → 5,65). v2 liegt bei 1,14 bis 2,18, meist um 1,5,
weil die Aktivität pro **Tag** gezogen und über drei Tage weggemittelt wurde. Für 1,5
sagt die Monte-Carlo Mittelwert 4,46 gegen p99 5,38 voraus — genau das Gemessene.

Ein v3 müsste die Aktivität zur **Standort**-Eigenschaft machen, Kontrast 3 bis 5,
über alle Tage konstant. Dann erst wird die Hypothese überhaupt geprüft.

## v3 (2026-09-17): der Umschlagpunkt, bestätigt

Genau ein Parameter geändert: Aktivität ist **Standort**-Eigenschaft, Kontrast exakt
4,0, über alle drei Tage konstant, und den Beständen so zugeordnet, dass die
Korrelation mit der Bestandsgröße minimal wird (sonst wäre der Störfaktor teilweise
auf die gesuchte Größe abgebildet). Klipsätze und alle 21 Zähler unverändert
weiterverwendet, es unterscheidet sich also nichts außer dem Störfaktor selbst.

| System | eval v2 | eval v3 | test v2 | test v3 |
|---|---:|---:|---:|---:|
| Baseline | 11,63 | 16,20 | 17,32 | 22,15 |
| Tail vorregistriert (+Anpassung) | 12,48 | 13,25 | 17,03 | 17,56 |
| Tail dev-gewählt (+Anpassung) | 8,30 | 9,88 | 12,41 | 15,32 |
| r1_r2-Regel (+Anpassung) | 12,88 | **9,98** | 18,15 | **14,68** |

Als Verhältnis zur Baseline gelesen kippt die r1_r2-Regel von 1,11 und 1,05, also
schlechter, auf 0,62 und 0,66, also deutlich besser. Erstmals signifikante
Paarvergleiche der ganzen Serie: eval ohne Anpassung r1_r2 p = 0,046 und Yang OLS
p = 0,029; test mit Anpassung Tail p = 0,047 und r1_r2 p = 0,041.

Die Baseline selbst verschlechtert sich von 11,6 auf 16,2 und von 17,3 auf 22,1 —
der Aktivitätskontrast bestraft mittelwertartige Merkmale genau wie vorhergesagt.

**Offene Einschränkung:** die *vorregistrierte* Tiefe (p99 für Chor, obere 1 % für
sparse) gewinnt weiterhin nie signifikant. Der CV der Rate je Vogel ist bei **p90**
am kleinsten, in 11 von 20 Zeilen, und die dev-Auswahl greift unabhängig davon bei
5 von 7 Arten zu p90. p99 und obere 1 % liegen zu weit außen und erben das Rauschen
des Zählers bei hohen Zahlen.
