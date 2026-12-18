# Rang 2 · Leon, Frery, Colonna (UFAM / VUW) — fCWR × stochastisches Bandverhältnis

Quelle: [Report](../../arbeiten/literature/biodcase_2026/r2_LeonRojas_task6_technical_report.pdf),
Code: [github.com/Yunevda/biodcase2026-population-estimation](https://github.com/Yunevda/biodcase2026-population-estimation)
(Kalibrierdateien und Upstream-README in `upstream/`). Jury Award der Challenge.

## Lauf

```bash
./estoc_banda.py dev_aviary_2 dev_aviary_4 dev_aviary_5 dev_aviary_6 eval_aviary_4 eval_aviary_8   # CPU, ~10 min
./reproduce.py                                                                                   # Kalibrierung + Eval
```

Ergebnisse: `results_dev.txt`, `results.json`, `eval_predictions.csv`; Rohwerte je Clip in `clips/`.

## Warum es so aussieht

**`estoc_banda.py` ist eine wörtliche Portierung, kein Nachbau.** Der Report
nennt Band, Operatoren und Formel, aber nicht die STFT-Parameter — das Notebook
der Autoren schon: `maad.sound.spectrogram(nperseg=1024)` bei nativen 48 kHz,
dann **dB-Umrechnung vor den Openings**, und die „Energie" ist die Summe der
quadrierten dB-Werte. Wer das linear rechnet (wie das Nachbarprojekt), bekommt
andere Zahlen. So wie hier reproduzieren alle sechs Volieren-Mittelwerte die
publizierten auf sechs Nachkommastellen.

**Zwei Kalibrierungen nebeneinander.** `upstream` nimmt die fCWR-Werte aus der
`stage2_features.csv` der Autoren und muss r = 0,9978, a = 2,0342, b = −21,5946,
LOO 4,50 (S3) / 6,25 (S2) exakt zurückgeben — Prüfung, dass die Rechnung stimmt.
`local` nimmt unsere eigenen fCWR aus [../baseline/](../baseline/). Die Differenz
zwischen beiden ist der Detektor: Leons ARIA-Lauf liefert ~20 % höhere fCWR als
unserer, und das Produkt-Feature reagiert darauf empfindlich.

**S2 ist `curve_fit` im linearen Raum**, nicht log-linear — nur so kommen die
publizierten 0,6231 · x^1,2364 heraus.

**Zwei Detektorläufe für Eval.** Der Standardlauf aus [../baseline/](../baseline/)
(keine Whitelist, min-confidence 0,05) und `detect_leon_settings.py` mit den
Einstellungen des Upstream-READMEs (67-Arten-Whitelist — davon nur 39 im
ZooCustom-Labelsatz —, min-confidence 0,3). Letzterer liefert Eval-fCWR nahe an
Leons (1087 / 3071 gegen 1235 / 3216); mit seinen Koeffizienten ergibt das
13 / 148 → Flamingo-MAE 24,5, das Leaderboard sagt 23,5. **Die Einreichung ist
damit reproduziert.** Die „418" in Tabelle 6 des Reports ist ein Tippfehler für 18.

## Befund: das Ergebnis hängt an einem Detektor-Mismatch

`detect_leon_settings.py dev` fährt dieselben Einstellungen über die vier
dev-Volieren. Dann stammen Kalibrierung und Eval-Features erstmals aus *einem*
Detektor — und das Bild kippt:

| Kalibrierung (dev) | Eval-Detektor | r (Produkt) | LOO S3 | Eval Flamingo-MAE |
|---|---|---:|---:|---:|
| Leons Werte | Leons Einstellungen | 0,9978 | 4,50 | **24,5** (Einreichung) |
| unser Standardlauf | unser Standardlauf | 0,9873 | 11,25 | 60,5 |
| unser Standardlauf | Leons Einstellungen | 0,9873 | 11,25 | 6,5 — Glückstreffer aus zwei Detektoren |
| Leons Einstellungen | Leons Einstellungen | 0,9701 | 26,75 | **43,0** — die konsistente Zahl |

Whitelist und Schwelle 0,3 heben die dev-fCWR um ~40 % (2.218–3.941 statt
1.517–2.770), die Eval-fCWR aber nicht im gleichen Maß. Leons dev-Features
stammen aus einem älteren Lauf (`source_csv_keys = aviary_2`, andere
`coverage_hours`); ihr Verhältnis zu seinen Eval-Features ist nicht mit einer
einheitlichen Konfiguration reproduzierbar. Das Feature selbst ist sauber
(bitgenau, r = 0,73 allein); seine Stärke im Produkt kommt aus dem fCWR-Faktor,
und der ist eine Eigenschaft des jeweiligen Detektorlaufs.
