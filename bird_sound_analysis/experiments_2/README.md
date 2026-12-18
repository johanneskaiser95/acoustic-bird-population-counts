# experiments_2 · Nachprüfungen nach dem Text

**Warum:** Zwei Fragen aus der Durchsicht vom 2026-11-29 (Johannes).
Ob und wo sie in die Arbeit kommen (6.2.5, 6.2.9, 7.2 oder 7.3 Ausblick), entscheidet Johannes.

**Wo:**
- [check1_vocoder_fd/](check1_vocoder_fd/README.md): Ändert der Vocoder Fréchet Distance und Vielfalt, und hält die
  FD-Rangfolge der Generatoren (B2.4)?
- [check2_detection_literature/](check2_detection_literature/README.md): Erkennungsrate erzeugt / echt im Vergleich
  mit BirdDiff und Deng et al.

Beide Skripte lesen nur fertige Ausgaben des alten Repos (`bird_population/data_gen/work/det/perch/*.npz`,
`data_gen/results/**/detector.csv`). Dort wird nichts ausgeführt und nichts geschrieben.
