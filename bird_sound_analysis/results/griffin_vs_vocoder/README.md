# WP-GV-01 · Griffin-Lim gegen Vocoder für die Zwillinge des Zählers

**Warum:** Alle Zähler in 6.6 sind auf Zwillingen trainiert, die mit Griffin-Lim gerendert wurden (6.6.1). Offen ist,
ob ein neuronaler Vocoder den Bestandsfehler senkt. Die Frage ist post hoc entstanden (Johannes, 2026-11-25). Vorab
festgelegt sind nur Lauf, Kontraste und Regel, siehe [prereg_vocoder.json](prereg_vocoder.json) und den Hash daneben.
Ob das Ergebnis in die Arbeit kommt, entscheidet Johannes, nachdem er es gesehen hat.

**Vorwissen, das die Erwartung dämpft:**
- WP-F-01 (Copy Synthesis): Vocos rekonstruiert schlechter als Griffin-Lim (SC 0,58 gegen 0,28, FD 0,62 gegen 0,13),
  BigVGAN-FT etwa gleich gut.
- WP-F-04: Zähler auf BigVGAN-FT-Rufen sind auf Clip-Ebene nicht durchgehend besser (3 besser, 1 schlechter,
  8 uneinheitlich von 12).

**Wo:**
- `scripts/gvv.py`: alle Schritte. `scripts/make_tasks.py`: 121 Scheduler-Tasks.
  - 40 Zähler rechnen auf dem PC, 50 auf dem Cluster.
  - Inferenz läuft auf dem PC, weil das Korpus dort liegt.
- `results/`: Gates (`twins_check.csv`), Clip-Prüfungen (`build_*.json`) und die Auswertung
  (`runs.csv`, `contrasts.csv`, `findings.csv`).
- `listening/`: 8 Rufe in jeder Fassung, Wellenform und Spektrogrammblatt.
- `data/` ist gitignored, ~20 GB: Spektrogramme, Zwillinge, Clip-Sets, Zähler und Clip-Zählungen.
- Das alte Repo sieht diesen Ordner als `bird_population/data/mix/griffin_vs_vocoder` (Link). Nur so funktionieren
  dieselben relativen Pfade auf dem Cluster. Der alte Code wird importiert, alle Ausgaben landen hier.

## Ergebnis (2026-11-25, 121 Tasks, keiner gescheitert)

Auswertung in `results/findings.csv` und `results/contrasts.csv`, Referenzzelle, 10 gepaarte Zähler je Vergleich.
Abweichung vom Lauf: Die erste Auswertung brach an meiner eigenen Referenzprüfung ab (gerundet 16,42 gegen 16,43);
korrigiert in `gvv.py score` und neu gerechnet. Regel und Kontraste sind unverändert.

- **Kontrolle K1:** Dieselben Griffin-Lim-Zwillinge, bitgleich nach G1, neu trainiert, ergeben nach der Regel den
  Befund „a“: −1,10 / −1,70, je 6 von 10 Zählern. Allein durch erneutes Training erfüllt die Regel also schon
  einen Befund. Kleinere Unterschiede als dieser sind nicht deutbar.
- **P1 Vocos gegen Griffin-Lim (Seed 0): kein Befund.** dev +2,40, eval −1,75. Bei Generator-Seed 1 ist Vocos
  auf beiden Splits schlechter, „b“ mit eval +7,10. Nicht wiederholt (none / b / none).
- **S1 BigVGAN-FT gegen Griffin-Lim:** „a“ bei Seed 0 (−3,60 / −2,40) und Seed 2 (−1,80 / −3,60), „none“ bei
  Seed 1. Nicht wiederholt. Alle Intervalle enthalten die Null, und die Größe liegt nahe an K1.
- **Variante B:** Beide Vocoder sind nach der Regel „a“. BigVGAN-FT dev −5,72 [−8,13; −3,32] bei 10 von 10
  Zählern, eval −2,80 mit einem Intervall, das die Null enthält.
- **Gegen echte Rufe:** P2 Vocos „none“. S2 BigVGAN-FT „a“, dev −8,43 [−11,85; −5,00], eval −2,15 [−13,22; 8,92].
