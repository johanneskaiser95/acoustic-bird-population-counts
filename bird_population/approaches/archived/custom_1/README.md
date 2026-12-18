# custom_1 — Zählen über Stimm-Identität

Statt Rufaktivität auf eine Vogelzahl zu kalibrieren (alle Einreichungen und
`new_approach/`), werden **unterscheidbare Stimmen** gezählt. Die dev-Volieren
dienen dabei nur als Test. Nichts wird auf 2–4 dev-Punkten gefittet, deshalb
muss auch nichts extrapoliert werden (`eval_aviary_4` = 11 Flamingos).

```
Clip ─ARIA-Vorfilter─▶ Rufsegmentierung (Kernband) ─▶ nur isolierte Rufe
      ─▶ Stufe 1: CallEncoder je Art ─▶ 192-d Stimm-Embedding
      ─▶ Stufe 2: SetCounter (Set Transformer)  ┐
                  Clustering (agglo / HDBSCAN /   ├─▶ N
                  Eigengap), 1 Parameter je Art   ┘
```

| Datei | Wo |
|---|---|
| `config.py` | Arten, Bänder, N-Bereich der Synthese |
| `model.py` | Multi-Band-Frontend, Deskriptoren, Encoder, AAM-Loss, SetCounter |
| `synth.py` | Pseudo-Individuen-Pools, Kanal-Augmentierung, synthetische Volieren |
| `cluster.py` | Zählung per Clustering |
| `train.py` | `encoder` (loggt `val_eer` + `ctrl_eer`, Kanal-Kontrolle WP-302; `--pool` = Regime-Filter aus custom_2, WP-802) / `counter` (Cache) |
| `reference_encoders.py` | Referenz-Encoder A–D (WP-301), Bewertung trainierter Checkpoints nach dem Go/No-Go-Protokoll (WP-303), Ablationen mit gepaartem Bootstrap (WP-307–309), Portal-Test auf iNat (WP-310), Pool-Regime (WP-802) → `results/eer_*.csv`, `ablation_*.csv`, `regime_encoder_eer.csv` |
| `sets.py` | feste synthetische Volieren als JSON (WP-401), Kalibrierung (402), Kurven, Aktivität, Abdeckung, Label-Rauschen (403–406) |
| `cache.py` | Embedding-Cache: jeder Ruf unter 64 festen Kanälen, dazu Zwei-Stimmen- und Nicht-Ziel-Fenster (WP-002) |
| `count.py` | Anwendung auf echte Volieren → `results/<art>/counts_dev.csv`, `--per-day`, `--sensitivity`, `--boot`; `--split eval` nur nach Freeze |
| `embed_viz.py`, `day_test.py` | reale Embeddings nach Tag (WP-311), Tages-Wilcoxon gegen die Referenz (WP-502) |
| `predictions.py` | `predictions.csv` im einheitlichen Format (nur Hadada) |
| `figures.py` | Abbildungen für die Arbeit → `results/figures/*.pdf` (WP-605; nach dem Freeze entstanden, s. WP-505) |
| `window_test.py`, `eval_seeds.py` | Nachprüfung: Schätzung vs. Fensterzahl mit Null-Modellen (WP-K-108, dev), alle Seeds auf eval (WP-K-109, post-hoc, Tag `k109_eval_seeds`) |
| `freeze.py` | Präregistrierung (SHA-256 von Code, Checkpoints, Methode) → `results/<art>/preregistration.json`; auch von anderen Ansätzen nutzbar (WP-003) |
| `tests/` | `pytest -q approaches/archived/custom_1/tests` (CPU, < 30 s) |
| `pools.py` | Portal-Daten: XC-Details/Flock-Flags (WP-102), Quelea-Pool (WP-105) |
| `labels.py` | synthetische Referenzlabels für den Segmentierer (WP-201) → `labels/` |
| `seg_eval.py` | Segmentierer-Gitter, Reinheit, Sichtprüfung, Domänenabgleich (WP-202/203/205) |

```
PY=/home/johannes/projects/birds_counting/.venv/bin/python
$PY train.py encoder --species hadada --seed 0 --out results/hadada/seed0
$PY reference_encoders.py trained results/hadada/seed0      # Go/No-Go-Zahlen, nicht encoder_log.csv
$PY sets.py make --species hadada && $PY sets.py embed --species hadada --runs results/hadada
$PY sets.py calibrate --species hadada && $PY cache.py build --species hadada
$PY train.py counter --species hadada --steps 5000 [--contam]
$PY sets.py report --species hadada && $PY count.py --species hadada --boot 200
$PY freeze.py --species hadada --method agglomerative && $PY count.py --species hadada --split eval --boot 200
```

## Entscheidungen, die nicht aus dem Code ablesbar sind

- **Pseudo-Individuum = Xeno-Canto-Aufnahme.** Echte Individuen-Labels gibt es
  nirgends. Das ist ein Proxy mit Rauschen in beide Richtungen: In einer
  Flock-Aufnahme stecken mehrere Vögel, und ein Vogel kann in mehreren
  Aufnahmen vorkommen.
- **Kanal pro Ruf (Encoder) vs. pro Menge (Zähler).** Ohne das lernt der
  Encoder das Mikrofon statt den Vogel (Stowell et al. 2019: Individuen-IDs
  generalisieren schlecht über Aufnahmebedingungen). In der echten Voliere
  teilen alle Vögel einen Kanal, also tut es die synthetische Voliere auch.
  Dazu kommt Per-Band-CMN im Frontend.
- **Rufe pro Individuum unabhängig von N.** Sonst lernt der Zähler wieder die
  Aktivität. Aus demselben Grund ist PMA-Pooling größeninvariant.
- **Amplitude ist kein Merkmal.** Sie misst den Abstand zum Mikrofon. Die
  Deskriptoren sind Peak-Frequenz, Zentroid, Bandbreite, FM-Steigung und Dauer.
- **Nur isolierte Rufe.** Ein Fenster mit zwei Stimmen hat keine Identität.
  Segmentierer je Art in `count.SEG` (WP-202/203, synthetische Labels): Ibis in
  0,5–4 kHz statt im Kernband, Fenster = Ereignis ± 0,1 s. Ausbeute
  (`results/yield.csv`): ≈ 0,47 isolierte Rufe pro Ibis-Clip (118–159 je
  dev-Voliere), ≈ 1,1 pro Flamingo-Clip. Nur etwa die Hälfte (Flamingo) bzw.
  ein Drittel (Ibis) davon sind Ein-Stimmen-Fenster; Überlagerungen und
  Fremdrufe trennt ein Energie-Segmentierer nicht.
- **SpecAugment nur in der Zeit.** Frequenzmasken würden genau die
  Tonhöhenmerkmale löschen.
- **Stufe 2 sieht geschnittene Fenster.** Synthetische Mengen und Cache werden wie
  `count.py` geschnitten (Ruf ± 0,1 s), der Encoder wurde ungeschnitten trainiert und
  bleibt so. Kalibriert wird dort, wo gezählt wird.
- **Rufe ohne Zurücklegen** (`synth.draw_calls`): Duplikate clustern trivial. Dafür
  deckelt der Pool die Rufe je Individuum (Median 4,5).

## Risiken (vor dem ersten Lauf)

- **Label-Proxy und Kanal-Shortcut**, siehe oben. Messbar an der Val-EER
  nach Kanal-Augmentierung. Liegt sie nahe 0,5, gibt es kein Signal.
- **Skala.** Stimmenzählung per Clustering ist für wenige Quellen belegt
  (CountNet, Stöter et al. 2019: bis etwa 10 Sprecher). Plausibel für Ibis
  (4–6) und `eval_aviary_4` (11), unplausibel für 50–195 Flamingos. Dort
  sind eher eine Untergrenze und das Embedding als Zusatzfeature zu erwarten.
- **Quelea**: Pool gebaut (WP-105), aber nur 36 Train- / 3 Val-Pseudo-Individuen
  und 58 % Schwarmaufnahmen → keine Zählung.
- **Eval-Ibis ruft selten.** `eval_aviary_6`/`_7` liefern bei conf ≥ 0,3 rund
  105/148 erkannte Clips und je etwa 40 isolierte Rufe für 4 Vögel; eine
  Zählung je Tag ist damit ausgeschlossen (WP-204).
- Hadada-Pool: 126 Train- und 22 Val-Pseudo-Individuen (Split nach Aufnehmer,
  WP-103), Median 4 Rufe pro Aufnahme. Das ist dünn für metrisches Lernen.
  Flamingo: 297 / 52.

## Ergebnis Stufe 2 (Hadada, explorativ — Tor 1 grenzwertig)

Nur Hadada (Flamingo No-Go). Eingefroren 2026-09-30 09:30 (`results/hadada/preregistration.json`):
agglomeratives Clustering, Schwelle 0,6 aus synthetischen Val-Mengen, gewählt nach einer vorab
eingetragenen Regel (WP-505).

- **Eval einmal:** eval_6 = 2, eval_7 = 4 (wahr 4 / 4) → Ibis-MAE 1,00, Referenz 0,50.
  **dev:** 10 / 6 statt 6 / 4 (MAE 3,0; Referenz 0,0), Rangfolge richtig. Encoder-Seeds 0/2: MAE 7,5 / 7,0.
- Die Risiken sind eingetreten:
  - **Kanal/Schnitt:** Auf den geschnittenen Fenstern, die gezählt werden, liegt der Encoder bei
    Val-EER 0,342 / ctrl 0,383. Das ist MFCC-Niveau, Tor 1 wäre dort verfehlt.
  - **Aktivität:** Die Schätzung wächst mit der Fensterzahl (agglomerativ ρ 0,52, Set-Zähler 0,72,
    WP-404). Pro dev-Tag (31–79 Fenster) liegt sie bei 2–8, auf der ganzen Voliere (118–159) bei 6–10.
    Eval liefert nur ≈ 40 Fenster, dort fällt die Schätzung klein aus.
  - **Synthese ≠ real:** 4,5 Rufe je Individuum statt 26–30; auf den synthetischen Mengen schlägt der
    naive Aktivitätsschätzer (MAE 1,66) alle Identitätsverfahren (agglomerativ 2,07, Set-Zähler 2,34).
  - **Unreine Fenster** (26 % rein): agglomerativ verschiebt sich nur um −0,5, HDBSCAN um +4,4; der
    darauf trainierte Zähler lernt nichts (konstant ≈ 5,3).
- Encoder nur aus Einzelvogel-Aufnahmen (WP-802): Val-EER 0,317 statt 0,291, ctrl unverändert ≈ 0,40.
  Der Kanal-Anteil hängt nicht am Flock-Anteil des Pools; der Default-Pool bleibt „alle“.
- Eigengap ist entartet (immer 1), HDBSCAN überzählt stark. Die t-SNE-Karte realer Rufe zeigt weder
  Tages- noch Stimm-Gruppen (WP-311).
- Einordnung: Eval 1,00 ist kein Beleg für Stimmenzählung. Die Schwelle ist auf kleine synthetische
  Mengen kalibriert, und ≈ 40 Fenster ergeben wenige Cluster; dieselbe Methode zählt dev mit 3–4× so
  vielen Fenstern zu hoch. Die Nähe zu 4 folgt aus der Fensterzahl, nicht aus getrennten Stimmen.

### Nachprüfung (WP-K-108–110)

Präregistriert, nur dev (`results/hadada/window_test.csv`, `window_test.pdf`): **Stimmensignal nicht belegt.**
Der eingefrorene Encoder zählt bei 40 Fenstern im Median 6 / 4 (richtig), bei allen Fenstern 10 / 6. Es gibt also kein
Plateau (K1 ✗), und alle sechs Seeds wachsen weiter. Die Rangfolge dev_2 > dev_4 hält in 87 % der Ziehungen (K2 ✓);
kein Null-Modell ordnet richtig. MFCC trifft dev_2 aber genauer (|Fehler| 1,06 vs. 2,02; K3 ✗). Post-hoc auf eval
(`results/hadada/eval_seeds.csv`): 6 Seeds 0,75 ± 0,27, Null-Modelle 2,5–9,5, Referenz 0,50. Die trainierten Embeddings
enthalten bei fester Fensterzahl also mehr als die Null-Modelle. Gezählt wird trotzdem, was die Fensterzahl zulässt, nicht
die Zahl der Stimmen. Die Erweiterung auf weitere Arten (WP-K-110) entfällt.

## Abgrenzung zum Embedding-Negativergebnis (WP-603)

Im Schwester-Repo (`birds_counting`, US-016, `baseline/notes/embedding_pop_estimator_failed.md`)
scheiterte ein Ridge auf dem über alle Positiv-Segmente gemittelten 1536-d-PERCH-Embedding je
(Voliere, Art): dev-LOO-MAE 42,07 gegen 10,38 der Baseline, Ordnung invertiert (161 → 21, 52 → 86).
Dort ist das Embedding ein Art-Embedding (auf Artunterscheidung trainiert), gemittelt über 5-s-Segmente,
und die Zahl entsteht durch Regression auf 8 (Voliere, Art)-Punkten. Hier ist es ein Ruf-Embedding
(≈ 1 s, nur isolierte Rufe), trainiert auf Individuen-Unterscheidung, und gezählt wird die Zahl
verschiedener Stimmen im Embedding-Raum, ohne Kalibrierung auf dev-Bestände. Der Mittelwert eines
Art-Embeddings kann N nicht tragen; eine Menge von Stimm-Embeddings könnte es. Gemeinsam bleibt das
Repräsentationsrisiko: Tor 1 zeigt, dass auch der Stimm-Encoder die Aufnahmeumgebung mitlernt
(Hadada ctrl_eer 0,375 < 0,40), also ebenfalls das Falsche kodiert — nur an anderer Stelle.

Arbeitspakete: [workpackages/](../../workpackages/)
