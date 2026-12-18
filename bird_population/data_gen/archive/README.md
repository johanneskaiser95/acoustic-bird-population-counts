# data_gen · Text-to-Bird-Call und Separate-then-count

Zwei Paper, zwei Fragen. Das WING-Paper (Leung et al., SPECOM 2025, synthetische dysarthrische Sprache für ASR) fragt,
ob ein Modell mit rein synthetischen Daten so gut lernt wie mit echten. Hier ist das ein Generator für Vogelrufe,
aufgebaut wie ein TTS-System, und die Frage, ob seine Rufe die Zähler dieses Projekts tragen. Das Separations-Paper
(`PDF.js viewer.pdf`, Wang et al., mixture-constrained max pooling) liefert die Idee, jeden Clip vor dem Zählen in
Quellen zu trennen. Der Versuch steht in `separation/`, die Weiterführung über alle Ansätze in `../approaches/mix/`.

Code und kleine Ergebnisse liegen hier, alles Große in `data/data_gen/` (gitignored). Diagramme:
`arbeiten/thesis/abbildungen/drawio/approaches/data_gen_BlockDiagrams.drawio` (10 Seiten).

## Aufbau

| Stufe | Skript | Ausgabe |
|---|---|---|
| Rufe vorbereiten: 8 Arten aus Xeno-Canto, Split nach Aufnahme, Stimme, 6 Ruftypen je Art (k-means) | `prepare.py` | `snippets.parquet`, `waves.npy` |
| Generator trainieren: U-Net auf Log-Spektrogrammen, einmal als Diffusion, einmal als Flow-Matching | `train.py ddpm\|cfm` | `models/<kind>/ema.pt` |
| Rufe erzeugen je Version, gepaart mit echten Bedingungen | `generate.py test\|train` | `gen/<set>/<version>/` |
| Text → Szene mit Labels | `text.py "<prompt>"` | `text/<slug>.wav/.csv` |
| Erkennt ARIA die Rufe? | `detect.py build\|aria\|score` | `results/detector.csv` |
| Vielfalt und Abstand zu echt (PERCH) | `metrics.py embed\|score` | `results/metrics.csv` |
| Zähler auf synthetischen Rufen trainiert, auf echten getestet | `downstream.py` | `results/downstream.csv` |
| Welche Metrik sagt den Zähler voraus? | `correlate.py` | `results/correlation.csv` |
| Szenen: Individuen, Rufbank, Bouts, Komponist, Prüfung (WP-S) | `scene/individuals.py`, `callbank.py`, `sequence.py`, `compose.py <config>`, `check.py` | `scenes/<name>/`, `results/{individuals_variance,callbank_check,sequence_check,scene_check}.csv` |
| Szenen kalibrieren und Challenge-Sätze (WP-S-07/08/10/11) | `scene/flocknoise.py`, `calibrate.py`, `calibrate_joint.py search\|tail\|loo\|beta`, `challenge.py` (`CHALLENGE_TAG=v2\|v3\|v4\|v5\|v5mix`; v5: WP-A-02, in `approaches/ablation/synthetic/`) | `results/calibration*.csv`, `results/challenge*.{csv,json}`, `scene/configs/calibrated*.yaml` |
| Separate-then-count (erster Versuch) | `separation/mixit.py`, `separation/sepcount.py` | `results/sepcount.csv` |

`PY=/home/johannes/projects/birds_counting/.venv/bin/python`; torch braucht `CUDA_VISIBLE_DEVICES=0`, TensorFlow (ARIA,
PERCH, MixIT) den `LD_LIBRARY_PATH` aus `approaches/baseline/scripts/setup_cuda_env.sh` (siehe `workpackages/README.md`).

## Versionen

| Version | Was | Rolle im WING-Vergleich |
|---|---|---|
| `real` | der echte Ruf | Referenzdaten |
| `copy_gl` | echter Ruf → Betrag → Griffin-Lim | misst, was der Vocoder kostet |
| `pca` | je Ruftyp Mittel + 12 Hauptkomponenten, Gauß gezogen | klassische statistisch-parametrische Synthese |
| `ddpm_gX` | Diffusion, Guidance X ∈ {1, 2, 4} | Grad-TTS |
| `cfm_gX` | Flow-Matching, Guidance X | Matcha-TTS |
| `cfm_ref_gX[iY]`, `cfm_refclone_gX` | Flow-Matching mit Referenz-Encoder (`reference.py`, WP-S-09): Individuum = gezogener Vektor oder Stimm-Klon einer Aufnahme, Y = Guidance auf das Individuum | Zero-Shot-TTS |

Bedingung = Art, Ruftyp, Dauer, Stimme (Peak-Frequenz, Bandbreite). Das entspricht Text und Sprecher bei TTS.
Griffin-Lim ersetzt den Neural-Vocoder, weil Sprach-Vocoder auf Stimmen unter 8 kHz trainiert sind.

## Ergebnisse

**ARIA-Erkennung** (Konfidenz ≥ 0,3, Ruf auf Volierenhintergrund, XC-Test / iNat-Test; `results/detector.csv`):

| Art | real | copy_gl | pca | bester gelernter |
|---|---|---|---|---|
| Flamingo | 0,41 / 0,37 | 0,41 / 0,36 | 0,22 / 0,18 | cfm_g4 0,50 / 0,54 |
| Hadada | 0,56 / 0,46 | 0,57 / 0,48 | 0,01 / 0,01 | cfm_g2 0,64 / 0,55 |
| Quelea | 0,35 | 0,36 | 0,09 | cfm_g1 0,19 |

**Vielfalt und Abstand** (`results/metrics.csv`): Mehr Guidance hebt die Erkennung und senkt die Vielfalt (cfm, Flamingo 0,87 → 0,77;
Quelea 0,95 → 0,64). Die besser erkannten Rufe sind typischer, nicht echter. `ddpm_g4` kippt in Artefakte (Vielfalt > 1,
doppelter FD). Bei der Quelea ist der Abstand zu echt am größten (FD 6–11 gegen 2–4).

**Downstream: reicht rein synthetisch?** (`results/downstream.csv`) Der CRNN-Zähler der Referenz wird auf Clips mit 0–30 Rufen
(Hadada 0–8) trainiert, gebaut aus der jeweiligen Rufquelle, und auf Clips aus echten, zurückgehaltenen Rufen getestet. Clip-MAE,
Mittel ± SD über 3 Seeds, XC-Test / iNat-Test:

| Quelle | Flamingo | Hadada | Quelea |
|---|---|---|---|
| real | 3,54 ± 0,21 / 5,81 | 0,94 ± 0,01 / 1,10 | 3,56 ± 0,61 |
| cfm_g2 | 4,62 ± 0,36 / 6,62 | 1,05 ± 0,07 / 1,18 | 3,06 ± 0,13 |
| real + cfm_g2 (1:1, gleiches Volumen) | 3,77 ± 0,06 / 5,76 | 0,99 ± 0,04 / 1,11 | 3,18 ± 0,08 |
| pca | 12,00 / 13,68 | 3,72 / 3,55 | 7,99 |

Rein synthetisch ist beim Flamingo schlechter (der Zähler zählt zu wenig, Verhältnis 0,78), beim Hadada fast gleich, bei der Quelea
nicht schlechter. Und das, obwohl ARIA die generierten Quelea-Rufe kaum erkennt. Mischen hilft nirgends deutlich, verringert
aber die Seed-Streuung. Flow-Matching schlägt Diffusion bei allen Arten, Griffin-Lim kostet auch dem Zähler nichts. Ob sich der
Volieren-MAE ändert, beantwortet WP-G-10 (`approaches/mix/synthaug_new/`): ½ generierte Rufe im Training der Referenz-Zähler
sind beim Flamingo leicht besser und stabiler als das neu trainierte Original, nur generierte deutlich schlechter.

**Welche Metrik sagt den Zähler voraus?** (`results/correlation.csv`) Wie im WING-Paper sagt die Distanz der
Arterkennungs-Posteriors (`post_js`, PERCH, Gegenstück zur PPG-Distanz) den Zählfehler voraus: ρ 0,68, p 0,0001 über 35 Punkte,
ohne pca noch 0,52. Die Spektrogramm-Distanz (Gegenstück zu MCD) tut es nicht (0,16), die ARIA-Erkennungsrate auch nicht (−0,25).
Leichter erkennbare, typischere Rufe helfen dem Zähler also nicht. Zwischen guten Generatoren (cfm g1/g2/g4) wählt keine
Metrik zuverlässig, die Unterschiede liegen im Seed-Rauschen.

**Separate-then-count** (`results/sepcount.csv`, eingefroren und mit Kontrollen in `../approaches/mix/new_approach_new/`):
- Flamingo: ohne Wirkung. MixIT verliert die Rufe, die Kanäle zählen zusammen 2–11 % der Mischung.
- Quelea: Der CRNN-Tail verbessert sich auf dev von 93 auf 3,5 (Summe der Kanäle, τ = 4), bleibt aber hinter der Baseline-CWR (0,5).
- Ibis: identisch zur Referenz.
- Damit ändert sich an der Referenz nichts.

**Szenen** (`scene/`, zweistufig): Stufe 1 erzeugt die Rufe jedes Individuums einmal und seed-fest (`callbank.py`). Stufe 2 setzt sie per
YAML-Config zu einer Voliere im Korpus-Format zusammen (`compose.py`): Bouts, Chor-Ereignisse, gebündelte Episoden, Pegel, Hintergrund, und
liefert die Wahrheit je Ruf und je Clip.
- Die Bout-Rate je Tier fällt mit der Bestandsgröße (Flamingo 7–8 → 3 Bouts/h). Unabhängig rufende Tiere treffen keine echte Voliere,
  Synchronie ist nötig (`sequence.py`).
- Die Demo auf dem Plan von dev_aviary_5 trifft dessen Bout-Zahl und Pausen (KS 0,07–0,10). Nach 2 Kalibrierschritten passt das Verhältnis
  CRNN/wahr (1,2). Was fehlt, ist eine Schicht Schwarmgeräusch, auf die ARIA in der echten Voliere anspringt (54 % positiv bei CRNN-Median 0,15).
- Eine gelernte Einbettung je Aufnahme macht die Tiere nicht unterscheidbarer (WP-S-02, negativ).
- Kalibrierung (WP-S-08, `scene/calibrate.py`): Der Volierenklang ist vor allem Schwarmgeräusch. Mit einer echten Textur-Schicht
  (`scene/flocknoise.py textures`) halbiert sich der Abstand zur echten Voliere; der damit erzeugte Challenge-Satz v2 trägt kaum Bestandsinformation. Ein Referenz-Encoder auf PERCH-Embeddings
  anderer Rufe derselben Aufnahme trägt Identität und bewegt die Ausgabe, schließt die Lücke aber nur zu einem Teil (Hadada 1,21–1,33
  gegen echt 1,58; WP-S-09). Standard bleibt `cfm_g2`, für Identitätsversuche `cfm_ref_g2i2`.
- Gemeinsame Kalibrierung über 4 dev-Volieren × 4 Tageszeiten (WP-S-10/11, `scene/calibrate_joint.py`): Mit nur einer Aktivität je Fenster
  verallgemeinert der Tail nicht; erst eine eigene Textur je Fenster trifft ihn. In den Challenge-Sätzen v3/v4 ordnet die Referenz die
  Bestände (ρ 0,94–1,0), wird aber durch die proportionale Rate gestaucht (MAE 51–52); Yang mit Achsenabschnitt 13–16.

## Vorbehalte

- Bei der Quelea scheitert der Generator: 1 380 Trainingsrufe aus 42 Aufnahmen, breitbandiges Gezwitscher. Szenen mit Quelea nehmen echte Rufe.
- Die Guidance-Stärke wurde auf denselben Testrufen gesehen, auf denen die Erkennung gemessen ist. Sie ist kein unabhängig gewählter Parameter.
- Separate-then-count trennt nur die oberen 3 % der Clips je Tag. Für Tail-Statistiken reicht das, für Mittelwerte (CWR) nicht (WP-M-02).
- `text.py`: Die Wort-Schreibweise verteilt die Rufe zufällig über die Dauer, die Token-Schreibweise liest sie nacheinander. Individuen haben nur die 2-d-Stimme (WP-S-02).

## Text-Frontend

```
CUDA_VISIBLE_DEVICES=0 $PY text.py "5 Flamingos und 2 Hadada über Volierenlärm, 6 Sekunden" --individuals 2
CUDA_VISIBLE_DEVICES=0 $PY text.py "flamingo:3 flamingo:1 _ hadada:0 hadada:0" --individuals 2
```

Die Ausgabe ist eine WAV-Datei und eine CSV mit Start, Ende, Art, Ruftyp und Individuum je Ruf. Der Hintergrund kommt aus
dev-Volierenclips, in denen ARIA keine der acht Generator-Arten hörte.
