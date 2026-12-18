# data_gen · Ein U-Net je Vogelart gegen eines für alle

Frage: Erkennen Detektoren die Rufe eines Flow-Matching-U-Nets, das nur eine Art gelernt hat, besser als die eines U-Nets für alle
8 Arten? Anlass: Im Mehrarten-Modell des alten Generators (`archive/`) scheitert die Quelea (ARIA 0,11 gegen 0,35 echt).
Plan, Vorgaben und Ergebnisse stehen in [workpackages/](workpackages/README.md) (WP-E-01 bis E-08). Der alte Generator samt
Szenen, Challenge-Sätzen und MCM liegt unverändert in [archive/](archive/README.md).

## Wo was liegt

| Was | Wo |
|---|---|
| Eingabe: Rufe aus Xeno-Canto/iNaturalist (vom archivierten `prepare.py`, nur gelesen) | `data/data_gen/snippets.parquet`, `waves.npy`, `perch_cache/emb.npy` |
| Modelle, erzeugte Rufe, Clips, Detektor-Rohausgaben, venv für Stable Audio + BirdSet (gitignored) | `work/` |
| Kleine Ergebnistabellen, Recherche | `results/` |

## Ablauf

```
train.py / queue_train.py   U-Net (Flow-Matching) auf allen 8 Arten (multi) oder einer (match = gleiche Exposition, full = volles Budget)
generate.py calls|clips     Testrufe je Version (gepaart mit echten Rufen), Griffin-Lim, Clips clean/aviary + bg_only
t2a.py                      Stable Audio 3 medium als Vergleich (eigene venv)
detect.py aria|birdnet|perch, detect_birdset.py, detect.py score   vier Detektoren -> results/detector*.csv
metrics.py                  FD, Vielfalt, post_js, Ähnlichkeit zum nächsten Trainingsruf -> results/metrics*.csv, memorisation.csv
compare.py, plot.py         Einzel minus Mehrarten, gepaartes Bootstrap, Urteil nach der vorab festgelegten Regel, Abbildung
generate.py specs, vocode.py              Spektrogramme speichern, mit gl64/gl256/vocos/bigvgan0/bigvganft rendern (WP-V)
vocoder_vocos.py, vocoder_bigvgan.py      Vocos auf unserem Format, BigVGAN-v2 zero-shot + Feintuning (eigene venv)
quality.py, vocoder_compare.py            PRDC/FD∞ (PERCH + BirdNET), akustische Merkmale, Copy-Synthesis, UMAP; Vocoder-Effekt
listening_page.html, listening.py         blinder Hörtest als Artifact-Seite, Export und Auswertung
```

Paper (IEEE, Englisch) mit Tabellen, Abbildungen und ihren Daten: [arbeiten/papers/one_generator_or_eight/](../arbeiten/papers/one_generator_or_eight/README.md).

`PY=/home/johannes/projects/birds_counting/.venv/bin/python`, `SA=work/t2a/stable-audio-3/.venv/bin/python`. Tests:
`$PY -m pytest data_gen/tests -q`.

## Warum so
- Gleiche Architektur und gleiches Rezept wie der archivierte `cfm` (der Archiv-Checkpoint gibt im neuen Code dieselbe Ausgabe, Test).
  `torch.compile` nur für die Geschwindigkeit (0,18 → 0,11 s/Schritt).
- Zwei Einzel-Arme, weil „gleiche Rechenzeit“ zwei Bedeutungen hat: `match` sieht jede Art so oft wie im Mehrarten-Modell, `full` bekommt
  so viele Schritte wie das ganze Mehrarten-Modell (mit Plateau-Abbruch, WP-E-02).
- Neben der Erkennungsrate eine schwellenfreie AUC gegen Clips ohne Ruf: Die Detektoren sind verschieden kalibriert, BirdNET global
  meldet Quelea bei 0,3 fast nie, trennt sie aber gut vom Hintergrund.
- TensorFlow-Detektoren brauchen den `LD_LIBRARY_PATH` aus `approaches/baseline/scripts/setup_cuda_env.sh`, sonst laufen sie still auf
  der CPU; `detect.py` setzt ihn selbst.
