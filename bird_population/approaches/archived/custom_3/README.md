# custom_3 — Artübergreifende Kalibrierung

Jede Zielart wird heute auf 2–4 dev-Punkten kalibriert. Dabei sind in den
Volieren **alle** Arten gezählt (`metadata/ground_truth.csv`). 113 Paare aus Art
und Voliere haben eine bekannte Anzahl und ein ARIA-Label: 44 in dev, 69 in eval,
Anzahlen 1–195. custom_3 fittet ein hierarchisches Modell über alle Arten:

    log N[a, s] = α_s + β_g · log f[a, s] + ε      (Art s, Voliere a, Verhaltensgruppe g)

Die Zielarten leihen sich Stärke von den anderen Arten (partial pooling). Die
Spanne der Nicht-Zielarten reicht hinunter bis N = 1. Das ist genau der Bereich,
in dem `eval_aviary_4` (11 Flamingos) heute extrapoliert werden muss.

**Einzigartig:** Nutzt das Artinventar, das alle Einreichungen ignoriert haben.
Liefert nebenbei einen zweiten Testsatz, nämlich 59 Nicht-Zielpaare in eval (9 davon in
eval_1/2, die dev_1/3 wiederholen) statt nur 6 Zeilen.

**Risiken:** Nicht-Zielarten rufen anders, deshalb braucht die Steigung
Verhaltensgruppen. ARIA ist für seltene Zoo-Arten schwach. Die Aviary-Aktivität
ist allen Arten einer Voliere gemeinsam, deshalb muss das LOO ganze Volieren
auslassen. `statsmodels`/`pymc` fehlen im venv (WP-C3-04).

Ablauf: `inventory.py` → `features.py` → `eda.py` → `model.py` → `loao.py`; das Warum
steht im Docstring jedes Skripts, die Zahlen in den WP-Dateien C3-02 bis C3-05.

Arbeitspakete: WP-C3-01–08.
