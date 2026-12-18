#!/usr/bin/env python3
"""Tabelle tab:diff-arten: ARIA-Erkennungsrate je Art, TangoFlux mit Fine-Tuning gegen multi_conv und echte Rufe.

Warum je Art: Im Mittel liegt TangoFlux mit Fine-Tuning über den echten Rufen; erst je Art sieht man, dass es bei
zwei Arten fast nie erkannt wird.
    python data_gen/tabelle_arten.py -> writings/results/tabellen/erkennung_arten.tex
"""
import tabellen_diffusion as T

ARTEN = {"turtle_dove": "Turteltaube", "hadada": "Hagedasch", "wigeon": "Pfeifente", "oystercatcher": "Austernfischer",
         "house_sparrow": "Haussperling", "flamingo": "Rosaflamingo", "quelea": "Blutschnabelweber", "hoopoe": "Wiedehopf"}
SPALTEN = (r"tangofluxft_a", r"tangofluxft_b", r"multibudget_s\d_g1", r"multibudget_s\d_g2", r"real")

if __name__ == "__main__":
    d = T.load("detector.csv").query("detector == 'aria' and cond == 'clean'")
    cols = [d[d.version.str.fullmatch(p)].groupby("species").det_rate.mean() for p in SPALTEN]
    body = [f"{name} & " + " & ".join(T.de(c[sp]) for c in cols) + r" \\" for sp, name in ARTEN.items()]
    (T.OUT / "erkennung_arten.tex").write_text("\n".join(body) + "\n")
    print("\n".join(body))
