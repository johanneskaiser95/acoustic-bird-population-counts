#!/usr/bin/env python3
"""Tabelle tab:erkennung-je-art: ARIA-Erkennungsrate je Art im Volierenhintergrund, g = 1 / g = 2, vier Konfigurationen.

Warum je Art: Die Regel für zwei Generatoren (gewinnt, gleichwertig, verliert) urteilt je Art; das Mittel über die
acht Arten zeigt das nicht. Die Urteile selbst stehen in data_gen/results/compare_main.csv des alten Repos (nur g = 2).
    python data_gen/tabelle_erkennung_je_art.py -> writings/results/tabellen/erkennung_je_art.tex
"""
import pandas as pd
import tabellen_diffusion as T

ARTEN = {"hadada": "Hagedasch", "hoopoe": "Wiedehopf", "quelea": "Blutschnabelweber", "turtle_dove": "Turteltaube",
         "wigeon": "Pfeifente", "oystercatcher": "Austernfischer", "house_sparrow": "Haussperling", "flamingo": "Rosaflamingo"}
KONFIG = ("multi", "match", "full", "multibudget")      # multi_species, one_each, one_each_conv, multi_conv


def zahl(n: int) -> str:
    return f"{n:,}".replace(",", ".")


if __name__ == "__main__":
    d = T.load("detector.csv").query("detector == 'aria' and cond == 'aviary'")
    n = pd.read_csv(T.OLD / "compare_main.csv").set_index("species").n_train
    rate = lambda pat: d[d.version.str.fullmatch(pat)].groupby("species").det_rate.mean()   # Mittel über die Seeds
    real = rate("real")
    cols = {(k, g): rate(rf"{k}_s\d_g{g}") for k in KONFIG for g in (1, 2)}
    paar = lambda k, f: f"{T.de(f(cols[k, 1]), 3)}\\,/\\,{T.de(f(cols[k, 2]), 3)}"
    body = [f"{name} & {zahl(n[sp])} & {T.de(real[sp], 3)} & " + " & ".join(paar(k, lambda c: c[sp]) for k in KONFIG) + r" \\"
            for sp, name in ARTEN.items()]
    body += [r"\midrule", f"Mittel & & {T.de(real[list(ARTEN)].mean(), 3)} & "
             + " & ".join(paar(k, lambda c: c[list(ARTEN)].mean()) for k in KONFIG) + r" \\"]
    (T.OUT / "erkennung_je_art.tex").write_text("\n".join(body) + "\n")
    print("\n".join(body))
