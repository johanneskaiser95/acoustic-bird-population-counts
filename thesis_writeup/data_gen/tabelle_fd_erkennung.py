"""Vergleichsmaß für Generatoren: relative Erkennungsrate R (erzeugt / echt) gegen Fréchet Distance (FD).

Warum: R ist die einzige Größe, die sich mit fremden Arbeiten vergleichen lässt (jede nutzt einen anderen
Klassifikator); die FD sagt in dieser Arbeit den Zählfehler voraus. Das Verhältnis R / FD belohnt beides.
generatoren_masse.csv: Werte aus Tab. 6.12 und 6.18 der deutschen Fassung (Mittel über 8 Arten, 3 Generator-Seeds;
MAE: Flamingo, Variante C, Mittel über Generator-Seeds x 10 Zähler).
    python data_gen/tabelle_fd_erkennung.py -> writings/results/tabellen/fd_erkennung.tex, fd_erkennung_rho.tex
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "writings/results/tabellen"
LAB = {"multi_species": r"\texttt{multi\_species}", "one_each": r"\texttt{one\_each}", "one_each_conv": r"\texttt{one\_each\_conv}",
       "multi_conv": r"\texttt{multi\_conv}", "stable_audio_3_wiss": "Stable Audio~3, wiss. Name",
       "stable_audio_3_trivial": "Stable Audio~3, Trivialname"}


def load() -> pd.DataFrame:
    d = pd.read_csv(Path(__file__).with_name("generatoren_masse.csv"))
    real = d.loc[d.generator == "echt", "erkennung"].iloc[0]
    d = d[d.generator != "echt"].copy()
    d["rel"] = d.erkennung / real
    d["ratio"] = d.rel / d.fd
    return d


def de(x, n=2):
    return "--" if pd.isna(x) else f"{x:.{n}f}".replace(".", ",")


if __name__ == "__main__":
    d = load().sort_values("ratio", ascending=False)
    rows = [f"{LAB[r.generator]} & {'--' if pd.isna(r.g) else int(r.g)} & {de(r.rel)} & {de(r.fd)} & {de(r.ratio, 3)} & {de(r.eval_mae)} \\\\"
            for r in d.itertuples()]
    (OUT / "fd_erkennung.tex").write_text("\n".join(rows) + "\n")
    m = d.dropna(subset=["eval_mae"])
    rho = {k: m[k].corr(m.eval_mae, method="spearman") for k in ("rel", "fd", "vielfalt", "ratio")}
    names = {"rel": "relative Erkennungsrate $R$", "fd": "Fréchet Distance", "vielfalt": "Vielfalt", "ratio": "$R$ / FD"}
    (OUT / "fd_erkennung_rho.tex").write_text("\n".join(f"{names[k]} & ${v:+.2f}$ \\\\".replace(".", ",") for k, v in rho.items()) + "\n")
    print("wrote fd_erkennung", len(rows), {k: round(v, 2) for k, v in rho.items()}, "n =", len(m))
