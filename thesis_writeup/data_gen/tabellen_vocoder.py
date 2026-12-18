"""Baut die Vocoder-Tabellen (Griffin-Lim, Vocos, BigVGAN-v2) als LaTeX-Tabellenkörper aus den kopierten CSVs.

Warum: Die Zahlen liegen in fünf Dateien aus drei Arbeitspaketen (WP-V, WP-F-01, WP-GV-01, Check 1); ein Skript
hält die Zuordnung fest. Aufruf: python data_gen/tabellen_vocoder.py  ->  writings/results/tabellen/vocoder_*.tex
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "data/ergebnisse"
DG = E / "bird_population/data_gen/results"
OUT = ROOT / "writings/results/tabellen"
NAME = {"gl64": "Griffin-Lim, 64 It.", "gl": "Griffin-Lim, 64 It.", "vocos": "Vocos", "vocos2": "Vocos, weitertrainiert",
        "bigvgan0": "BigVGAN-v2, ohne Anpassung", "bigvganft": "BigVGAN-v2, Fine-Tuning"}
GEN = {"multi_species": r"\texttt{multi\_species}", "one_each_conv": r"\texttt{one\_each\_conv}", "multi_conv": r"\texttt{multi\_conv}"}


def de(x, d=2, sign=False):
    return (f"{x:+.{d}f}" if sign else f"{x:.{d}f}").replace(".", ",").replace("-", "$-$").replace("+", "$+$")


def write(name, rows):
    (OUT / f"vocoder_{name}.tex").write_text("\n".join(rows) + "\n"); print("wrote", name, len(rows))


# 1 Copy Synthesis: echte Rufe durch den Vocoder
copy = pd.concat([pd.read_csv(DG / "vocoder_copy.csv"), pd.read_csv(DG / "wp_f/WP-F-01/vocoder_copy.csv")]).drop_duplicates(["version", "species"])
cm = copy.groupby("version").mean(numeric_only=True)
qual = pd.read_csv(DG / "vocoder_quality.csv").query("group == 'copy'").set_index("voc")
ceil = pd.read_csv(E / "bird_sound_analysis/experiments_2/check1_vocoder_fd/results/vocoder_ceiling.csv").set_index("vocoder")
rows = []
for v, key in (("gl64", "copy_gl"), ("vocos", "copy+vocos"), ("vocos2", "copy+vocos2"), ("bigvgan0", "copy+bigvgan0"), ("bigvganft", "copy+bigvganft")):
    fd, div = (qual.loc[v, "fd"], qual.loc[v, "diversity"]) if v in qual.index else (ceil.loc[v, "fd_union"], ceil.loc[v, "diversity"])
    rows.append(f"{NAME[v]} & {de(cm.loc[key, 'spectral_convergence'])} & {de(cm.loc[key, 'lsd_db'])} & {de(fd)} & {de(div, 3)} \\\\")
write("copy", rows)

# 2 Erkennungsrate echter Rufe nach dem Vocoder: Xeno-canto-Testrufe im Volierenhintergrund, Mittel über 8 Arten
det = pd.read_csv(DG / "detector.csv").query("cond == 'aviary' and source == 'xc'")
dets = ["aria", "birdnet", "perch", "birdset"]
def rate(version, d):
    return det.query("version == @version and detector == @d").det_rate.mean()
rows = ["echt, ohne Vocoder & " + " & ".join(de(rate("real", d), 3) for d in dets) + r" \\", r"\midrule"]
for v, key in (("gl64", "copy_gl"), ("vocos", "copy+vocos"), ("bigvgan0", "copy+bigvgan0"), ("bigvganft", "copy+bigvganft")):
    rows.append(f"{NAME[v]} & " + " & ".join(de(rate(key, d), 3) for d in dets) + r" \\")
write("erkennung_echt", rows)

# 3 ARIA-Erkennungsrate erzeugter Rufe je Generator und Vocoder, Mittel über 8 Arten und 3 Generator-Seeds
def gen_rate(arm, g, suffix):
    return pd.Series([rate(f"{arm}_s{k}_g{g}{suffix}", "aria") for k in range(3)]).mean()
rows = []
for arm, g, lab in (("full", 1, GEN["one_each_conv"]), ("multi", 1, GEN["multi_species"]), ("full", 2, GEN["one_each_conv"]), ("multi", 2, GEN["multi_species"])):
    rows.append(f"{lab}, $g = {g}$ & " + " & ".join(de(gen_rate(arm, g, x), 3) for x in ("", "+vocos", "+bigvganft")) + r" \\")
write("erkennung_erzeugt", rows)

# 4 Fréchet Distance und Vielfalt je Generator und Vocoder (Check 1)
t = pd.read_csv(E / "bird_sound_analysis/experiments_2/check1_vocoder_fd/results/table_by_vocoder.csv").set_index(["arm", "g", "vocoder"])
rows = []
for arm, gg in (("one_each_conv", 1.0), ("multi_species", 1.0), ("one_each_conv", 2.0), ("multi_species", 2.0)):
    fd = " & ".join(de(t.loc[(arm, gg, v), "fd_union"]) for v in ("gl", "vocos", "bigvganft"))
    dv = " & ".join(de(t.loc[(arm, gg, v), "diversity"], 3) for v in ("gl", "vocos", "bigvganft"))
    rows.append(f"{GEN[arm]}, $g = {gg:.0f}$ & {fd} & {dv} \\\\")
write("fd", rows)

# 5 Flamingo-Zähler je Vocoder (WP-GV-01), Zelle des vorgeschlagenen Systems, Variante C, 10 Zähler
k = pd.read_csv(E / "bird_sound_analysis/results/griffin_vs_vocoder/results/contrasts.csv").query("cell == 'main'")
def pair(con, side):
    r = k.query("contrast == @con").set_index("split")
    return f"{de(r.loc['dev', 'mean_' + side])} / {de(r.loc['eval', 'mean_' + side])}"
def delta(con):
    r = k.query("contrast == @con and split == 'eval'").iloc[0]
    return f"{de(r.delta, 2, True)} [{de(r.ci_low, 1)}; {de(r.ci_high, 1)}]"
rows = []
for seed, (pv, pb) in enumerate((("P1", "S1"), ("R1_k1", "R2_k1"), ("R1_k2", "R2_k2"))):
    rows.append(f"{seed} & {pair(pv, 'b')} & {pair(pv, 'a')} & {delta(pv)} & {pair(pb, 'a')} & {delta(pb)} \\\\")
write("zaehler", rows)
rows = [f"Griffin-Lim, neu trainiert (Kontrolle) & {pair('K1', 'a')} & {delta('K1')} \\\\",
        f"echte Rufe (Variante A) & {pair('P2', 'b')} & -- \\\\"]
write("zaehler_kontrolle", rows)
