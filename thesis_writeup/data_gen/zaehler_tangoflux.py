#!/usr/bin/env python3
"""Flamingo-Zähler nur aus TangoFlux-Zwillingen (Variante C) gegen die vorhandenen Zähler aus multi_conv, g = 1.

Warum so: Die Erkennungsrate von TangoFlux mit Fine-Tuning liegt über der echter Rufe, FD und Vielfalt sind aber
schlecht; erst der Zähler zeigt, ob die Rufe als Trainingsmaterial taugen. Kette und Auswertung sind die des
Vocoder-Versuchs (bird_sound_analysis/results/griffin_vs_vocoder/scripts/gvv.py): dieselben 4.346 Bedingungen wie die
Zwillinge der Runde 2, derselbe Clip-Builder, dieselben 10 Zähler-Seeds, p99 je Voliere, Rate aus dev. Nur die Rufe
sind andere. Der alte Code wird importiert; alle Ausgaben landen unter data_gen/work/zaehler und data_gen/results/zaehler.

Varianten: tangofluxft (nachtrainiert, Dauer des echten Rufs), tangoflux (ohne Training, lautester Abschnitt aus 5 s).
Text a und b wechseln sich je Ruf ab, weil auch das Fine-Tuning beide Texte sah.

    .venv_tflux/bin/python data_gen/zaehler_tangoflux.py twins <variante>            [GPU]
    $PY data_gen/zaehler_tangoflux.py build <variante>                               Pools + Clip-Set, Arm C  [CPU]
    $PY data_gen/zaehler_tangoflux.py train <variante> <seed>                        [GPU]
    $PY data_gen/zaehler_tangoflux.py infer <variante>                               Clip-Zählungen, 6 Volieren [GPU]
    $PY data_gen/zaehler_tangoflux.py score      -> results/zaehler/{runs,vergleich}.csv, tabellen/zaehler_tangoflux.tex
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
OLD = Path.home() / "projects/bird_population"
GVV = Path.home() / "projects/bird_sound_analysis/results/griffin_vs_vocoder/scripts"
WORK, RES = HERE / "work/zaehler", HERE / "results/zaehler"
CONDITIONS = OLD / "data/mix/synthaug_mb/pools/flamingo/conditions.csv"     # Bedingungen der Zwillinge aus Runde 2
VARIANTS = {"tangofluxft": "TangoFlux mit Fine-Tuning", "tangoflux": "TangoFlux ohne Training"}
SP, SEEDS = "flamingo", range(10)


def gen_dir(v: str) -> Path:
    return WORK / v / "gen"


def twins(v: str) -> None:
    import librosa, soundfile as sf, torch
    import fremdmodelle as F
    out = gen_dir(v)
    if (out / "DONE").exists():
        return print("[skip]", out)
    out.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(CONDITIONS)
    run = F.tangoflux(v == "tangofluxft", F.MODELS["tangoflux"][2])
    for i, (g, d) in enumerate(zip(c.gen, c.c_duration)):
        f = out / Path(g).name
        if f.exists():
            continue                                                  # Wiederaufnahme nach Abbruch
        text = F.PROMPTS["ab"[i % 2]].format(name=F.NAME[SP], sci=F.SCI[SP])
        y = run([text], torch.Generator("cuda").manual_seed(i), [d])[0]
        y = librosa.resample(np.asarray(y, dtype=np.float32), orig_sr=F.MODELS["tangoflux"][1], target_sr=F.SR)
        n = max(int(d * F.SR), F.N_FFT)                               # Länge wie generate.trim(), das Gate G2 der Vorlage
        y = F.loudest(np.pad(y, (0, max(0, n - len(y)))), n)
        tmp = f.with_suffix(".part.wav")
        sf.write(tmp, F.finish(y).astype(np.float32), F.SR); tmp.rename(f)
        if i % 200 == 0:
            print(f"  {v} {i}/{len(c)}", flush=True)
    (out / "DONE").write_text("ok\n")


def arms(v: str):
    """synthaug_new mit den Pfaden dieser Variante; Arm A bleibt das Original (wie gvv.arms)"""
    os.chdir(OLD)                                                     # der alte Code rechnet mit relativen Pfaden
    sys.path.insert(0, str(OLD / "approaches/mix/synthaug_new"))
    import arms as AR
    g10 = AR.DATA
    AR.DATA, AR.GENERATOR, AR.RESULTS = WORK / v / "run", v, RES / v
    _clips, _model = AR.clips_dir, AR.model_dir
    AR.clips_dir = lambda sp, arm: g10 / "clips" / sp / "A" if arm == "A" else _clips(sp, arm)
    AR.model_dir = lambda sp, arm, seed: g10 / "models" / f"{sp}_A_seed{seed}" if arm == "A" else _model(sp, arm, seed)
    return AR


def model_dir(v: str, s: int) -> Path:
    return WORK / v / "run/models" / f"{SP}_C_seed{s}"


def build(v: str) -> None:
    AR = arms(v)
    import pools as P, build as B
    c = pd.read_csv(CONDITIONS)
    c["gen"] = [str(gen_dir(v) / Path(p).name) for p in c.gen]
    assert (gen_dir(v) / "DONE").exists() and all(Path(p).exists() for p in c.gen), f"{v}: Zwillinge fehlen"
    AR.pool_dir(SP).mkdir(parents=True, exist_ok=True)
    c.to_csv(AR.pool_dir(SP) / "conditions.csv", index=False)
    P.write_arms(SP, c)
    B.build(SP, "C")
    print(B.check(SP, "C"))                                           # bricht ab, wenn außer den Rufen etwas von Arm A abweicht


def train(v: str, seed: int) -> None:
    arms(v)
    import train as T
    print(T.train(SP, "C", seed))


def infer(v: str) -> None:
    arms(v)
    import infer as I
    sys.path.insert(0, str(GVV)); import gvv
    dirs = {s: model_dir(v, s) for s in SEEDS}
    assert all((d / "time.json").exists() for d in dirs.values()), "Training nicht fertig"
    for av in gvv.AVIARIES:
        todo = {s: d / "best.pt" for s, d in dirs.items() if not (d / f"clips_{av}.csv").exists()}
        for s, df in (I.run(todo, av) if todo else {}).items():
            df.to_csv(dirs[s] / f"clips_{av}.csv", index=False)
        print(v, av, flush=True)


def score() -> None:
    os.chdir(OLD); sys.path.insert(0, str(GVV)); import gvv
    sides = {"echte Rufe (Variante A)": lambda s: gvv.reference_dir("real_A", s),
             **{rf"\texttt{{multi\_conv}}, $g = 1$, Seed {k}": (lambda s, k=k: gvv.reference_dir(f"gl_C_k{k}", s)) for k in (0, 1, 2)},
             **{lab: (lambda s, v=v: model_dir(v, s)) for v, lab in VARIANTS.items()}}
    rows = []
    for side, d in sides.items():
        for s in SEEDS:
            if all((d(s) / f"clips_{av}.csv").exists() for av in gvv.AVIARIES):
                for cell, fl in (("ohne", False), ("mit", True)):
                    dev, ev = gvv.p99_mae(d(s), fl)
                    rows.append(dict(side=side, seed=s, flock=cell, dev_mae=dev, eval_mae=ev))
    runs = pd.DataFrame(rows)
    RES.mkdir(parents=True, exist_ok=True)
    runs.to_csv(RES / "runs.csv", index=False)
    m = runs.groupby(["side", "flock"], sort=False)[["dev_mae", "eval_mae"]].mean().unstack("flock")
    ref = list(sides)[1]                                              # multi_conv, Generator-Seed 0: die Zwillinge mit denselben Bedingungen
    assert abs(m.loc[ref, ("dev_mae", "ohne")] - 18.18) < 0.006 and abs(m.loc[ref, ("eval_mae", "ohne")] - 27.45) < 0.006, m.loc[ref]
    de = lambda x: f"{x:.2f}".replace(".", ",")
    body, cmp = [], []
    x = runs[(runs.side == ref) & (runs.flock == "ohne")].set_index("seed").eval_mae
    for side in m.index:
        y = runs[(runs.side == side) & (runs.flock == "ohne")].set_index("seed").eval_mae
        diff = (y - x).dropna().to_numpy()
        delta = "--"
        if side != ref and len(diff) == 10:                           # gepaart über die 10 Zähler-Seeds, t-Intervall wie in gvv.score
            half = gvv.T9 * diff.std(ddof=1) / np.sqrt(10)
            delta = f"${'+' if diff.mean() >= 0 else '-'}{de(abs(diff.mean()))}$ [{de(diff.mean() - half)}; {de(diff.mean() + half)}]"
            cmp.append(dict(side=side, gegen=ref, delta_eval=diff.mean(), ci_low=diff.mean() - half, ci_high=diff.mean() + half, schlechter=int((diff > 0).sum())))
        r = m.loc[side]
        body.append(f"{side} & {de(r['dev_mae', 'ohne'])} / {de(r['eval_mae', 'ohne'])} & {de(r['dev_mae', 'mit'])} / {de(r['eval_mae', 'mit'])} & {delta} \\\\")
    pd.DataFrame(cmp).to_csv(RES / "vergleich.csv", index=False)
    (HERE.parent / "writings/results/tabellen/zaehler_tangoflux.tex").write_text("\n".join(body) + "\n")
    print("\n".join(body))


if __name__ == "__main__":
    step, *a = sys.argv[1:]
    {"twins": lambda: twins(a[0]), "build": lambda: build(a[0]), "train": lambda: train(a[0], int(a[1])),
     "infer": lambda: infer(a[0]), "score": score}[step]()
