#!/usr/bin/env python3
"""WP-V-08: blind listening test as an Artifact page (listening_page.html).

    $PY listening.py export     -> work/listening/page/hoertest.html + clips/tNN.wav, results/listening_key.csv
    $PY listening.py score work/listening/responses.json   -> results/listening.csv (+ per species)

4 species x 6 versions x 3 calls = 72 trials: real calls, multi g = 2 and full g = 1 with Griffin-Lim, full g = 1 with Vocos and
with fine-tuned BigVGAN (same generator, other vocoder), Stable Audio 3. Every trial uses a different real held-out call's
conditions (Xeno-Canto test, duration >= 0.3 s), so a listener never compares versions of one call. The page only knows neutral
file names; which version a trial is stays in results/listening_key.csv. Answers go to the artifact's db ('responses').
"""
from __future__ import annotations
import argparse, json, shutil
import numpy as np, pandas as pd, soundfile as sf
import config as C
from generate import conditions

SPECIES = ("flamingo", "hadada", "turtle_dove", "oystercatcher")
VERSIONS = ("real", "multi_s0_g2", "full_s0_g1", "full_s0_g1+vocos", "full_s0_g1+bigvganft", "t2a_a")
PER = 3
PAD = int(0.15 * C.SR)
OUT = C.WORK / "listening/page"


def export() -> None:
    rng = np.random.default_rng(0)
    c = conditions()
    rows = []
    for sp in SPECIES:
        g = c[(c.species == sp) & (c.source == "xc") & (c.duration >= 0.3)]
        pick = g.sample(len(VERSIONS) * PER, random_state=0).name.tolist()
        for k, v in enumerate(VERSIONS):
            rows += [dict(species=sp, version=v, name=n) for n in pick[k * PER:(k + 1) * PER]]
    key = pd.DataFrame(rows).sample(frac=1, random_state=1).reset_index(drop=True)
    key["trial"] = [f"t{i + 1:02d}" for i in range(len(key))]
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "clips").mkdir(parents=True)
    trials = []
    for r in key.itertuples():
        sp, stem = r.name.split("__")
        y, _ = sf.read(C.WORK / "gen" / r.version / sp / f"{stem}.wav", dtype="float32")
        y = np.concatenate([np.zeros(PAD, np.float32), y, np.zeros(PAD, np.float32)])
        sf.write(OUT / "clips" / f"{r.trial}.wav", y, C.SR, subtype="PCM_16")
        trials.append(dict(id=r.trial, file=f"clips/{r.trial}.wav", dur=round(len(y) / C.SR, 2)))
    key[["trial", "species", "version", "name"]].to_csv(C.RESULTS / "listening_key.csv", index=False)
    html = (C.HERE / "listening_page.html").read_text().replace("/*TRIALS*/[]", json.dumps(trials))
    (OUT / "hoertest.html").write_text(html)
    print(f"{len(trials)} trials -> {OUT}")


def score(path: str) -> pd.DataFrame:
    """path: JSON list of response documents (ArtifactData list of 'responses', or the page's copied fallback text)"""
    raw = json.loads(open(path).read())
    docs = [d.get("data", d) for d in (raw.get("documents", raw) if isinstance(raw, dict) else raw)]
    r = pd.DataFrame(docs).merge(pd.read_csv(C.RESULTS / "listening_key.csv"), on="trial")
    r["said_real"] = (r.verdict == "real").astype(float)
    rng = np.random.default_rng(0)
    ci = lambda x: np.quantile([rng.choice(x, len(x)).mean() for _ in range(2000)], [0.025, 0.975])
    out = []
    for v, g in r.groupby("version"):
        lo, hi = ci(g.naturalness.to_numpy(float))
        out.append(dict(version=v, n=len(g), said_real=g.said_real.mean(), naturalness=g.naturalness.mean(), nat_lo=lo, nat_hi=hi,
                        ms_median=g.ms.median()))
    res = pd.DataFrame(out).set_index("version").reindex([v for v in VERSIONS if v in set(r.version)]).reset_index().round(3)
    res.to_csv(C.RESULTS / "listening.csv", index=False)
    r.groupby(["version", "species"])[["said_real", "naturalness"]].mean().round(3).to_csv(C.RESULTS / "listening_species.csv")
    print(res.to_string(index=False))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["export", "score"])
    ap.add_argument("path", nargs="?")
    a = ap.parse_args()
    export() if a.step == "export" else score(a.path)
