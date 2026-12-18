#!/usr/bin/env python3
"""Text-to-bird-calls: a prompt in, a soundscape with exact call labels out.

    CUDA_VISIBLE_DEVICES=0 $PY text.py "5 Flamingos und 2 Hadada über Volierenlärm, 6 Sekunden" [--version cfm_g2]
    CUDA_VISIBLE_DEVICES=0 $PY text.py "flamingo:3 flamingo:1 _ hadada:0 hadada:0" --individuals 2
-> data/data_gen/text/<slug>.wav + <slug>.csv (onset, offset, species, call_type, individual)

Two spellings, like a TTS front end:
    words    "<count> <species>" pairs (German or English, digits or number words), optional "<x> s/Sekunden",
             "Voliere/aviary/Lärm" for an aviary background, "nacheinander/sequential" for no overlap
    tokens   "<species>:<call type>" per call, "_" = 0.3 s pause, read in order; the call types are the k-means
             "phonemes" of prepare.py (0 .. N_TYPES-1)
A call's voice (peak frequency, bandwidth) is fixed per individual: --individuals k assigns the calls of each species
round-robin to k virtual birds, each with the voice of one real train call, so the label says who called.
"""
from __future__ import annotations
import argparse, re
import numpy as np, pandas as pd, soundfile as sf, torch
import config as C, generate as Gn, spec as S

NAMES = {"flamingo": ["flamingo", "rosaflamingo", "phoenicopterus"], "quelea": ["quelea", "blutschnabelweber", "webervogel"],
         "hadada": ["hadada", "ibis", "hagedasch", "bostrychia"], "house_sparrow": ["sperling", "spatz", "sparrow"],
         "oystercatcher": ["austernfischer", "oystercatcher"], "wigeon": ["pfeifente", "wigeon"],
         "hoopoe": ["wiedehopf", "hoopoe"], "turtle_dove": ["turteltaube", "turtle"]}
NUMS = {w: i for i, ws in enumerate([["null", "zero", "kein", "keine"], ["ein", "eine", "einen", "einer", "eins", "one", "a", "an"],
                                     ["zwei", "two"], ["drei", "three"], ["vier", "four"], ["fünf", "five"], ["sechs", "six"],
                                     ["sieben", "seven"], ["acht", "eight"], ["neun", "nine"], ["zehn", "ten"]]) for w in ws}


def species_of(word: str) -> str | None:
    w = word.lower()
    return next((sp for sp, ns in NAMES.items() if any(w.startswith(n) or n in w for n in ns)), None)


def parse(text: str) -> dict:
    """-> calls [(species, call_type or None)], duration_s, background, overlap"""
    t = text.lower()
    calls = []
    tokens = bool(re.search(r"\w+:\d", t))
    if tokens:
        for tok in t.split():
            if tok == "_":
                calls.append(("_", None))
            else:
                sp, ct = tok.split(":")
                calls.append((species_of(sp), int(ct)))
    else:
        words = re.findall(r"[\wäöüß]+", t)
        for i, w in enumerate(words):
            sp = species_of(w)
            if sp is None or w in ("s", "sekunden", "seconds"):
                continue
            n = 1
            if i and (words[i - 1].isdigit() or words[i - 1] in NUMS):
                n = int(words[i - 1]) if words[i - 1].isdigit() else NUMS[words[i - 1]]
            calls += [(sp, None)] * n
    dur = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:s\b|sek|sec)", t)
    return dict(calls=calls, duration=float(dur.group(1).replace(",", ".")) if dur else None,
                background=bool(re.search(r"voliere|aviary|lärm|laerm|noise|hintergrund", t)),
                overlap=not tokens and not re.search(r"nacheinander|sequential|einzeln", t))   # tokens are read in order, like TTS


def conditions(calls, individuals: int, rng) -> pd.DataFrame:
    tr = Gn.table().query("split == 'train'")
    voices, rows, k = {}, [], {}
    for sp, ct in calls:
        if sp == "_":
            rows.append(dict(species="_")); continue
        g = tr[tr.species == sp]
        k[sp] = k.get(sp, -1) + 1
        ind = k[sp] % individuals
        if (sp, ind) not in voices:
            voices[(sp, ind)] = g.iloc[rng.integers(len(g))][["voice_f", "voice_bw"]].to_dict()
        ct = int(g.call_type.iloc[rng.integers(len(g))]) if ct is None else ct
        h = g[g.call_type == ct]
        rows.append(dict(species=sp, call_type=ct, individual=f"{sp}_{ind}",
                         duration=float(h.duration.iloc[rng.integers(len(h))]), **voices[(sp, ind)]))
    return pd.DataFrame(rows)


def say(text: str, version: str = "cfm_g2", individuals: int = 1, seed: int = 0):
    rng = np.random.default_rng(seed)
    p = parse(text)
    c = conditions(p["calls"], individuals, rng)
    calls = c[c.species != "_"].reset_index(drop=True)
    calls = calls.astype({"call_type": int}) if len(calls) else calls          # pauses made the column float
    ys = Gn.render(version, calls, seed=seed) if len(calls) else []
    total = sum(len(y) for y in ys) / C.SR + 0.3 * (c.species == "_").sum()
    L = int((p["duration"] or max(3.0, (total if not p["overlap"] else total / 2) + 1.0)) * C.SR)
    if p["background"]:
        b = pd.read_csv(C.XC / "background/background.csv")
        named = "|".join(C.SPECIES[sp].lower() for sp in C.SPECIES)          # no unlabeled call of a generator species
        bg = b[~b.species_present.fillna("").str.lower().str.contains(named)].sample(1, random_state=seed).path.iloc[0]
        b, _ = sf.read(C.XC / bg, dtype="float32")
        x = np.resize(b if b.ndim == 1 else b.mean(1), L) * 0.5
    else:
        x = np.zeros(L, np.float32)
    labels, t, it = [], int(0.2 * C.SR), iter(ys)
    for r in c.itertuples():
        if r.species == "_":
            t += int(0.3 * C.SR); continue
        y = next(it)
        on = int(rng.integers(0, max(1, L - len(y)))) if p["overlap"] else min(t, max(0, L - len(y)))
        x[on:on + len(y)] += y[:L - on]
        labels.append(dict(onset_s=on / C.SR, offset_s=(on + len(y)) / C.SR, species=r.species,
                           call_type=int(r.call_type), individual=r.individual))
        t = on + len(y) + int(0.05 * C.SR)
    x *= min(1, 0.99 / (np.abs(x).max() + 1e-9))
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower().translate(str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"}))).strip("_")[:60]
    out = C.WORK / "text"; out.mkdir(parents=True, exist_ok=True)
    sf.write(out / f"{slug}.wav", x, C.SR)
    pd.DataFrame(labels).to_csv(out / f"{slug}.csv", index=False)
    return out / f"{slug}.wav", pd.DataFrame(labels)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--version", default="cfm_g2")
    ap.add_argument("--individuals", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    w, lab = say(a.text, a.version, a.individuals, a.seed)
    print(w); print(lab.to_string(index=False))
