#!/usr/bin/env python3
"""Reference labels for the call segmenter (WP-201): clip, t0, t1, cls in {target, other, overlap}.

Nobody can listen here, so the labels are synthetic (Ersatzverfahren): Xeno-Canto target
snippets are mixed at known onsets into real target-free aviary clips. What that buys and
what it does not:
- bouts keep their original XC timing (consecutive snippets of one source window), so
  inter-call gaps -- the thing the merge gap has to get right -- are real, not uniform;
- levels: peak over the clip median in 300-12000 Hz, U(3 dB, p90 of the real detected clips)
  (200 per dev aviary, conf >= 0.3: flamingo 24 dB, hadada 27 dB). Broadband, not core band:
  hadada XC calls hold 5 % of their energy in the 4-10 kHz "core band" and 91 % in 0.5-4 kHz,
  so a core-band level would decide the band comparison of WP-202 by construction;
- no reverberation and sparser than a flamingo chorus -> precision/purity are optimistic;
- set "<sp>" uses the cleaned backgrounds (Pool.build: no core-band event at k = 3, so the
  background itself cannot fire at k >= 3), "<sp>_hard" the target-free backgrounds that do
  have core-band events (non-target sounds, unlabelled) -- the check against that bias.
Overlapping items become one union label: overlap if it holds a target, else other.

    $PY labels.py build [set ...]      -> labels/<set>.csv, labels/audio/<set>/*.flac
    labels.load(set)                    -> DataFrame clip, t0, t1, cls, n_target, snr_db, src
Hand labels (Audacity label export, one <clip>.txt per clip in labels/<set>/) load the same way.
"""
from __future__ import annotations
import sys
import numpy as np, pandas as pd, soundfile as sf
import config as C
from count import band_energy
from synth import Pool, load as load_wav

DIR = C.HERE / "labels"
DUR = 2.75
BROAD = (300, 12000)
SETS = {  # name: species, backgrounds, clips, seed, bouts p, calls per bout p, top of the level range
    "flamingo": ("flamingo", "checked", 250, 0, (.5, .35, .15), (.4, .3, .2, .1), 24),
    "hadada": ("hadada", "checked", 250, 1, (.7, .3), (.5, .3, .2), 27),
    "flamingo_hard": ("flamingo", "hard", 150, 2, (.5, .35, .15), (.4, .3, .2, .1), 24),
    "hadada_hard": ("hadada", "hard", 150, 3, (.7, .3), (.5, .3, .2), 27),
}
P_OVERLAP, P_OTHER = 0.3, (.4, .35, .25)                                             # forced overlap; 0/1/2 non-target calls
ACTIVE_DB = 20


def backgrounds(species: str, kind: str) -> list[str]:
    if kind == "checked":
        return sorted(Pool.build(species).backgrounds)
    b = pd.read_csv(C.RESULTS / "background_check.csv")
    b = b[(b.species == species) & b.keep_legacy & (b.aria < 0.1) & ~b.target_aviary & (b.events > 0)]
    return sorted(str(C.DATA / "synthetic_dev" / p) for p in b.path)


def windows(species: str) -> list[pd.DataFrame]:
    """XC source windows, snippets in original order with onset in seconds."""
    df = pd.read_csv(C.DATA / C.SPECIES[species]["pool"] / "snippets.csv")
    p = df.path.str.extract(r"/(XC\d+)_(\d+)_(\d+)\.wav$")
    df = df.assign(path=[str(C.DATA / C.SPECIES[species]["pool"].split("/")[0] / q) for q in df.path],
                   win=p[0] + "_" + p[1], on=p[2].astype(int) / C.SR).sort_values(["win", "on"])
    return [g.reset_index(drop=True) for _, g in df.groupby("win", sort=True)]


def interference() -> list[str]:
    d = C.DATA / "synthetic_flamingo"
    return sorted(str(d / p) for p in pd.read_csv(d / "snippets_interference.csv").path)


def gain(x: np.ndarray, ref_db: float, snr_db: float) -> float:
    pk = band_energy(np.pad(x, (0, max(0, C.N_FFT - len(x)))), BROAD).max()
    return 10 ** ((ref_db + snr_db - pk) / 20)


def extent(x: np.ndarray) -> tuple[float, float]:
    """Call inside its snippet: frames within ACTIVE_DB of the snippet's own peak. Snippet borders
    carry lead-in/out (up to 1.5 s snippets with a short call), which no listener would label."""
    e = band_energy(np.pad(x, (0, max(0, C.N_FFT - len(x)))), BROAD)
    on = np.flatnonzero(e >= e.max() - ACTIVE_DB)
    c = (on[[0, -1]] * C.HOP + C.N_FFT // 2) / C.SR
    return max(0.0, c[0] - C.HOP / C.SR), min(len(x) / C.SR, c[1] + C.HOP / C.SR)


def unions(items: list[dict]) -> list[dict]:
    items, out = sorted(items, key=lambda d: d["t0"]), []
    for it in items:
        if out and it["t0"] < out[-1]["t1"]:
            out[-1]["members"].append(it); out[-1]["t1"] = max(out[-1]["t1"], it["t1"])
        else:
            out.append(dict(t0=it["t0"], t1=it["t1"], members=[it]))
    rows = []
    for u in out:
        m = u["members"]
        nt = sum(x["kind"] == "target" for x in m)
        cls = ("target" if nt else "other") if len(m) == 1 else ("overlap" if nt else "other")
        rows.append(dict(t0=round(u["t0"], 4), t1=round(u["t1"], 4), cls=cls, n_target=nt,
                         snr_db=round(max(x["snr"] for x in m), 1), src="+".join(x["src"] for x in m)))
    return rows


def build(name: str) -> pd.DataFrame:
    species, kind, n_clips, seed, p_bouts, p_len, top = SETS[name]
    n = int(DUR * C.SR)
    rng = np.random.default_rng(seed)
    bgs, wins, oth = backgrounds(species, kind), windows(species), interference()
    out = DIR / "audio" / name; out.mkdir(parents=True, exist_ok=True)
    rows, order = [], rng.permutation(len(bgs))
    for c in range(n_clips):
        clip = f"{name}_{c:04d}"
        y = load_wav(bgs[order[c % len(bgs)]])[:n].copy()
        ref = np.median(band_energy(y, BROAD))
        items = []

        def put(x, t0, kind_, src, snr, g=None):
            g = gain(x, ref, snr) if g is None else g
            a = int(t0 * C.SR); m = min(len(x), n - a)
            y[a:a + m] += g * x[:m]
            u, v = extent(x[:m])
            items.append(dict(t0=a / C.SR + u, t1=a / C.SR + v, kind=kind_, src=src, snr=snr))

        for _ in range(rng.choice(len(p_bouts), p=p_bouts) + 1):                     # bouts: one XC window each
            w = wins[rng.integers(len(wins))]
            i = rng.integers(len(w))
            b = w.iloc[i:i + rng.choice(len(p_len), p=p_len) + 1]
            b = b[b.on + b.duration - b.on.iloc[0] <= DUR - 0.04]
            xs = [load_wav(p) for p in b.path]
            span = (b.on + b.duration).max() - b.on.iloc[0]
            t = rng.uniform(0.02, DUR - 0.02 - span) - b.on.iloc[0]
            snr = rng.uniform(3, top)
            g = min(gain(x, ref, snr) for x in xs)                                     # loudest call of the bout at snr
            for x, o, r in zip(xs, b.on, b.recording):
                put(x, t + o, "target", r, snr, g)
        tg = [it for it in items if it["kind"] == "target"]
        if rng.random() < P_OVERLAP:                                                  # another bird on top of a call
            it = tg[rng.integers(len(tg))]
            w = wins[rng.integers(len(wins))]
            r = w.iloc[rng.integers(len(w))]
            d = it["t1"] - it["t0"]
            t0 = float(np.clip(it["t0"] + rng.uniform(-0.5, 0.8) * d, 0.02, DUR - 0.02 - r.duration))
            if t0 < it["t1"] and t0 + r.duration > it["t0"]:
                put(load_wav(r.path), t0, "target", r.recording, rng.uniform(3, top))
        for _ in range(rng.choice(3, p=P_OTHER)):
            p = oth[rng.integers(len(oth))]
            x = load_wav(p)
            src = p.split("/")[-2] + ":" + p.split("/")[-1].split("_")[0]
            put(x, rng.uniform(0.02, DUR - 0.02 - len(x) / C.SR), "other", src, rng.uniform(3, top))
        sf.write(out / f"{clip}.flac", (y / max(1.0, np.abs(y).max() / 0.9)).astype(np.float32), C.SR, subtype="PCM_16")
        rows += [dict(clip=clip, **r) for r in unions(items)]
    t = pd.DataFrame(rows)
    t.to_csv(DIR / f"{name}.csv", index=False)
    return t


def audio(name: str, clip: str):
    return DIR / "audio" / name / f"{clip}.flac"


def load(name: str) -> pd.DataFrame:
    """Synthetic set (labels/<name>.csv) or Audacity exports (labels/<name>/<clip>.txt: t0 t1 cls)."""
    if (DIR / f"{name}.csv").exists():
        return pd.read_csv(DIR / f"{name}.csv")
    rows = [dict(clip=p.stem, t0=float(a), t1=float(b), cls=c.strip())
            for p in sorted((DIR / name).glob("*.txt")) for line in p.read_text().splitlines()
            if not line.startswith("\\") and len(line.split("\t")) == 3 for a, b, c in [line.split("\t")]]
    return pd.DataFrame(rows, columns=["clip", "t0", "t1", "cls"])


def clips(name: str) -> list[str]:
    return sorted(p.stem for p in (DIR / "audio" / name).glob("*.flac"))


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] != "build":
        sys.exit(__doc__)
    for s in sys.argv[2:] or SETS:
        t = build(s)
        print(s, t["clip"].nunique(), "clips", t.groupby("cls").size().to_dict(), flush=True)
