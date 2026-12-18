#!/usr/bin/env python3
"""Generate the test calls of every version and put them into detector clips (WP-E-03).

    CUDA_VISIBLE_DEVICES=0 $PY generate.py calls [--versions real copy_gl multi_s0_g2 ...]
        -> work/gen/<version>/<species>/<source>_<i>.wav, results/conditions.csv
    $PY generate.py clips [--versions ...]
        -> work/clips/{clean,aviary}/<version>/<species>__<source>_<i>.wav, work/clips/bg_only/{clean,aviary}/
    CUDA_VISIBLE_DEVICES=0 $PY generate.py specs --versions copy multi_s0_g2 ...
        -> work/spec/<version>/<species>.npy, rendered by every vocoder in vocode.py (WP-V)

Conditions = real held-out calls (up to 300 per species from the XC test split and from iNaturalist), so every version
is paired call by call with the real one. Versions:
    real, copy_gl            the real call; the real call -> magnitude -> Griffin-Lim (what the vocoder costs)
    <arm>_s<seed>_g<g>       arm multi = the 8-species model; match / full = each species' own model (same exposure as
                             in multi / full budget, best val checkpoint); seed = training seed; g = guidance
                             Later arms: an arm with 'multi' in its name loads work/models/<arm>_s<seed>, every other arm
                             <arm>_<species>_s<seed>. g may be fractional (g1.5). g2a1 = two scales: species 2, attributes 1
                             (WP-F-07, needs a model trained with --attr-dropout).
    t2a_*                    general text-to-audio model (t2a.py, WP-E-08); only 'clips' here
The starting noise of a call depends only on its species and position, so all learned versions start from the same noise.
"""
from __future__ import annotations
import argparse
from functools import lru_cache
import numpy as np, pandas as pd, soundfile as sf, torch
import config as C, model as M, spec as S
from train import table

N_TEST = 300
DEV = torch.device("cuda")
CLIP = int(2.75 * C.SR)
ONSET = int(0.6 * C.SR)
N_BG = 400


def all_versions() -> list[str]:
    v = ["real", "copy_gl"]
    for arm in ("multi", "match", "full"):
        v += [f"{arm}_s{s}_g2" for s in C.SEEDS] + [f"{arm}_s0_g1", f"{arm}_s0_g4"]
    return v


def conditions() -> pd.DataFrame:
    p = C.RESULTS / "conditions.csv"
    if p.exists():
        return pd.read_csv(p)
    d, rows = table(), []
    for sp in C.SPECIES:
        for split, src in (("test", "xc"), ("inat", "inat")):
            g = d[(d.species == sp) & (d.split == split)]
            if len(g):
                g = g.sample(min(N_TEST, len(g)), random_state=0).rename_axis("ref").reset_index()
                rows.append(g.assign(source=src, i=np.arange(len(g))))
    c = pd.concat(rows, ignore_index=True)
    c["name"] = c.species + "__" + c.source + "_" + c.i.astype(str)
    C.RESULTS.mkdir(exist_ok=True)
    c[["name", "ref", "species", "source", "i", "call_type", "duration", "voice_f", "voice_bw", "recording"]].to_csv(p, index=False)
    return pd.read_csv(p)


def waves(idx) -> torch.Tensor:
    w = np.load(C.INPUT / "waves.npy", mmap_mode="r")
    idx = np.asarray(idx)
    return torch.from_numpy(w[np.sort(idx)].astype(np.float32) / 32767)[np.argsort(np.argsort(idx))]


def trim(y: np.ndarray, dur_s: float) -> np.ndarray:
    n = max(int(dur_s * C.SR), C.N_FFT)
    y = y[:n].copy()
    f = min(160, n // 4)
    y[:f] *= np.linspace(0, 1, f); y[-f:] *= np.linspace(1, 0, f)
    return y * (C.REF_RMS / (np.sqrt(np.mean(y ** 2)) + 1e-9))


@lru_cache(maxsize=4)
def load(tag: str):
    ck = torch.load(C.WORK / "models" / tag / "best.pt", map_location=DEV, weights_only=False)
    net = M.UNet(len(ck["species"])).to(DEV)
    net.load_state_dict(ck["ema"]); net.eval()
    return net, ck


def parse(version: str) -> tuple[str, int, float, float | None]:
    """arm, seed, guidance, attribute guidance (None = one scale)"""
    arm, s, g = version.split("_")
    g, _, ga = g[1:].partition("a")
    return arm, int(s[1:]), float(g), float(ga) if ga else None


def learned(version: str, c: pd.DataFrame, batch: int = 64) -> torch.Tensor:
    """c = the conditions of one species"""
    arm, seed, g, ga = parse(version)
    sp = c.species.iloc[0]
    net, ck = load(f"{arm}_s{seed}" if "multi" in arm else f"{arm}_{sp}_s{seed}")
    assert ga is None or ck.get("attr_dropout"), f"{version}: two scales need a model trained with --attr-dropout"
    st = ck["stats"][sp]
    voice = np.stack([(np.log(c.voice_f) - st[0]) / st[1], (np.log(c.voice_bw) - st[2]) / st[3]], 1)
    sid = ck["species"].index(sp)
    out = []
    for k in range(0, len(c), batch):
        r = c.iloc[k:k + batch]
        s = torch.full((len(r),), sid, device=DEV)
        ct = s * C.N_TYPES + torch.tensor(r.call_type.to_numpy(), device=DEV)
        dur = torch.tensor(np.minimum(r.duration.to_numpy() * C.SR / C.HOP, C.T_FRAMES), device=DEV).float()
        v = torch.tensor(voice[k:k + batch], device=DEV).float()
        on = torch.zeros(len(r), dtype=torch.bool, device=DEV)
        seed_noise = list(C.SPECIES).index(sp) * 100_000 + (0 if r.source.iloc[0] == "xc" else 50_000) + k
        two = dict(c_species=net.cond(s, ct, dur, v, on, ~on), g_attr=ga) if ga is not None else {}
        with torch.autocast("cuda", torch.bfloat16):
            out.append(M.sample(net, net.cond(s, ct, dur, v, on), net.cond(s, ct, dur, v, ~on), guidance=g,
                                seed=seed_noise, **two).float().cpu())
    return torch.cat(out)


def spectrogram(version: str, c: pd.DataFrame) -> torch.Tensor:
    """(N, 1, F_BINS, T_FRAMES) in [-1, 1]: the real calls' spectrograms for 'copy'/'copy_gl', else the generator's output"""
    if version in ("copy", "copy_gl"):
        return torch.cat([S.to_spec(waves(c.ref.to_numpy()[k:k + 64]).to(DEV)).cpu() for k in range(0, len(c), 64)])
    return torch.cat([learned(version, g) for _, g in c.groupby("source", sort=False)])


def render(version: str, c: pd.DataFrame) -> list[np.ndarray]:
    if version == "real":
        return [trim(a, d) for a, d in zip(waves(c.ref.to_numpy()).numpy(), c.duration)]
    s = spectrogram(version, c)
    y = torch.cat([S.griffin_lim(s[k:k + 64].to(DEV)).cpu() for k in range(0, len(s), 64)]).numpy()
    return [trim(a, d) for a, d in zip(y, c.duration)]


def specs(versions: list[str]) -> None:
    """WP-V-01: the spectrograms themselves, so that every vocoder (vocode.py) renders exactly the same input
    -> work/spec/<version>/<species>.npy (float16, rows in the order of results/conditions.csv)"""
    c = conditions()
    for v in versions:
        o = C.WORK / "spec" / v
        if (o / "DONE").exists():
            print(f"[skip] spec {v}", flush=True); continue
        o.mkdir(parents=True, exist_ok=True)
        for sp, g in c.groupby("species", sort=False):
            np.save(o / f"{sp}.npy", spectrogram(v, g)[:, 0].numpy().astype(np.float16))
        (o / "DONE").write_text("ok\n")
        print(f"  spec {v}", flush=True)


def calls(versions: list[str], species: list[str] | None = None, limit: int = 0) -> None:
    """species: only these (WP-F-09 has no full models for the rest); limit: first calls per species and source (smoke tests).
    The starting noise depends on the position, so a subset starts from the same noise as the full set."""
    c = conditions()
    if species:
        c = c[c.species.isin(species)]
    if limit:
        c = c.groupby(["species", "source"], sort=False).head(limit)
    for v in versions:
        done = C.WORK / "gen" / v / "DONE"
        if done.exists():
            print(f"[skip] {v}", flush=True); continue
        for sp, g in c.groupby("species", sort=False):
            o = C.WORK / "gen" / v / sp; o.mkdir(parents=True, exist_ok=True)
            for name, y in zip(g.name, render(v, g)):
                sf.write(o / f"{name.split('__')[1]}.wav", y, C.SR)
        done.write_text("ok\n")
        print(f"  {v}", flush=True)


def backgrounds() -> list[np.ndarray]:
    """dev-aviary clips in which ARIA heard none of the eight species, 6 dB below the call (as archive/detect.py)"""
    b = pd.read_csv(C.XC / "background/background.csv")
    names = "|".join(n.lower() for n in C.SPECIES.values())
    b = b[~b.species_present.fillna("").str.lower().str.contains(names)].sample(N_BG, random_state=0)
    out = []
    for p in b.path:
        y, _ = sf.read(C.XC / p, dtype="float32")
        y = np.resize(y if y.ndim == 1 else y.mean(1), CLIP)
        out.append(y * (C.REF_RMS * 10 ** (-6 / 20) / (np.sqrt(np.mean(y ** 2)) + 1e-9)))
    return out


def noise(k: int) -> np.ndarray:
    return np.random.default_rng(k).standard_normal(CLIP).astype(np.float32) * C.REF_RMS * 1e-3


def clips(versions: list[str]) -> None:
    c = conditions()
    bg = backgrounds()
    row = {n: k for k, n in enumerate(c.name)}            # clip k gets background k % N_BG in every version
    out = C.WORK / "clips"
    neg = out / "bg_only"
    if not (neg / "DONE").exists():
        for k in range(N_BG):
            for cond, x in (("clean", noise(k)), ("aviary", bg[k])):
                (neg / cond).mkdir(parents=True, exist_ok=True)
                sf.write(neg / cond / f"bg_{k}.wav", np.clip(x, -1, 1), C.SR)
        (neg / "DONE").write_text("ok\n")
    for v in versions:
        if (out / "aviary" / v / "DONE").exists():
            print(f"[skip] clips {v}", flush=True); continue
        for f in sorted((C.WORK / "gen" / v).rglob("*.wav")):
            name = f"{f.parent.name}__{f.stem}"
            k = row[name]
            y, _ = sf.read(f, dtype="float32")
            n = min(len(y), CLIP - ONSET)
            for cond, x in (("clean", noise(k)), ("aviary", bg[k % N_BG].copy())):
                x[ONSET:ONSET + n] += y[:n]
                p = out / cond / v / f"{name}.wav"
                p.parent.mkdir(parents=True, exist_ok=True)
                sf.write(p, np.clip(x, -1, 1), C.SR)
        for cond in ("clean", "aviary"):
            (out / cond / v / "DONE").write_text("ok\n")
        print(f"  clips {v}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["calls", "clips", "specs"])
    ap.add_argument("--versions", nargs="+", default=None)
    ap.add_argument("--species", nargs="+", default=None, help="calls: only these species")
    ap.add_argument("--limit", type=int, default=0, help="calls: first calls per species and source")
    a = ap.parse_args()
    v = a.versions or all_versions()
    if a.step == "calls":
        calls(v, a.species, a.limit)
    else:
        {"clips": clips, "specs": specs}[a.step](v)
