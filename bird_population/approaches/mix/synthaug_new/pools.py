#!/usr/bin/env python3
"""Call pools per arm: the original snippet table with the training calls swapped for generated twins.

    CUDA_VISIBLE_DEVICES=0 $PY pools.py [species ...] [--limit N] [--batch 32]
    -> data/mix/synthaug/pools/<species>/{conditions.csv, gen/<i>.wav, A/calls.csv, B/calls.csv, C/calls.csv}

1. Partition: the builder's own split_by_group with its seed decides which recordings are training recordings, so
   the partition is the one the original clip set was built from (train size = its pools.json).
2. Conditions per training call, as data_gen/prepare.py computes them: voice from describe(), call type from the
   k-means of prepare.py refitted on the same data (checked: it reproduces snippets.parquet's call types exactly).
   A call whose recording is in data_gen's test split cannot lend its conditions (no condition from test, iNat or
   eval material); its twin takes those of a random allowed training call of the species.
3. Twins: data_gen/generate.py, version cfm_g2, conditions in pool order -> gen/<i>.wav.
4. calls.csv per arm = the original table (same rows, order, recording ids) with absolute paths; val rows stay real
   in every arm, so early stopping judges all arms on the same real held-out clips.
"""
from __future__ import annotations
import argparse, json, os, random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
import arms as AR

SEED = 0


def builder(sp: str):
    if sp == "flamingo":
        os.environ["SYN_VARIANT"] = "v2"        # the builder reads it at import; v2 = the reference's snippet set
        return AR.load(AR.R1 / "scripts/build_synthetic.py", "synthaug_build_flamingo")
    return AR.load(AR.CRNN_R1 / "build_synthetic.py", "synthaug_build_r1")


def dg(name: str):
    return AR.load(AR.DATA_GEN / f"{name}.py", f"synthaug_dg_{name}")


def original(sp: str) -> pd.DataFrame:
    s = AR.SPECIES[sp]
    d = pd.read_csv(s["orig"] / s["calls"])
    return d.assign(path=[str(s["orig"] / p) for p in d.path])


def train_mask(sp: str, d: pd.DataFrame) -> np.ndarray:
    """the builder's split_by_group, called exactly as its main() does first with random.Random(SEED)"""
    B = builder(sp)
    rng = random.Random(B.SEED)
    if sp == "flamingo":
        _, va = B.split_by_group(d, "recording", rng)
    else:
        _, va = B.split_by_group(list(d.path), list(d.recording), rng)
    val_recs = set(d.recording[d.path.isin(set(va))])
    return ~d.recording.isin(val_recs).to_numpy()


def _describe(path: str) -> dict:
    P = dg("prepare")
    return P.describe(P.load(path))


def describe(paths) -> list[dict]:
    dg("prepare")                                # loaded once here, inherited by the forked workers
    with ProcessPoolExecutor(16) as ex:
        return list(ex.map(_describe, list(paths), chunksize=64))


def call_types(sp: str, shapes: np.ndarray) -> np.ndarray:
    """prepare.py's k-means for this species, refitted on the same rows in the same order"""
    from sklearn.cluster import KMeans
    C = dg("config")
    t = pd.read_parquet(C.WORK / "snippets.parquet")
    tr = t[(t.species == AR.SPECIES[sp]["dg"]) & (t.split == "train")]
    ref = np.stack([x["shape"] for x in describe(tr.path)])
    km = KMeans(C.N_TYPES, n_init=10, random_state=0).fit(ref)
    agree = float((km.labels_ == tr.call_type.to_numpy()).mean())
    if agree < 1.0:
        raise SystemExit(f"{sp}: refitted k-means agrees with snippets.parquet on {agree:.4f} only")
    return km.predict(shapes)


def conditions(sp: str) -> pd.DataFrame:
    out = AR.pool_dir(sp) / "conditions.csv"
    if out.exists():
        return pd.read_csv(out)
    C = dg("config")
    d = original(sp)
    d = d[train_mask(sp, d)].reset_index().rename(columns={"index": "row"})   # row = position in the original table
    desc = describe(d.path)
    d["voice_f"] = [x["voice_f"] for x in desc]
    d["voice_bw"] = [x["voice_bw"] for x in desc]
    d["call_type"] = call_types(sp, np.stack([x["shape"] for x in desc]))
    d["dg_split"] = d.recording.map(C.split_of)
    d["allowed"] = d.dg_split != "test"          # iNat recordings never enter these tables (checked in tests)
    ok = np.flatnonzero(d.allowed.to_numpy())
    rng = np.random.default_rng(SEED)
    d["cond_from"] = [i if a else int(rng.choice(ok)) for i, a in enumerate(d.allowed)]
    for k in ("duration", "voice_f", "voice_bw", "call_type", "recording"):
        d[f"c_{k}"] = d[k].to_numpy()[d.cond_from]
    d["species"] = AR.SPECIES[sp]["dg"]
    d["gen"] = [str(AR.pool_dir(sp) / "gen" / f"{i:05d}.wav") for i in range(len(d))]
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, index=False)
    print(f"{sp}: {len(d)} training calls, {int((~d.allowed).sum())} lend no conditions (data_gen test split)", flush=True)
    return d


def generate(sp: str, c: pd.DataFrame, batch: int, chunk: int = 512) -> None:
    """chunks of `chunk` conditions, each seeded by its start, so an interrupted run resumes with the same calls"""
    G, S = dg("generate"), dg("spec")
    kind, g = AR.GENERATOR.split("_g")
    cond = pd.DataFrame(dict(species=c.species, duration=c.c_duration, voice_f=c.c_voice_f, voice_bw=c.c_voice_bw,
                             call_type=c.c_call_type, gen=c.gen))
    (AR.pool_dir(sp) / "gen").mkdir(parents=True, exist_ok=True)
    meta = AR.pool_dir(sp) / "gen" / "meta.json"     # the batch sets the noise seeds (seed + batch start), so it is kept
    m = json.loads(meta.read_text()) if meta.exists() else {}
    m.setdefault("chunks", {})
    for k in range(0, len(cond), chunk):
        part = cond.iloc[k:k + chunk]
        if all(Path(p).exists() for p in part.gen):
            continue
        s = G.learned(kind, float(g), part.drop(columns="gen"), SEED + k, batch=batch)
        y = np.concatenate([S.griffin_lim(s[j:j + batch].to(G.DEV)).cpu().numpy() for j in range(0, len(s), batch)])
        for p, a, dur in zip(part.gen, y, part.duration):
            sf.write(p, G.trim(a, dur).astype(np.float32), G.C.SR)
        m.update(version=AR.GENERATOR, steps=50, chunk=chunk); m["chunks"][str(k)] = dict(seed=SEED + k, batch=batch, n=len(part))
        meta.write_text(json.dumps(m, indent=1))
        print(f"  {sp}: {k + len(part)}/{len(c)} generated", flush=True)


def write_arms(sp: str, c: pd.DataFrame) -> None:
    d = original(sp)
    twin = dict(zip(c.row, c.gen))
    n = len(c)
    half = set(c.row.to_numpy()[np.random.default_rng(SEED).permutation(n)[: n // 2]])
    for arm in AR.ARMS:
        a = d.copy()
        swap = {"A": set(), "B": half, "C": set(twin)}[arm]
        a["source"] = ["generated" if i in swap else "real" for i in range(len(a))]
        a["path"] = [twin[i] if i in swap else p for i, p in enumerate(a.path)]
        (AR.pool_dir(sp) / arm).mkdir(parents=True, exist_ok=True)
        a.to_csv(AR.pool_dir(sp) / arm / "calls.csv", index=False)
    print(f"{sp}: arms written, B swaps {len(half)}/{n}, C {n}/{n} training calls", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("species", nargs="*", default=list(AR.SPECIES))
    ap.add_argument("--limit", type=int, help="smoke test: generate only the first N twins")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--no-generate", action="store_true", help="conditions and calls.csv only (CPU)")
    a = ap.parse_args()
    for sp in a.species:
        c = conditions(sp)
        write_arms(sp, c)                        # A needs no generator; build.py refuses pools with missing files
        if not a.no_generate:
            generate(sp, c.iloc[: a.limit] if a.limit else c, a.batch)


if __name__ == "__main__":
    main()
