#!/usr/bin/env python3
"""Embedding cache for the set counter (WP-002).

Building a synthetic set from audio costs ~0.7 s (channel, reverb, encoder); 5,000
steps x 8 sets would take hours. So every call is rendered once under each of 64
fixed channels and embedded. A cached set draws ONE channel id and takes that
channel's embedding for all its calls -- the rule "one channel per aviary" holds.
With M = 8 channels per call (the WP's first sketch) no two calls would share a
channel, so every call carries all 64 (for hadada ~1,200 calls: 38 MB).

Impure windows (WP-203, synth.P_OVERLAP) are cached too, for the contamination-trained
counter: per call and channel one two-voice window (partner = a random call of another
pseudo-individual of the same pool -- in a real aviary it would be a set member; the
fixed test sets in sets.py do it exactly), and per channel NT non-target windows.
Windows are cut like count.py's (sets.trim_s).

    ./cache.py build --species hadada [--run DIR]     -> DIR/emb_cache.npz
    ./cache.py compare --species hadada [--run DIR]   -> DIR/cache_check.csv (cached vs audio, 64 val sets)
"""
from __future__ import annotations
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
import config as C
from synth import NONTARGET_PER_CALL, P_OVERLAP, Pool, draw_calls, random_channel, render_item

N_CH, NT = 64, 128


def channels() -> list[dict]:
    return [{k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v))
             for k, v in random_channel(np.random.default_rng([2002, i])).items()} for i in range(N_CH)]


def pools(species: str) -> dict[str, Pool]:
    return {s: Pool.build(species, s, merge_sessions=True) for s in ("train", "val")}


def _rel(p) -> str:
    import os
    return os.path.relpath(p, C.DATA)


def _call(job):
    """All 64 channels of one call: clean window + two-voice window."""
    j, path, partners, bgs, n, tr = job
    rng = np.random.default_rng([2002, j])
    out = []
    for c, ch in enumerate(channels()):
        q = partners[rng.integers(len(partners))]
        for kind in ("call", "overlap"):
            it = dict(kind=kind, path=path, bg=bgs[rng.integers(len(bgs))], partner=q, gain_db=float(rng.uniform(-6, 0)))
            out.append(render_item(it, ch, n, rng, tr))
    return np.stack(out)


def _nontarget(job):
    c, bgs, n, tr = job
    rng, ch = np.random.default_rng([2003, c]), channels()[c]
    return np.stack([render_item(dict(kind="nontarget", src=bgs[rng.integers(len(bgs))], bg=bgs[rng.integers(len(bgs))],
                                      dur_s=float(rng.uniform(0.2, 0.8))), ch, n, rng, tr) for _ in range(NT)])


def build(species: str, run: Path, workers: int = 12):
    from sets import trim_s
    from train import embed, load_encoder
    enc = load_encoder(species, run / "encoder.pt")
    n, tr = int(C.SPECIES[species]["win_s"] * C.SR), trim_s(species)
    rows, jobs = [], []
    for split, p in pools(species).items():
        bgs = [_rel(b) for b in p.backgrounds]
        for ind, paths in p.calls.items():
            partners = [_rel(q) for o, qs in p.calls.items() if o != ind for q in qs]
            for q in paths:
                jobs.append((len(jobs), _rel(q), partners, bgs, n, tr))
                rows.append((split, ind, _rel(q)))
    emb = np.zeros((len(jobs), 2, N_CH, C.EMB_DIM), np.float16)
    with ProcessPoolExecutor(workers) as ex:
        for j, w in enumerate(ex.map(_call, jobs, chunksize=2)):
            emb[j] = embed(enc, w, bs=64).reshape(N_CH, 2, C.EMB_DIM).transpose(1, 0, 2)
            if j % 200 == 0:
                print(f"  {j}/{len(jobs)} calls", flush=True)
        bgs = [_rel(b) for b in pools(species)["train"].backgrounds]
        nt = np.stack([embed(enc, w, bs=64) for w in ex.map(_nontarget, [(c, bgs, n, tr) for c in range(N_CH)])]).astype(np.float16)
    split, ind, path = map(np.array, zip(*rows))
    np.savez(run / "emb_cache.npz", emb=emb[:, 0], overlap=emb[:, 1], nontarget=nt,
             channel_id=np.tile(np.arange(N_CH), (len(jobs), 1)), individual=ind, path=path, split=split, trim_s=tr)
    print(f"{run / 'emb_cache.npz'}: {len(jobs)} calls x {N_CH} channels (+ overlap), {N_CH} x {NT} non-target", flush=True)


class Cache:
    def __init__(self, run: Path):
        z = np.load(Path(run) / "emb_cache.npz")
        self.emb, self.ovl, self.nt = (z[k].astype(np.float32) for k in ("emb", "overlap", "nontarget"))
        self.split, self.ind, self.path = z["split"], z["individual"], z["path"]
        self.calls = {s: {} for s in np.unique(self.split)}
        for j, (s, i) in enumerate(zip(self.split, self.ind)):
            self.calls[s].setdefault(i, []).append(j)

    def draw(self, split: str, n_ind: int, rng: np.random.Generator, max_calls: int = 512) -> np.ndarray:
        idx = [j for _, j in draw_calls(Pool(self.calls[split], []), n_ind, rng)]
        if len(idx) > max_calls:
            idx = list(rng.choice(idx, max_calls, replace=False))
        return np.array(idx, int)

    def aviary_set(self, split: str, n_ind: int, rng: np.random.Generator, contam: bool = False,
                   max_calls: int = 512, ch: int | None = None) -> tuple[np.ndarray, int]:
        """synth.aviary_set on cached embeddings: same call draw, one channel id for the whole set.
        contam: WP-203 impurity as in sets.perturb (wp203)."""
        idx = self.draw(split, n_ind, rng, max_calls)
        heard = len(set(self.ind[idx]))
        c = int(rng.integers(N_CH)) if ch is None else ch
        e = self.emb[idx, c]
        if contam:
            ov = rng.random(len(idx)) < P_OVERLAP
            e = np.where(ov[:, None], self.ovl[idx, c], e)
            x = NONTARGET_PER_CALL * len(idx)
            k = int(x) + (rng.random() < x - int(x))
            e = np.concatenate([e, self.nt[c, rng.choice(NT, k, replace=k > NT)]])
        return e, heard


def compare(species: str, run: Path, n_sets: int = 64):
    """WP-002 check: the same 64 val compositions (calls + channel id) once from the cache, once
    rendered from audio (same channel parameters, fresh backgrounds and offsets). Counters and
    clustering must not tell them apart."""
    import sets as S
    from train import embed, load_encoder
    cache, chs = Cache(run), channels()
    enc = load_encoder(species, run / "encoder.pt")
    p = pools(species)["val"]
    bgs = [_rel(b) for b in p.backgrounds]
    n, tr = int(C.SPECIES[species]["win_s"] * C.SR), S.trim_s(species)
    lo, hi = C.SPECIES[species]["n_range"]
    rows = []
    est = S.counters(run)
    fitted = json.load(open(run / "cluster.json"))
    import cluster
    for i in range(n_sets):
        rng = np.random.default_rng([2002, 99, i])
        n_ind = int(round(np.exp(rng.uniform(np.log(lo), np.log(min(hi, len(p.calls)))))))
        c = int(rng.integers(N_CH))
        idx = cache.draw("val", n_ind, np.random.default_rng([2002, 98, i]))
        heard, e_c = len(set(cache.ind[idx])), cache.emb[idx, c]
        e_a = [embed(enc, np.stack([render_item(dict(kind="call", path=str(q), bg=bgs[rng.integers(len(bgs))]), chs[c], n,
                                                 rng, tr) for q in cache.path[idx]])) for _ in range(2)]
        for src, e in (("cache", e_c), ("audio", e_a[0]), ("audio2", e_a[1])):      # audio2: render-noise floor
            r = dict(set=i, src=src, n_true=heard, n_calls=len(e))
            r.update({k: cluster.METHODS[v["fn"]][0](e, v["param"]) for k, v in fitted.items()})
            r.update({k: f(e) for k, f in est.items()})
            rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(run / "cache_check.csv", index=False)
    meth = [k for k in t.columns if k not in ("set", "src", "n_true", "n_calls")]
    s = pd.DataFrame({m: {src: (g[m] - g.n_true).abs().mean() for src, g in t.groupby("src")} for m in meth}).T
    w = {src: g.set_index("set")[meth] for src, g in t.groupby("src")}
    s["rel_diff"] = (s.cache - s.audio) / s.audio
    s["rel_diff_audio2"] = (s.audio2 - s.audio) / s.audio                            # same, two audio renders
    s["mean_abs_d_cache_audio"] = (w["cache"] - w["audio"]).abs().mean()
    s["mean_abs_d_audio2_audio"] = (w["audio2"] - w["audio"]).abs().mean()
    s = s.round(3).assign(label="explorativ (Tor 1 grenzwertig)")
    s.to_csv(run / "cache_check_summary.csv")
    print(s)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build", "compare"])
    ap.add_argument("--species", default="hadada")
    ap.add_argument("--run", default=None)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    run = Path(a.run) if a.run else C.RESULTS / a.species
    build(a.species, run, a.workers) if a.what == "build" else compare(a.species, run)


if __name__ == "__main__":
    sys.exit(main())
