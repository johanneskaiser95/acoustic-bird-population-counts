#!/usr/bin/env python3
"""Reference encoder input (WP-S-09): the individual condition comes from audio, as in zero-shot TTS, not from a free
per-recording parameter (WP-S-02's table never left its initialisation).

Reference of a call = mean PERCH v2 embedding of 1-4 OTHER calls of the same Xeno-Canto recording; the model learns
only the projection to IND_DIM (model.UNet(ref_dim=...)). PERCH is frozen, so its embeddings are computed once.

    $PY reference.py embed     PERCH v2 embedding of every snippet (all splits; test/inat are the voice-clone references
                               of generate.py test)                        -> data/data_gen/perch_cache/emb.npy (N x 1536, f16)
    CUDA_VISIBLE_DEVICES=0 $PY reference.py diag     does the projection carry identity, does the output follow it
                                                     -> data_gen/archive/results/reference_diag.csv
"""
from __future__ import annotations
import argparse, os
import numpy as np, pandas as pd
import config as C

CACHE = C.WORK / "perch_cache"
MAX_REF = 4


def perch():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    from perch_hoplite.zoo import model_configs
    import tensorflow as tf
    return model_configs.load_model_by_name("perch_v2_gpu" if tf.config.list_physical_devices("GPU") else "perch_v2_cpu")


def embed() -> None:
    """row i of emb.npy = snippet i of snippets.parquet / waves.npy (the call at the start of a 5 s window, as metrics.py)"""
    model = perch()
    waves = np.load(C.WORK / "waves.npy", mmap_mode="r")
    CACHE.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(CACHE / "emb.tmp.npy", "w+", np.float16, (len(waves), 1536))
    for k in range(0, len(waves), 64):
        x = np.zeros((min(64, len(waves) - k), 1, 5 * C.SR), np.float32)
        x[:, 0, :C.CANVAS] = waves[k:k + 64].astype(np.float32) / 32767
        out[k:k + len(x)] = np.asarray(model.batch_embed(x).embeddings).reshape(len(x), -1, 1536).mean(1)
        if k % 6400 == 0:
            print(f"  {k}/{len(waves)}", flush=True)
    out.flush(); del out
    (CACHE / "emb.tmp.npy").rename(CACHE / "emb.npy")


def load_emb() -> np.ndarray:
    return np.load(CACHE / "emb.npy")


class Refs:
    """calls per recording, to draw reference sets of other calls of the same recording"""
    def __init__(self, d: pd.DataFrame):
        self.calls = {r: g.to_numpy() for r, g in d.groupby("recording").groups.items()}

    def draw(self, rows: pd.DataFrame, rng: np.random.Generator, n_sets: int = 2, k: int | None = None):
        """per row and set: up to k (default 1-4 at random) other calls of its recording (sets disjoint while the recording allows).
        -> idx (n_sets, B, MAX_REF) snippet indices, mask (n_sets, B, MAX_REF), on (B,) = the recording has another call"""
        B = len(rows)
        idx = np.zeros((n_sets, B, MAX_REF), np.int64); mask = np.zeros((n_sets, B, MAX_REF), bool); on = np.zeros(B, bool)
        for b, (i, rec) in enumerate(zip(rows.index, rows.recording)):
            other = self.calls[rec][self.calls[rec] != i]
            if not len(other):
                continue
            on[b] = True
            perm = rng.permutation(other)
            for s in range(n_sets):
                n = k or int(rng.integers(1, MAX_REF + 1))
                pool = perm if len(perm) >= n else rng.permutation(other)
                pick, perm = pool[:n], pool[n:]
                idx[s, b, :len(pick)], mask[s, b, :len(pick)] = pick, True
        return idx, mask, on


def mean_ref(emb, idx, mask):
    """masked mean of cached embeddings (torch tensors on one device)"""
    m = mask.float()[..., None]
    return (emb[idx].float() * m).sum(-2) / m.sum(-2).clamp_min(1)


_EMB = None


def project(net, sets) -> np.ndarray:
    """16-d vectors of reference sets, each an array of up to MAX_REF snippet indices (generation, not training)"""
    import torch
    global _EMB
    _EMB = load_emb() if _EMB is None else _EMB
    m = torch.from_numpy(np.stack([_EMB[np.asarray(s)].astype(np.float32).mean(0) for s in sets]))
    with torch.no_grad():
        return net.ref_enc(m.to(next(net.parameters()).device)).float().cpu().numpy()


def clone_sets(d: pd.DataFrame, targets, rng: np.random.Generator) -> list:
    """per target snippet: up to MAX_REF other calls of its recording (empty if it has none) -- the voice-clone reference"""
    refs = Refs(d)
    out = []
    for i in targets:
        o = refs.calls[d.recording[i]]
        o = o[o != i]
        out.append(rng.permutation(o)[:MAX_REF])
    return out


# ---------------------------------------------------------------- diagnostics
def diag() -> pd.DataFrame:
    """(1) the 16-d vectors: spread between recordings vs inside one (two disjoint reference sets), retrieval of the
    recording from its second set, val recordings; the untrained projection as the control (it varies too, because its
    input varies). (2) the generator output: same condition + noise, references of two different recordings vs two sets
    of the same recording vs no reference; S-02 moved the output by 0.003 with an ordinary call-to-call spec_l1 0.1-0.2."""
    import torch, model as M, generate as Gn
    from train import cond_tensors
    dev = torch.device("cuda")
    net, ck = Gn.load_net("cfm_ref")
    d = Gn.table(); emb = torch.from_numpy(load_emb()).to(dev)
    va = d[d.split == "val"]; n = va.recording.value_counts()
    va = va[va.recording.isin(n[n >= 9].index)]                  # 1 target + two disjoint sets of 4
    rng = np.random.default_rng(0)
    one = va.groupby("recording").sample(1, random_state=0)
    idx, mask, _ = Refs(va).draw(one, rng, k=MAX_REF)
    idx, mask = torch.from_numpy(idx).to(dev), torch.from_numpy(mask).to(dev)
    rows = []
    fresh = M.UNet(ref_dim=1536).to(dev).eval()
    for tag, m in (("trained", net), ("untrained", fresh)):
        with torch.no_grad():
            z = [m.ref_enc(mean_ref(emb, idx[s], mask[s])).float() for s in range(2)]
        zn = [torch.nn.functional.normalize(v, dim=1) for v in z]
        sim = zn[0] @ zn[1].T
        same, diff = sim.diag().mean().item(), sim[~torch.eye(len(sim), dtype=bool, device=dev)].mean().item()
        l2_same = (z[0] - z[1]).norm(dim=1).mean().item()
        l2_diff = torch.cdist(z[0], z[1])[~torch.eye(len(sim), dtype=bool, device=dev)].mean().item()
        rows.append(dict(model=tag, what="vector", recordings=len(one), dim_sd=z[0].std(0).mean().item(),
                         cos_same=same, cos_diff=diff, l2_same=l2_same, l2_diff=l2_diff,
                         retrieval_top1=(sim.argmax(1) == torch.arange(len(sim), device=dev)).float().mean().item()))
    # output: per val recording one condition (its target call) and one starting noise, only the individual changes;
    # spec L1 over the call frames. cfm_ind (S-02) with the same draws as the control.
    st = np.array([ck["stats"][s] for s in one.species])
    voice = np.stack([(np.log(one.voice_f) - st[:, 0]) / st[:, 1], (np.log(one.voice_bw) - st[:, 2]) / st[:, 3]], 1)
    sp, ct, dur, v = cond_tensors(one, voice, dev)
    noise = torch.randn((len(one), 1, C.F_BINS, C.T_FRAMES), generator=torch.Generator().manual_seed(0))
    off = torch.zeros(len(sp), dtype=torch.bool, device=dev)
    pos = np.arange(len(one))
    other = torch.from_numpy(pd.Series(pos).groupby(one.species.to_numpy()).transform(lambda x: np.roll(x.to_numpy(), 1))
                             .to_numpy()).to(dev)     # another recording of the same species
    fr = torch.from_numpy(Gn.frames(one.duration.to_numpy())).to(dev)
    tmask = (torch.arange(C.T_FRAMES, device=dev)[None] < fr[:, None]).float()[:, None, None]

    def gen(m, ind, on, seed=None):
        nz = noise if seed is None else torch.randn(noise.shape, generator=torch.Generator().manual_seed(seed))
        out = []
        for k in range(0, len(sp), 32):
            j = slice(k, k + 32)
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                out.append(M.sample(m, "cfm", m.cond(sp[j], ct[j], dur[j], v[j], off[j], ind=ind[j], ind_on=on[j]),
                                    m.cond(sp[j], ct[j], dur[j], v[j], ~off[j], ind=ind[j], ind_on=on[j]), guidance=2.0, noise=nz[j]).float())
        return torch.cat(out)

    def l1(x, y):
        return (((x - y).abs() * tmask).sum((1, 2, 3)) / (tmask.sum((1, 2, 3)) * C.F_BINS)).mean().item()

    def draws(m, ck, seed):
        r = np.random.default_rng(seed)
        return torch.from_numpy(np.stack([Gn.draw_individual(ck, s, r) for s in one.species])).to(dev)
    with torch.no_grad():
        z = [net.ref_enc(mean_ref(emb, idx[s], mask[s])) for s in range(2)]
    base = gen(net, z[0], ~off)
    rows.append(dict(model="cfm_ref", what="output", recordings=len(one), clone_same_recording=l1(base, gen(net, z[1], ~off)),
                     clone_other_recording=l1(base, gen(net, z[0][other], ~off)), no_reference=l1(base, gen(net, z[0], off)),
                     two_draws=l1(gen(net, draws(net, ck, 1), ~off), gen(net, draws(net, ck, 2), ~off)),
                     other_noise=l1(base, gen(net, z[0], ~off, seed=99))))
    ind_net, ind_ck = Gn.load_net("cfm_ind")
    a0 = gen(ind_net, draws(ind_net, ind_ck, 1), ~off)
    rows.append(dict(model="cfm_ind", what="output", recordings=len(one), two_draws=l1(a0, gen(ind_net, draws(ind_net, ind_ck, 2), ~off)),
                     no_reference=l1(a0, gen(ind_net, draws(ind_net, ind_ck, 1), off)),
                     other_noise=l1(a0, gen(ind_net, draws(ind_net, ind_ck, 1), ~off, seed=99))))
    r = pd.DataFrame(rows).round(4)
    r.to_csv(C.RESULTS / "reference_diag.csv", index=False)
    print(r.T.to_string())
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["embed", "diag"])
    {"embed": embed, "diag": diag}[ap.parse_args().step]()
