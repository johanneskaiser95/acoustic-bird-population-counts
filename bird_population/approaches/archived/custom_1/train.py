#!/usr/bin/env python3
"""Train both stages for one species.

    ./train.py encoder --species hadada [--out results/hadada/seed0] [--merge-sessions]
                       [--loss aam|supcon|triplet] [--bands 4000-10000,500-4000] [--core 500-4000]
                       [--no-descriptors] [--trim-s 0.1] [--pool single|nonflock]
                                            -> <out>/encoder.pt, encoder_log.csv, args.json
    ./train.py counter --species hadada [--contam]  -> results/hadada/counter[_contam].pt, *_log.csv

encoder  AAM-softmax over pseudo-individuals, P x K batches, per-call random
         channel. Validation = verification EER on held-out recordings (fixed
         draw 1234, which also picks the checkpoint) and ctrl_eer (WP-302): the
         same EER on call-free stretches of the same recordings. If recordings
         separate without a bird, the encoder has learned microphone and room.
         Unbiased numbers for a checkpoint: reference_encoders.py trained.
counter  encoder frozen; cached synthetic aviaries (cache.py) with N ~ log-uniform
         over n_range; SetCounter on log N, checkpoint by MAE on the fixed val sets
         (sets.py). The clustering parameters come from sets.py calibrate.
"""
from __future__ import annotations
import argparse, csv, json, sys, zlib
from functools import lru_cache
from pathlib import Path
import numpy as np, soundfile as sf, torch, torch.nn.functional as F
import config as C
from model import LOSSES, CallEncoder, SetCounter
from synth import Pool, apply_channel, encoder_batch, fit, load, random_channel, trim

DEV = "cuda" if torch.cuda.is_available() else "cpu"
VAL_SEED = 1234


def pairs(e: np.ndarray, y: np.ndarray):
    iu = np.triu_indices(len(y), 1)
    return (e @ e.T)[iu], y[iu[0]], y[iu[1]]


def eer_pairs(sc: np.ndarray, same: np.ndarray, w: np.ndarray | None = None) -> float:
    """Exact EER over pair scores; w: pair weights (bootstrap over individuals)."""
    w = np.ones(len(sc)) if w is None else w
    o = np.argsort(-sc, kind="stable")
    ws, wd = (w * same)[o], (w * ~same)[o]
    far, frr = np.cumsum(wd) / wd.sum(), 1 - np.cumsum(ws) / ws.sum()
    i = np.argmin(np.abs(far - frr))
    return float((far[i] + frr[i]) / 2)


def eer(e: np.ndarray, y: np.ndarray) -> float:
    sc, a, b = pairs(e, y)
    return eer_pairs(sc, a == b)


def val_batch(pool: Pool, n: int, seed: int = VAL_SEED, K: int = 4, trim_s: float | None = None):
    """All val pseudo-individuals x K calls, fresh channel per call (WP-301 protocol)."""
    ids = list(pool.calls)
    return encoder_batch(pool, ids, len(ids), K, n, np.random.default_rng(seed), trim_s)


CTRL_SEGS = 4


@lru_cache(maxsize=None)
def quiet_windows(species: str, rec: str, snippets: tuple[str, ...], n: int, k: float = 3.0,
                  pool: str | None = None) -> tuple:
    """WP-302: up to CTRL_SEGS call-free windows of n samples from source recording rec. Call-free =
    mean core-band level below the recording median, no frame above median + k robust SD (the
    count.events threshold), no overlap (+-0.1 s) with any of its snippets, no digital silence.
    pool: snippet folder under data/ (default the species' XC pool; WP-310 passes the iNat one)."""
    pool = pool or C.SPECIES[species]["pool"]
    x, sr = sf.read(C.DATA / pool.split("/")[0] / "wav32" / Path(pool).name / f"{rec}.wav", dtype="float32",
                    always_2d=True)
    assert sr == C.SR, (rec, sr)
    x, H = x.mean(1), 2 * C.HOP
    if len(x) < n + C.N_FFT:
        return ()
    f = np.fft.rfftfreq(C.N_FFT, 1 / C.SR)
    lo, hi = C.SPECIES[species]["bands"][0]
    sel, win = (f >= lo) & (f <= hi), np.hanning(C.N_FFT).astype(np.float32)
    fr = np.lib.stride_tricks.sliding_window_view(x, C.N_FFT)[::H]
    e = np.concatenate([10 * np.log10((np.abs(np.fft.rfft(fr[i:i + 4096] * win, axis=1))[:, sel] ** 2).sum(1) + 1e-12)
                        for i in range(0, len(fr), 4096)])
    e = np.convolve(np.pad(e, 2, mode="edge"), np.ones(5) / 5, "valid")
    med = np.median(e)
    thr = med + k * 1.4826 * np.median(np.abs(e - med))
    busy = []                                                                         # snippet spans in samples
    for p in snippets:
        s_ms, a = Path(p).stem.rsplit("_", 2)[1:]
        s = int(s_ms) * C.SR // 1000 + int(a)
        busy.append((s - C.SR // 10, s + len(load(p)) + C.SR // 10))
    W, ok = n // H, []
    for i in range(0, len(e) - W + 1, 10):
        a, b = i * H, i * H + n
        if (e[i:i + W].mean() < med and e[i:i + W].max() <= thr and not any(u < b and v > a for u, v in busy)
                and np.mean(np.abs(x[a:b]) < 1e-7) < 0.01):
            ok.append(i)
    rng, got = np.random.default_rng(zlib.crc32(rec.encode())), []
    for i in rng.permutation(ok):
        if all(abs(int(i) - j) >= W for j in got):
            got.append(int(i))
        if len(got) == CTRL_SEGS:
            break
    return tuple(x[j * H:j * H + n].copy() for j in sorted(got))


def control_batch(species: str, pool: Pool, n: int, seed: int = VAL_SEED, channel: bool = True, full: bool = False,
                  src: str | None = None, trim_s: float | None = None):
    """Call-free windows of the val recordings, label = recording. full=False: cut to the length of one
    of the recording's snippets, faded and zero-padded like them, so the encoder sees a val call minus
    the bird. channel: fresh random channel per segment, as in the val batch; else peak-normalised only.
    trim_s: cut to the stretch +- trim_s like a trimmed call (synth.trim)."""
    rng, wav, y = np.random.default_rng(seed), [], []
    for i, rec in enumerate(pool.calls):
        segs = quiet_windows(species, rec, tuple(pool.calls[rec]), n, pool=src)
        if len(segs) < 2:
            continue
        for s in segs:
            if not full:
                s = fit(s, min(n, len(load(pool.calls[rec][rng.integers(len(pool.calls[rec]))]))), rng).copy()
                r = np.linspace(0, 1, min(C.SR // 200, len(s) // 2), dtype=np.float32)   # 5 ms fade, as the snippets
                s[:len(r)] *= r; s[len(s) - len(r):] *= r[::-1]
                s = fit(s, n, rng)
            wav.append(trim(apply_channel(s, random_channel(rng), pool.background(n, rng), rng) if channel
                            else (s / (np.abs(s).max() + 1e-6) * 0.5).astype(np.float32), s, trim_s))
            y.append(i)
    return np.stack(wav), np.array(y)


@torch.no_grad()
def embed(enc: CallEncoder, wav: np.ndarray, bs: int = 64) -> np.ndarray:                  # 256 held 12 GB (allocator)
    enc.eval()
    return torch.cat([enc(torch.from_numpy(wav[i:i + bs]).to(DEV)).cpu() for i in range(0, len(wav), bs)]).numpy()


class Batches(torch.utils.data.IterableDataset):
    """encoder_batch in DataLoader workers: the per-call channel (FFT, reverb) costs more than the GPU step."""
    def __init__(self, seed: int, *args, **kw):
        super().__init__()
        self.seed, self.args, self.kw = seed, args, kw

    def __iter__(self):
        w = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, w.id if w else 0])
        while True:
            yield encoder_batch(*self.args, rng=rng, **self.kw)


def train_pool(species: str, variant: str, merge_sessions: bool) -> Pool:
    """WP-802: custom_2/pools.py filters the train pool by recording regime (single, nonflock, flock, ...);
    val is never filtered (hadada: all 22 val recordings are `single`, so it is the common val set)."""
    if variant == "all":
        return Pool.build(species, "train", merge_sessions=merge_sessions)
    import importlib.util                                                                # custom_1 has its own pools.py
    spec = importlib.util.spec_from_file_location("c2_pools", C.HERE.parents[1] / "archived/custom_2/pools.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.build(species, variant, "train", merge_sessions=merge_sessions)


def train_encoder(a):
    sp = C.SPECIES[a.species]
    out = Path(a.out) if a.out else C.RESULTS / a.species; out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(out / "args.json", "w"), indent=2)
    torch.manual_seed(a.seed)
    tr, va = train_pool(a.species, getattr(a, "pool", "all"), a.merge_sessions), Pool.build(a.species, "val")
    ids = list(tr.calls)
    print(f"{a.species}: {len(ids)} train / {len(va.calls)} val pseudo-individuals", flush=True)
    n = int(sp["win_s"] * C.SR)
    bands = [tuple(map(int, b.split("-"))) for b in a.bands.split(",")] if a.bands else sp["bands"]
    core = tuple(map(int, (a.core or "%d-%d" % tuple(sp["bands"][0])).split("-")))     # descriptor band
    enc = CallEncoder(bands, use_descriptors=not a.no_descriptors, core=core).to(DEV)
    head = (LOSSES[a.loss](len(ids)) if a.loss == "aam" else LOSSES[a.loss]()).to(DEV)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=a.lr, weight_decay=1e-4)
    fixed = {"val_eer": val_batch(va, n, VAL_SEED, a.K, a.trim_s),                      # fixed val batches
             "ctrl_eer": control_batch(a.species, va, n, VAL_SEED, channel=True, trim_s=a.trim_s),
             "ctrl_eer_orig": control_batch(a.species, va, n, VAL_SEED, channel=False, trim_s=a.trim_s)}
    batches = iter(torch.utils.data.DataLoader(Batches(a.seed, tr, ids, a.P, a.K, n, trim_s=a.trim_s), batch_size=None,
                                               num_workers=a.workers, prefetch_factor=4 if a.workers else None))
    best, flat = 1.0, 0
    with open(out / "encoder_log.csv", "w", newline="") as f:
        log = csv.writer(f); log.writerow(["epoch", "loss", *fixed])
        for ep in range(a.epochs):
            enc.train(); tot = 0.0
            for _ in range(a.steps):
                w, y = next(batches)
                loss = head(enc(w.to(DEV), augment=True), y.to(DEV))
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(enc.parameters(), 5.0); opt.step(); tot += loss.item()
            m = {k: eer(embed(enc, w), y) for k, (w, y) in fixed.items()}
            log.writerow([ep, tot / a.steps, *m.values()]); f.flush()
            print(f"ep {ep:3d} loss {tot / a.steps:.3f} " + " ".join(f"{k} {v:.3f}" for k, v in m.items()), flush=True)
            if (v := m["val_eer"]) < best:
                best, flat = v, 0
                torch.save({"state": enc.state_dict(), "bands": bands, "core": core, "loss": a.loss, "trim_s": a.trim_s,
                            "use_descriptors": not a.no_descriptors, "epoch": ep, **m}, out / "encoder.pt")
            elif (flat := flat + 1) >= a.patience:
                break


def load_encoder(species: str, path: str | Path | None = None) -> CallEncoder:
    ck = torch.load(path or C.RESULTS / species / "encoder.pt", map_location=DEV)
    enc = CallEncoder(ck["bands"], ck["use_descriptors"], core=ck.get("core")).to(DEV)
    enc.load_state_dict(ck["state"]); enc.eval()
    return enc


def sample_n(rng, lo, hi) -> int:
    return int(round(np.exp(rng.uniform(np.log(lo), np.log(hi)))))


def train_counter(a):
    """SetCounter on cached synthetic aviaries of the train pool (cache.py, WP-002); checkpoint = best MAE
    on the fixed val sets (sets.py, WP-401). --contam: WP-203 impurity in training and val sets
    -> counter_contam.pt. Clustering parameters: sets.py calibrate."""
    import time
    from cache import Cache
    import sets as S
    sp = C.SPECIES[a.species]
    out = Path(a.out) if a.out else C.RESULTS / a.species
    rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    cache = Cache(out)
    lo, hi = sp["n_range"]
    hi_tr = min(hi, len(cache.calls["train"]))
    if hi_tr < hi:
        print(f"warning: only {hi_tr} pseudo-individuals, n_range capped", flush=True)
    val, meta = S.load_emb(out, S.cond_key("val", contam="wp203" if a.contam else "none"))
    name = "counter_contam" if a.contam else "counter"
    net = SetCounter().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    best, tt = float("inf"), 0.0
    with open(out / f"{name}_log.csv", "w", newline="") as f:
        log = csv.writer(f); log.writerow(["step", "loss", "val_mae", "ms_per_step"])
        for step in range(a.steps):
            t1 = time.perf_counter()
            net.train()
            batch = [cache.aviary_set("train", sample_n(rng, lo, hi_tr), rng, a.contam, a.max_calls) for _ in range(a.bs)]
            m = max(len(e) for e, _ in batch)
            E = torch.zeros(a.bs, m, C.EMB_DIM); mask = torch.ones(a.bs, m, dtype=torch.bool)
            for i, (e, _) in enumerate(batch):
                E[i, :len(e)] = torch.from_numpy(e); mask[i, :len(e)] = False
            t = torch.log(torch.tensor([h for _, h in batch], dtype=torch.float32))
            loss = F.mse_loss(net(E.to(DEV), mask.to(DEV)), t.to(DEV))
            opt.zero_grad(); loss.backward(); opt.step()
            if DEV == "cuda":
                torch.cuda.synchronize()
            tt += time.perf_counter() - t1                                           # training step only (WP-002)
            if step % a.eval_every == 0 or step == a.steps - 1:
                ms = tt / (step + 1) * 1000
                net.eval()
                with torch.no_grad():
                    p = [float(torch.exp(net(torch.from_numpy(e)[None].to(DEV)))) for e in val]
                v = float(np.mean(np.abs(np.array(p) - meta.n_true.to_numpy())))
                log.writerow([step, loss.item(), v, round(ms, 2)]); f.flush()
                print(f"step {step:5d} loss {loss.item():.4f} val MAE {v:.2f} ({ms:.1f} ms/step)", flush=True)
                if v < best:
                    best = v; torch.save(net.state_dict(), out / f"{name}.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["encoder", "counter"])
    ap.add_argument("--species", required=True, choices=[s for s, v in C.SPECIES.items() if v["pool"]])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="run folder (default results/<species>)")
    ap.add_argument("--merge-sessions", action="store_true", help="encoder: one train label per recordist+day+place")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--P", type=int, default=32)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--no-descriptors", action="store_true")
    ap.add_argument("--loss", default="aam", choices=list(LOSSES), help="encoder: WP-309")
    ap.add_argument("--bands", help="encoder: lo-hi[,lo-hi...] Hz instead of config bands (WP-308)")
    ap.add_argument("--core", help="encoder: lo-hi Hz descriptor band (default config core band)")
    ap.add_argument("--trim-s", type=float, help="encoder: windows = call +- trim_s, zero outside, like count.py")
    ap.add_argument("--workers", type=int, default=6, help="encoder: batch-building processes")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max-calls", type=int, default=512)
    ap.add_argument("--contam", action="store_true", help="counter: WP-203 impure windows in training and val")
    ap.add_argument("--pool", default="all", help="encoder: custom_2/pools.py regime variant of the train pool (WP-802)")
    ap.add_argument("--eval-every", type=int, default=100)
    a = ap.parse_args()
    (train_encoder if a.stage == "encoder" else train_counter)(a)


if __name__ == "__main__":
    sys.exit(main())
