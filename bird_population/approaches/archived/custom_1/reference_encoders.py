#!/usr/bin/env python3
"""Untrained reference encoders (WP-301), the channel control (WP-302) and the
same scoring for trained checkpoints (WP-304/305).

A voice encoder's EER means nothing on its own: generic features already
separate recordings, partly by the bird, partly by microphone, room and the
other animals in the background. So every encoder is scored on the same draws
of the val recordings: val EER on their calls, ctrl EER on call-free stretches
of the same recordings (train.control_batch), each with a bootstrap over
individuals. Draw 1234 picks the trained checkpoints, so it is reported but the
go/no-go numbers are the mean over DRAWS.

    ./reference_encoders.py refs --species hadada flamingo  -> results/eer_reference.csv, eer_control.csv
    ./reference_encoders.py trained results/hadada/seed0 ... -> results/eer_trained.csv (row per run and
                                                                eval trim), <run>/boot_reps*.npz
    ./reference_encoders.py ablation                        -> results/ablation_{loss,bands,descriptors}.csv
    ./reference_encoders.py cross [--refs] [runs ...]       -> results/eer_cross_portal.csv (WP-310)
    ./reference_encoders.py regime                          -> results/regime_encoder_eer.csv (WP-802)

Ablations (WP-307-309) compare seed means; the CI of a difference is a paired
bootstrap: every run of a species is scored on the same 1,000 resamples of the
val individuals. The cross-portal test (WP-310) scores XC-trained encoders on
all iNaturalist recordings with >= MIN_CALLS_PER_IND calls, same protocol.

A random       CallEncoder, untrained (seed 0)
B mfcc         MFCC(20) mean+std over the window, z-normalised over the set
C perch        PERCH v2 via perch_hoplite, the model aria-inference loads (1536-d); the 1.5 s window
               is centred in PERCH's 5 s input with zeros; own CPU process, TF next to torch on
               the shared GPU is not worth the trouble
D descriptors  the 8 CallEncoder descriptors (core band), z-normalised
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd, torch
import config as C
from model import BandFrontend, CallEncoder
from synth import Pool
from train import VAL_SEED, control_batch, embed, eer, eer_pairs, load_encoder, pairs, val_batch

DRAWS = range(2000, 2010)
SETS = {"val": None, "ctrl": (True, False), "ctrl_orig": (False, False),       # (channel, full 1.5 s window)
        "ctrl_full": (True, True), "ctrl_orig_full": (False, True)}
B = 1000


def portal_pool(species: str) -> Pool:
    """Second portal (iNaturalist): every recording with >= MIN_CALLS_PER_IND calls is one individual;
    none was seen in training. Backgrounds as for the XC val pool."""
    sp = C.SPECIES[species]
    df = pd.read_csv(C.DATA / sp["val_pool"] / "snippets.csv")
    n = df.groupby("recording").size()
    df = df[df.recording.isin(n.index[n >= C.MIN_CALLS_PER_IND])]
    root = C.DATA / sp["val_pool"].split("/")[0]
    calls = df.groupby("recording").path.apply(lambda p: [str(root / x) for x in p]).to_dict()
    return Pool(calls, Pool.build(species, "val").backgrounds)


def eval_sets(species: str, trim_s: float | None = None, portal: str = "xc",
              only: tuple[str, ...] = tuple(SETS)) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    va = Pool.build(species, "val") if portal == "xc" else portal_pool(species)
    src, n = None if portal == "xc" else C.SPECIES[species]["val_pool"], int(C.SPECIES[species]["win_s"] * C.SR)
    make = lambda s, seed: (val_batch(va, n, seed, trim_s=trim_s) if SETS[s] is None
                            else control_batch(species, va, n, seed, *SETS[s], src=src, trim_s=trim_s))
    return {s: [make(s, seed) for seed in (VAL_SEED, *DRAWS)] for s in only}      # index 0 = draw 1234


def l2(z: np.ndarray) -> np.ndarray:
    return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)


def znorm(z: np.ndarray) -> np.ndarray:
    return l2((z - z.mean(0)) / (z.std(0) + 1e-8))


def mfcc(w: np.ndarray) -> np.ndarray:
    import librosa
    m = librosa.feature.mfcc(y=w, sr=C.SR, n_mfcc=20, n_fft=C.N_FFT, hop_length=C.HOP)       # (N, 20, T)
    return znorm(np.concatenate([m.mean(2), m.std(2)], 1))


def descriptors(species: str):
    fe = BandFrontend(C.SPECIES[species]["bands"])
    return lambda w: znorm(torch.cat([fe.descriptors(fe.spec(torch.from_numpy(w[i:i + 256])))
                                      for i in range(0, len(w), 256)]).numpy())


def random_encoder(species: str):
    torch.manual_seed(0)
    enc = CallEncoder(C.SPECIES[species]["bands"]).to("cuda" if torch.cuda.is_available() else "cpu")
    return lambda w: embed(enc, w)


def perch_many(ws: list[np.ndarray]) -> list[np.ndarray]:
    """All sets in one PERCH process (loading takes longer than 1,000 windows)."""
    with tempfile.TemporaryDirectory() as d:
        np.save(f"{d}/in.npy", np.concatenate(ws))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TF_CPP_MIN_LOG_LEVEL="2")
        subprocess.run([sys.executable, __file__, "_perch", f"{d}/in.npy", f"{d}/out.npy"], check=True, env=env)
        e = l2(np.load(f"{d}/out.npy"))
    return np.split(e, np.cumsum([len(w) for w in ws])[:-1])


def _perch(src: str, dst: str):
    from perch_hoplite.zoo import model_configs
    m = model_configs.load_model_by_name("perch_v2_cpu")
    w = np.load(src, mmap_mode="r")
    L = int(m.window_size_s * m.sample_rate)
    out = []
    for i in range(0, len(w), 64):
        x = np.zeros((len(w[i:i + 64]), L), np.float32)
        o = (L - w.shape[1]) // 2
        x[:, o:o + w.shape[1]] = w[i:i + 64]
        out.append(np.asarray(m.batch_embed(x).embeddings).reshape(len(x), -1))
        print(f"perch {i + len(x)}/{len(w)}", end="\r", flush=True)
    np.save(dst, np.concatenate(out).astype(np.float32))


def boot(draws: list[tuple[np.ndarray, np.ndarray]], seed: int = 0) -> dict:
    """draws: (embeddings, labels) over the same individuals. EER = mean over draws. CI: resample
    individuals with replacement (same resample in every draw); a same-pair weighs w_a, a different
    pair w_a * w_b, pairs between copies of one individual do not exist."""
    labs = np.unique(np.concatenate([y for _, y in draws]))
    W = np.random.default_rng(seed).multinomial(len(labs), np.full(len(labs), 1 / len(labs)), size=B).astype(float)
    point, reps = [], np.zeros(B)
    for e, y in draws:
        sc, a, b = pairs(e, y)
        o = np.argsort(-sc, kind="stable")
        ia, ib, same = np.searchsorted(labs, a[o]), np.searchsorted(labs, b[o]), (a == b)[o]
        point.append(eer_pairs(sc, a == b))
        for j in range(0, B, 100):
            w = np.where(same, W[j:j + 100, ia], W[j:j + 100, ia] * W[j:j + 100, ib])
            far = np.cumsum(w * ~same, 1) / (w * ~same).sum(1, keepdims=True)
            frr = 1 - np.cumsum(w * same, 1) / (w * same).sum(1, keepdims=True)
            i = np.argmin(np.abs(far - frr), 1)
            r = np.arange(len(i))
            reps[j:j + 100] += (far[r, i] + frr[r, i]) / 2
    reps /= len(draws)
    return dict(eer=round(float(np.mean(point)), 4), ci_lo=round(float(np.percentile(reps, 2.5)), 4),
                ci_hi=round(float(np.percentile(reps, 97.5)), 4), eer_sd_draws=round(float(np.std(point)), 4),
                n_ind=len(labs), n_items=int(np.mean([len(y) for _, y in draws])), _reps=reps)


def score(sets: dict, emb: dict[str, list[np.ndarray]]) -> dict[str, dict]:
    """emb: set -> embeddings per draw (index 0 = draw 1234)."""
    out = {}
    for s, ds in sets.items():
        r = boot([(e, y) for e, (_, y) in zip(emb[s][1:], ds[1:])])
        r[f"eer_{VAL_SEED}"] = round(eer(emb[s][0], ds[0][1]), 4)
        out[s] = r
    return out


def refs(species: list[str]):
    rows = []
    for sp in species:
        sets = eval_sets(sp)
        flat = [w for ds in sets.values() for w, _ in ds]
        print(f"{sp}: " + ", ".join(f"{s} {len(ds[0][1])}" for s, ds in sets.items()) + f" items x {len(DRAWS) + 1} draws",
              flush=True)
        encs = {"A_random": random_encoder(sp), "B_mfcc": mfcc, "D_descriptors": descriptors(sp)}
        embs = {k: [f(w) for w in flat] for k, f in encs.items()}
        embs["C_perch"] = perch_many(flat)
        for k, e in sorted(embs.items()):
            it = iter(e)
            res = score(sets, {s: [next(it) for _ in ds] for s, ds in sets.items()})
            for s, r in res.items():
                r.pop("_reps")
                rows.append(dict(species=sp, encoder=k, set=s, **r))
                print(f"  {k:14s} {s:15s} EER {r['eer']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]", flush=True)
    t = pd.DataFrame(rows)
    t[t.set == "val"].drop(columns="set").to_csv(C.RESULTS / "eer_reference.csv", index=False)
    c = t[t.set != "val"].copy()
    c["condition"] = np.where(c.set.str.contains("orig"), "orig", "channel")
    c["segment"] = np.where(c.set.str.contains("full"), "1.5s", "snippet_len")
    c.drop(columns="set").to_csv(C.RESULTS / "eer_control.csv", index=False)


def trained(runs: list[str], eval_trim: str = "own"):
    """eval_trim 'own': val/ctrl windows cut like the run's training windows (its trim_s); 'none': uncut."""
    p = C.RESULTS / "eer_trained.csv"
    old = pd.read_csv(p) if p.exists() else None
    rows, cache = [], {}
    for run in map(Path, runs):
        a = json.load(open(run / "args.json"))
        sp, tr = a["species"], a.get("trim_s") if eval_trim == "own" else None
        if (sp, tr) not in cache:
            cache[sp, tr] = eval_sets(sp, tr)
        sets, ck = cache[sp, tr], torch.load(run / "encoder.pt", map_location="cpu")
        enc = load_encoder(sp, run / "encoder.pt")
        res = score(sets, {s: [embed(enc, w) for w, _ in ds] for s, ds in sets.items()})
        np.savez(run / f"boot_reps{'' if tr is None else '_trim'}.npz", **{s: v.pop("_reps") for s, v in res.items()})
        rid = run.resolve()
        r = dict(run=str(rid.relative_to(C.HERE) if rid.is_relative_to(C.HERE) else rid), species=sp, seed=a["seed"],
                 merge_sessions=a.get("merge_sessions", False), no_descriptors=a.get("no_descriptors", False),
                 loss=a.get("loss", "aam"), bands=a.get("bands") or "", core=a.get("core") or "",
                 trim_s=a.get("trim_s"), eval_trim_s=tr, best_epoch=ck.get("epoch"),
                 epochs_run=len(pd.read_csv(run / "encoder_log.csv")))
        for s, v in res.items():
            pre = "val" if s == "val" else s
            r.update({f"{pre}_eer": v["eer"], f"{pre}_ci_lo": v["ci_lo"], f"{pre}_ci_hi": v["ci_hi"],
                      f"{pre}_eer_{VAL_SEED}": v[f"eer_{VAL_SEED}"]})
        rows.append(r)
        print(run, {k: v for k, v in r.items() if k.endswith("_eer")}, flush=True)
    new = pd.DataFrame(rows)
    key = lambda t: t.run + "|" + pd.to_numeric(t.get("eval_trim_s", pd.Series(np.nan, index=t.index))).fillna(-1).astype(str)
    (new if old is None else pd.concat([old[~key(old).isin(key(new))], new])).to_csv(p, index=False)


# ---- ablations (WP-307-309) -------------------------------------------------------------------------------------
GATE = dict(val=0.30, ctrl=0.40, margin=0.05)
BEST_REF = {"hadada": 0.3433, "flamingo": 0.3775}                                     # eer_reference.csv, WP-301
ABLATIONS = {                                                                          # file -> (species, base, variants)
    "loss": [("hadada", "merge_seed", ["loss_supcon_seed", "loss_triplet_seed"])],
    "descriptors": [("hadada", "merge_seed", ["nodesc_seed", "ref:D_descriptors"])],
    "bands": [("hadada", "merge_seed", ["bands_core_seed", "bands_full_seed", "bands_three_seed", "bands_corelow_seed",
                                        "trim_seed"]),
              ("flamingo", None, ["bands_core_seed", "bands_full_seed", "bands_three_seed"])],
}


def _runs(t: pd.DataFrame, species: str, prefix: str) -> pd.DataFrame:
    """Rows of one variant; a trim run is decided on its own (trimmed) evaluation."""
    r = t[t.run.str.fullmatch(rf"results/{species}/{prefix}\d+")]
    return r[r.eval_trim_s.fillna(-1) == r.trim_s.fillna(-1)].sort_values("seed")


def _run_reps(r: pd.DataFrame) -> dict[str, np.ndarray]:
    z = [np.load(C.HERE / run / f"boot_reps{'' if np.isnan(tr) else '_trim'}.npz") for run, tr in zip(r.run, r.trim_s)]
    return {s: np.mean([x[s] for x in z], 0) for s in ("val", "ctrl")}


def _ref(species: str, name: str) -> tuple[dict, dict]:
    sets = {s: v for s, v in eval_sets(species).items() if s in ("val", "ctrl")}
    f = {"D_descriptors": descriptors(species), "B_mfcc": mfcc, "A_random": random_encoder(species)}[name]
    res = score(sets, {s: [f(w) for w, _ in ds] for s, ds in sets.items()})
    return {s: v["eer"] for s, v in res.items()}, {s: v["_reps"] for s, v in res.items()}


def _gate(sp: str, val: float, ctrl: float) -> dict:
    return dict(gate_val=val <= GATE["val"], gate_ctrl=ctrl >= GATE["ctrl"], gate_ref=val <= BEST_REF[sp] - GATE["margin"])


def _confirm(sp: str, v: str, base: str, r: pd.DataFrame) -> dict:
    ok = _gate(sp, r.val_eer.mean(), r.ctrl_eer.mean())
    return dict(species=sp, variant=v.removesuffix("_seed") + "_confirm", base=base.removesuffix("_seed"), n_seeds=len(r),
                seeds=" ".join(map(str, r.seed)), val_eer=r.val_eer.mean(), val_sd=r.val_eer.std(),
                ctrl_eer=r.ctrl_eer.mean(), ctrl_sd=r.ctrl_eer.std(), **ok, go=all(ok.values()) and len(r) >= 3)


def ablation(chosen: dict[str, str]):
    """Seed means per variant, delta to the base with paired-bootstrap CI, gate of WP-303 (>= 3 seeds).
    chosen: species -> base prefix where ABLATIONS leaves it open (flamingo: the WP-305 pick)."""
    t = pd.read_csv(C.RESULTS / "eer_trained.csv")
    for name, groups in ABLATIONS.items():
        rows = []
        for sp, base, variants in groups:
            base = base or chosen[sp]
            b0 = _runs(t, sp, base)
            for v in [base, *variants]:
                b = b0                                                                 # delta against the same seeds
                if v.startswith("ref:"):
                    e, rep = _ref(sp, v[4:])
                    m = dict(n_seeds=0, seeds="", val_eer=e["val"], val_sd=np.nan, ctrl_eer=e["ctrl"], ctrl_sd=np.nan)
                else:
                    r = _runs(t, sp, v)
                    if len(extra := r[~r.seed.isin(b0.seed)]):                         # confirmation seeds: no pair
                        rows.append(_confirm(sp, v, base, extra))
                    r = r[r.seed.isin(b0.seed)]
                    if not len(r):
                        continue
                    b, rep = b0[b0.seed.isin(r.seed)], _run_reps(r)
                    m = dict(n_seeds=len(r), seeds=" ".join(map(str, r.seed)), val_eer=r.val_eer.mean(),
                             val_sd=r.val_eer.std(), ctrl_eer=r.ctrl_eer.mean(), ctrl_sd=r.ctrl_eer.std())
                bm, brep = dict(val=b.val_eer.mean(), ctrl=b.ctrl_eer.mean()), _run_reps(b)
                ok = _gate(sp, m["val_eer"], m["ctrl_eer"])
                rows.append(dict(species=sp, variant=v.removesuffix("_seed"), base=base.removesuffix("_seed"), **m,
                                 **{k: x for s in ("val", "ctrl") for k, x in (
                                     (f"d_{s}", m[f"{s}_eer"] - bm[s]), (f"d_{s}_ci_lo", np.percentile(rep[s] - brep[s], 2.5)),
                                     (f"d_{s}_ci_hi", np.percentile(rep[s] - brep[s], 97.5)))},
                                 **ok, go=all(ok.values()) and m["n_seeds"] >= 3))
        out = pd.DataFrame(rows).round(4)
        out.to_csv(C.RESULTS / f"ablation_{name}.csv", index=False)
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            print(name, out, sep="\n")


# ---- cross-portal (WP-310) --------------------------------------------------------------------------------------
CROSS_SETS = ("val", "ctrl", "ctrl_orig")


def _xc(species: str, encoder: str) -> dict[str, float]:
    """The same encoder's XC numbers from the tables of WP-301/302/304."""
    if encoder.startswith("results/"):
        t = pd.read_csv(C.RESULTS / "eer_trained.csv")
        r = t[(t.run == encoder) & t.eval_trim_s.isna()].iloc[0]
        return {s: r[f"{s}_eer"] for s in CROSS_SETS}
    ref, ctl = pd.read_csv(C.RESULTS / "eer_reference.csv"), pd.read_csv(C.RESULTS / "eer_control.csv")
    ctl = ctl[(ctl.species == species) & (ctl.encoder == encoder) & (ctl.segment == "snippet_len")].set_index("condition").eer
    return dict(val=ref[(ref.species == species) & (ref.encoder == encoder)].eer.iloc[0], ctrl=ctl["channel"],
                ctrl_orig=ctl["orig"])


def cross(runs: list[str], species: list[str], with_refs: bool):
    p = C.RESULTS / "eer_cross_portal.csv"
    rows, cache = [], {}

    def sets(sp):
        if sp not in cache:
            cache[sp] = eval_sets(sp, portal="inat", only=CROSS_SETS)
            print(f"{sp} iNat: " + ", ".join(f"{s} {len(ds[0][1])} items" for s, ds in cache[sp].items()), flush=True)
        return cache[sp]

    def add(sp, name, res):                                                            # saved per encoder: PERCH is slow
        xc = _xc(sp, name)
        for s, r in res.items():
            r.pop("_reps")
            rows.append(dict(species=sp, encoder=name, set=s, eer_inat=r["eer"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"],
                             n_ind=r["n_ind"], n_items=r["n_items"], eer_xc=xc[s], gap=round(r["eer"] - xc[s], 4)))
            print(f"  {name:28s} {s:10s} iNat {r['eer']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]  XC {xc[s]:.3f}", flush=True)
        new = pd.DataFrame(rows)
        if p.exists():
            old = pd.read_csv(p)
            new = pd.concat([old[~(old.species + old.encoder).isin(new.species + new.encoder)], new])
        new.to_csv(p, index=False)

    for sp in species if with_refs else []:
        ds = sets(sp)
        flat = [w for d in ds.values() for w, _ in d]
        embs = {k: [f(w) for w in flat] for k, f in
                {"A_random": random_encoder(sp), "B_mfcc": mfcc, "D_descriptors": descriptors(sp)}.items()}
        embs["C_perch"] = perch_many(flat)
        for k, e in sorted(embs.items()):
            it = iter(e)
            add(sp, k, score(ds, {s: [next(it) for _ in d] for s, d in ds.items()}))
    for run in map(Path, runs):
        sp = json.load(open(run / "args.json"))["species"]
        enc, ds = load_encoder(sp, run / "encoder.pt"), sets(sp)
        rid = run.resolve()
        add(sp, str(rid.relative_to(C.HERE)), score(ds, {s: [embed(enc, w) for w, _ in d] for s, d in ds.items()}))


# ---- pool regime (WP-802) ---------------------------------------------------------------------------------------
REGIMES = {"all": "results/hadada/nodesc_seed", "single": "results/hadada/regime_encoder/single_seed",
           "nonflock": "results/hadada/regime_encoder/nonflock_seed"}                 # nodesc + merge_sessions each


def regime(species: str = "hadada"):
    """Seed mean +- SD per train-pool regime on the one common val set (hadada: all 22 val recordings are
    `single`, so the standard val set is the single-only set WP-802 asks for); gate of WP-303."""
    from train import train_pool
    t = pd.read_csv(C.RESULTS / "eer_trained.csv")
    rows = []
    for pool, prefix in REGIMES.items():
        r = t[t.run.str.fullmatch(rf"{prefix}[012]") & t.eval_trim_s.isna()].sort_values("seed")
        if not len(r):
            continue
        a = json.load(open(C.HERE / r.run.iloc[0] / "args.json"))
        n_tr = len(train_pool(species, a.get("pool", "all"), a.get("merge_sessions", False)).calls)
        ok = _gate(species, r.val_eer.mean(), r.ctrl_eer.mean())
        rows.append(dict(species=species, pool=pool, train_individuals=n_tr, n_seeds=len(r), seeds=" ".join(map(str, r.seed)),
                         val_eer=r.val_eer.mean(), val_sd=r.val_eer.std(), ctrl_eer=r.ctrl_eer.mean(), ctrl_sd=r.ctrl_eer.std(),
                         val_per_seed=" ".join(f"{v:.3f}" for v in r.val_eer), ctrl_per_seed=" ".join(f"{v:.3f}" for v in r.ctrl_eer),
                         **ok, go=all(ok.values()) and len(r) >= 3))
    rows.append(dict(species=species, pool="flock", train_individuals=len(train_pool(species, "flock", True).calls),
                     n_seeds=0, seeds="", go=False))                                   # < P = 32 labels: not trainable
    out = pd.DataFrame(rows).round(4).assign(label="explorativ (Tor 1 grenzwertig)")
    out.to_csv(C.RESULTS / "regime_encoder_eer.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(out)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "_perch":
        sys.exit(_perch(*sys.argv[2:]))
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["refs", "trained", "ablation", "cross", "regime"])
    ap.add_argument("runs", nargs="*", help="trained/cross: run folders with args.json + encoder.pt")
    ap.add_argument("--species", nargs="+", default=["hadada", "flamingo"])
    ap.add_argument("--eval-trim", default="own", choices=["own", "none"], help="trained: cut val/ctrl like the run")
    ap.add_argument("--chosen", nargs="*", default=[], help="ablation: species=base_prefix, e.g. flamingo=merge_seed")
    ap.add_argument("--refs", action="store_true", help="cross: also the reference encoders A-D")
    a = ap.parse_args()
    if a.what == "refs":
        refs(a.species)
    elif a.what == "trained":
        trained(a.runs, a.eval_trim)
    elif a.what == "ablation":
        ablation(dict(c.split("=") for c in a.chosen))
    elif a.what == "regime":
        regime()
    else:
        cross(a.runs, a.species, a.refs)
