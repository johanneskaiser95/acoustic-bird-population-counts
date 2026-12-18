#!/usr/bin/env python3
"""WP-GV-01: the round-2/3 flamingo counters again, with the twins rendered by Vocos or BigVGAN-FT instead of Griffin-Lim.
Rule and contrasts: ../prereg_vocoder.json. Everything new lands in data/ (gitignored), results/ and listening/ of this folder.

Run from the root of the old repo (bird_population), where this folder is linked as data/mix/griffin_vs_vocoder, so the
same relative paths work on the PC and on the cluster. The old repo's code is imported, never run as a script, and its
output paths are pointed here; it writes nothing into the old repo.

    $PY  gvv.py specs <k>                  generator multibudget_s<k>_g1 -> data/specs/mb<k>.npy        [GPU, birds_counting venv]
    $XX  gvv.py render <k> <vocoder>       saved spectrograms -> data/pools/mb<k>_<vocoder>/gen/*.wav   [GPU; gl64: $PY, else $SA]
    $PY  gvv.py check                      gates G1, G2 + listening/ -> results/twins_check.csv         [CPU]
    $PY  gvv.py pools <variant>            calls.csv of arms A, B, C with the new twins                 [CPU]
    $PY  gvv.py build <variant> <arm>      clip set, gate G3                                            [CPU]
    $PY  gvv.py train <variant> <arm> <s>  one counter                                                  [GPU, PC or cluster]
    $PY  gvv.py infer <k>                  per-clip counts of every counter of generator seed k         [GPU, PC: needs the corpus]
    $PY  gvv.py score                      results/{runs,contrasts,findings}.csv                        [CPU]
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

OLD = Path.cwd()
assert (OLD / "approaches/mix/synthaug_new/arms.py").exists(), "run from the root of bird_population"
HERE = Path("data/mix/griffin_vs_vocoder")
DATA, RES, LISTEN = HERE / "data", HERE / "results", HERE / "listening"
MIX = OLD / "data/mix"
SP = "flamingo"
BATCH = 32                                     # gen_twins.py: Griffin-Lim's random start phase depends on the batch
VOCODERS = ("gl64", "vocos", "bigvganft")
VARIANTS = {"mb0_gl64": "C", "mb0_vocos": "CB", "mb0_bigvganft": "CB",
            "mb1_vocos": "C", "mb1_bigvganft": "C", "mb2_vocos": "C", "mb2_bigvganft": "C"}
SEEDS = list(range(10))
AVIARIES = {"dev_aviary_2": 107, "dev_aviary_4": 161, "dev_aviary_5": 52, "dev_aviary_6": 52,
            "eval_aviary_4": 11, "eval_aviary_8": 195}


def generator(k: int) -> str:
    return f"multibudget_s{k}_g1"


def old_pool(k: int) -> Path:
    """the pool whose twins the round-2/3 Griffin-Lim counters were trained on (synthaug_gen/run.py point())"""
    return MIX / "synthaug_mb/pools" / SP if k == 0 else MIX / "synthaug_gen" / generator(k) / "pools" / SP


def conditions(k: int) -> pd.DataFrame:
    return pd.read_csv(old_pool(k) / "conditions.csv")


def gen_dir(k: int, voc: str) -> Path:
    return DATA / "pools" / f"mb{k}_{voc}" / "gen"


# ------------------------------------------------------------------------------------------------- twins
def data_gen():
    sys.path.insert(0, str(OLD / "data_gen"))
    import config as C
    import generate as G
    return C, G


def specs(k: int) -> None:
    """generate.learned() exactly as gen_twins.py calls it; the float32 output is what Griffin-Lim got there"""
    C, G = data_gen()
    out = DATA / "specs" / f"mb{k}.npy"
    if out.exists():
        return print(f"[skip] {out}")
    t = conditions(k)
    c = pd.DataFrame(dict(species=SP, duration=t.c_duration, voice_f=t.c_voice_f, voice_bw=t.c_voice_bw,
                          call_type=t.c_call_type, source="xc"))
    s = G.learned(generator(k), c).numpy().astype(np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out.with_suffix(".part.npy"), s)
    out.with_suffix(".part.npy").rename(out)
    print(f"mb{k}: {s.shape} spectrograms -> {out}")


def render(k: int, voc: str) -> None:
    import soundfile as sf, torch
    C, G = data_gen()
    from vocode import renderer
    out = gen_dir(k, voc)
    if (out / "DONE").exists():
        return print(f"[skip] {out}")
    t = conditions(k)
    s = np.load(DATA / "specs" / f"mb{k}.npy", mmap_mode="r")
    assert len(s) == len(t), (len(s), len(t))
    f = renderer(voc)
    out.mkdir(parents=True, exist_ok=True)
    for b in range(0, len(s), BATCH):
        y = f(torch.from_numpy(np.ascontiguousarray(s[b:b + BATCH]))).cpu().numpy()
        for i, (yy, d) in enumerate(zip(y, t.c_duration.iloc[b:b + BATCH])):
            name = Path(t.gen.iloc[b + i]).name
            sf.write(out / name, G.trim(yy, d).astype(np.float32), C.SR)
    (out / "DONE").write_text("ok\n")
    print(f"mb{k} {voc}: {len(t)} twins -> {out}")


def check() -> None:
    """G1: the re-rendered Griffin-Lim twins are the round-2 files; G2: every twin finite, at REF_RMS, of its duration.
    Spectral consistency = mean |log-spectrogram of the rendered call - the generator's spectrogram| on the call's frames
    (how faithfully the vocoder realises what the generator asked for). listening/: 8 calls in every version."""
    import soundfile as sf, torch
    C, G = data_gen()
    import spec as S
    rows, fail = [], []
    for k in (0, 1, 2):
        if not (DATA / "specs" / f"mb{k}.npy").exists():
            continue
        t = conditions(k)
        s = np.load(DATA / "specs" / f"mb{k}.npy", mmap_mode="r")
        for voc in VOCODERS:
            d = gen_dir(k, voc)
            if not (d / "DONE").exists():
                continue
            names = [Path(p).name for p in t.gen]
            rms, dur_ok, finite, clip, cons, g1 = [], [], [], [], [], []
            for i, n in enumerate(names):
                y, sr = sf.read(d / n, dtype="float32")
                finite.append(bool(np.isfinite(y).all()))
                rms.append(float(np.sqrt(np.mean(y ** 2))))
                dur_ok.append(len(y) == max(int(t.c_duration.iloc[i] * C.SR), C.N_FFT) and sr == C.SR)
                clip.append(float(np.mean(np.abs(y) >= 0.999)))
                if k == 0 and voc == "gl64":
                    o, _ = sf.read(Path(t.gen.iloc[i]), dtype="float32")
                    g1.append(float(np.abs(o - y).max()) if len(o) == len(y) else np.inf)
                if i % 10 == 0:                       # every 10th call for the consistency measure
                    x = np.zeros(C.CANVAS, np.float32); x[:min(len(y), C.CANVAS)] = y[:C.CANVAS]
                    r = S.to_spec(torch.from_numpy(x)[None])[0, 0].numpy()
                    nf = min(C.T_FRAMES, int(np.ceil(len(y) / C.HOP)))
                    # the generator's spectrogram is at its own level; trim() rescales the audio to REF_RMS, so
                    # compare after removing each spectrogram's mean over the call's frames
                    a, b = r[:, :nf], np.asarray(s[i, 0][:, :nf])
                    cons.append(float(np.mean(np.abs((a - a.mean()) - (b - b.mean())))))
            rel = np.abs(np.array(rms) / C.REF_RMS - 1)
            row = dict(generator_seed=k, vocoder=voc, twins=len(names), finite=int(np.sum(finite)),
                       rms_within_1pct=int(np.sum(rel <= 0.01)), duration_ok=int(np.sum(dur_ok)),
                       clipped_share_mean=float(np.mean(clip)), consistency_mean=float(np.mean(cons)),
                       consistency_median=float(np.median(cons)), consistency_n=len(cons),
                       g1_max_abs_diff=float(max(g1)) if g1 else np.nan)
            rows.append(row)
            if row["finite"] < len(names) or row["rms_within_1pct"] < len(names) or row["duration_ok"] < len(names):
                fail.append(f"G2 mb{k} {voc}: {row}")
            if g1 and not max(g1) <= 1e-4:
                fail.append(f"G1 mb0 gl64: max abs difference {max(g1):.3g} to the round-2 twins")
    RES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RES / "twins_check.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    if not any(r["generator_seed"] == 0 and r["vocoder"] == "gl64" for r in rows):
        fail.append("G1 not checked: mb0 gl64 missing")
    listening(C)
    if fail:
        raise SystemExit("gates failed:\n" + "\n".join(fail))
    print("G1, G2 passed")


def listening(C) -> None:
    """8 calls spread over the pool: the round-2 twin and the three new renderings, wav + one spectrogram sheet"""
    import soundfile as sf, matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = conditions(0)
    idx = np.linspace(0, len(t) - 1, 8).astype(int)
    LISTEN.mkdir(parents=True, exist_ok=True)
    versions = {"runde2_gl64": lambda n: Path(t.gen.iloc[n])} | {v: (lambda n, v=v: gen_dir(0, v) / Path(t.gen.iloc[n]).name)
                                                                  for v in VOCODERS}
    fig, ax = plt.subplots(len(idx), len(versions), figsize=(2.6 * len(versions), 1.6 * len(idx)), squeeze=False)
    for r, n in enumerate(idx):
        for c_, (v, path) in enumerate(versions.items()):
            p = path(n)
            if not p.exists():
                ax[r, c_].axis("off"); continue
            y, sr = sf.read(p, dtype="float32")
            sf.write(LISTEN / f"call{n:05d}_{v}.wav", y, sr, subtype="PCM_16")
            ax[r, c_].specgram(y, NFFT=512, Fs=sr, noverlap=384, cmap="magma")
            ax[r, c_].set_ylim(0, 8000); ax[r, c_].set_xticks([]); ax[r, c_].set_yticks([])
            if r == 0:
                ax[r, c_].set_title(v, fontsize=8)
        ax[r, 0].set_ylabel(f"#{n}", fontsize=7)
    fig.tight_layout(); fig.savefig(LISTEN / "spectrograms.png", dpi=110); plt.close(fig)


# ------------------------------------------------------------------------------------------------- counters
def arms(variant: str):
    """synthaug_new's modules with every path of this variant pointed here; arm A stays the WP-G-10 originals"""
    sys.path.insert(0, str(OLD / "approaches/mix/synthaug_new"))
    import arms as AR
    G10 = AR.DATA
    AR.DATA = OLD / DATA / "runs" / variant
    AR.GENERATOR = generator(int(variant[2])) + "+" + variant.split("_", 1)[1]
    AR.RESULTS, AR.PREREG, AR.PREDICTIONS = RES / variant, HERE / "prereg_vocoder.json", RES / variant / "predictions.csv"
    _clips, _model = AR.clips_dir, AR.model_dir
    AR.clips_dir = lambda sp, arm: G10 / "clips" / sp / "A" if arm == "A" else _clips(sp, arm)
    AR.model_dir = lambda sp, arm, seed: G10 / "models" / f"{sp}_A_seed{seed}" if arm == "A" else _model(sp, arm, seed)
    return AR


def pools(variant: str) -> None:
    AR = arms(variant)
    import pools as P
    k, voc = int(variant[2]), variant.split("_", 1)[1]
    c = conditions(k)
    d = gen_dir(k, voc).resolve()
    c["gen"] = [str(d / Path(p).name) for p in c.gen]
    assert all(Path(p).exists() for p in c.gen), f"{variant}: twins missing"
    AR.pool_dir(SP).mkdir(parents=True, exist_ok=True)
    c.to_csv(AR.pool_dir(SP) / "conditions.csv", index=False)
    P.write_arms(SP, c)


def build(variant: str, arm: str) -> None:
    AR = arms(variant)
    import build as B
    B.build(SP, arm)
    r = B.check(SP, arm)
    print(r)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"build_{variant}_{arm}.json").write_text(json.dumps(r, indent=1))


def train(variant: str, arm: str, seed: int) -> None:
    AR = arms(variant)
    import train as T
    print(T.train(SP, arm, seed))


def model_dirs(k: int) -> dict[str, Path]:
    out = {}
    for v, arms_ in VARIANTS.items():
        if int(v[2]) != k:
            continue
        for arm in arms_:
            for s in SEEDS:
                out[f"{v}/{arm}/{s}"] = DATA / "runs" / v / "models" / f"{SP}_{arm}_seed{s}"
    return out


def infer(k: int) -> None:
    AR = arms(f"mb{k}_vocos")
    import infer as I
    dirs = model_dirs(k)
    missing = [str(d) for d in dirs.values() if not (d / "time.json").exists()]
    if missing:
        raise SystemExit(f"training not finished: {missing[:3]} ... ({len(missing)})")
    for av in AVIARIES:
        todo = {n: d / "best.pt" for n, d in dirs.items() if not (d / f"clips_{av}.csv").exists()}
        if not todo:
            continue
        for n, df in I.run(todo, av).items():
            df.to_csv(dirs[n] / f"clips_{av}.csv", index=False)
        print(f"mb{k} {av}: {len(todo)} counters", flush=True)


# ------------------------------------------------------------------------------------------------- score
def p99_mae(model_dir: Path, flock: bool) -> tuple[float, float]:
    """dev leave-one-out and eval MAE of one counter (recompute_round2_rules.py mae() for a single counter)"""
    rows = []
    for av, n in AVIARIES.items():
        d = pd.read_csv(model_dir / f"clips_{av}.csv")
        f = float(np.percentile(d["count"].astype(float).to_numpy(), 99))
        if flock:
            f *= flock_factor(av)
        rows.append((av, av.split("_")[0], n, f))
    t = pd.DataFrame(rows, columns=["aviary", "split", "true", "feature"]).set_index("aviary")
    rate = t[t.split == "dev"].feature / t[t.split == "dev"].true
    err = {"dev": [], "eval": []}
    for av, r in t.iterrows():
        k = float((rate.drop(av) if r.split == "dev" else rate).mean())
        err[r.split].append(abs(max(int(round(r.feature / k)), 0) - r.true))
    return float(np.mean(err["dev"])), float(np.mean(err["eval"]))


_feats = None


def flock_factor(av: str) -> float:
    global _feats
    if _feats is None:
        b = OLD / "approaches/baseline/features"
        _feats = pd.concat([pd.read_csv(b / "stage2_features_aria.csv"),
                            pd.read_csv(b / "stage2_features_eval.csv")]).set_index(["aviary", "species"])
    r = _feats.loc[(av, "Greater flamingo")]
    return float(1.0 + r.flock_index * r.positive_audio_fraction ** 2)


def reference_dir(name: str, s: int) -> Path:
    if name == "real_A":
        return MIX / "synthaug/models" / f"{SP}_A_seed{s}"
    if name == "gl_B_k0":
        return MIX / "synthaug_mb/models" / f"{SP}_B_seed{s}"
    k = int(name[-1])
    if k == 0 and s < 3:
        return MIX / "synthaug_mb/models" / f"{SP}_C_seed{s}"
    return MIX / "synthaug_gen" / generator(k) / "models" / f"{SP}_C_seed{s}"


def side_dir(side: str, s: int) -> Path:
    if "/" in side:
        v, arm = side.split("/")
        return DATA / "runs" / v / "models" / f"{SP}_{arm}_seed{s}"
    return reference_dir(side, s)


T9 = 2.2621571628


def score() -> None:
    pre = json.loads((HERE / "prereg_vocoder.json").read_text())
    sides = ["real_A", "gl_B_k0", "gl_C_k0", "gl_C_k1", "gl_C_k2"] + [f"{v}/{a}" for v, aa in VARIANTS.items() for a in aa]
    rows = []
    for side in sides:
        for s in SEEDS:
            d = side_dir(side, s)
            if not all((d / f"clips_{av}.csv").exists() for av in AVIARIES):
                continue
            for cell, fl in (("main", False), ("side", True)):
                dev, ev = p99_mae(d, fl)
                rows.append(dict(side=side, seed=s, cell=cell, dev_mae=dev, eval_mae=ev))
    runs = pd.DataFrame(rows)
    RES.mkdir(parents=True, exist_ok=True)
    runs.to_csv(RES / "runs.csv", index=False)
    # the references must reproduce the numbers of the thesis (B4-3s*, B4-4d) before anything is compared
    m = runs[runs.cell == "main"].groupby("side")[["dev_mae", "eval_mae"]].mean()   # unrounded: 16.425 vs 16.43
    for side, (dv, ev) in {"gl_C_k0": (18.18, 27.45), "gl_C_k1": (13.95, 27.35), "gl_C_k2": (16.43, 29.70),
                           "real_A": (23.00, 27.20)}.items():
        assert abs(m.loc[side, "dev_mae"] - dv) < 0.006 and abs(m.loc[side, "eval_mae"] - ev) < 0.006, (side, m.loc[side])

    pairs = dict(pre["contrasts"]["primary"]) | {k: v for k, v in pre["contrasts"]["secondary"].items() if isinstance(v, list)}
    pairs["K1"] = pre["contrasts"]["control"]["K1"]
    for k in (1, 2):
        pairs[f"R1_k{k}"] = [f"mb{k}_vocos/C", f"gl_C_k{k}"]
        pairs[f"R2_k{k}"] = [f"mb{k}_bigvganft/C", f"gl_C_k{k}"]
    out = []
    for name, (a, b) in pairs.items():
        for cell in ("main", "side"):
            x = runs[(runs.side == a) & (runs.cell == cell)].set_index("seed")
            y = runs[(runs.side == b) & (runs.cell == cell)].set_index("seed")
            seeds = sorted(set(x.index) & set(y.index))
            if not seeds:
                continue
            for split in ("dev", "eval"):
                u, w = x.loc[seeds, f"{split}_mae"], y.loc[seeds, f"{split}_mae"]
                diff = (u - w).to_numpy()
                half = T9 * diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) == 10 else np.nan
                out.append(dict(contrast=name, a=a, b=b, cell=cell, split=split, seeds=len(seeds),
                                mean_a=u.mean(), mean_b=w.mean(), delta=diff.mean(), ci_low=diff.mean() - half,
                                ci_high=diff.mean() + half, a_better=int((u < w).sum()), b_better=int((w < u).sum()),
                                a_rule_better=bool(u.mean() < w.mean() and (u < w).sum() > len(seeds) / 2),
                                b_rule_better=bool(w.mean() < u.mean() and (w < u).sum() > len(seeds) / 2)))
    con = pd.DataFrame(out)
    con.to_csv(RES / "contrasts.csv", index=False)
    find = []
    for name, g in con[con.cell == "main"].groupby("contrast", sort=False):
        f = "a" if g.a_rule_better.all() and len(g) == 2 else "b" if g.b_rule_better.all() and len(g) == 2 else "none"
        find.append(dict(contrast=name, a=g.a.iloc[0], b=g.b.iloc[0], finding=f, seeds=int(g.seeds.min())))
    fd = pd.DataFrame(find).set_index("contrast")
    for rep, base in (("R1", "P1"), ("R2", "S1")):
        fs = [fd.finding.get(base), fd.finding.get(f"{rep}_k1"), fd.finding.get(f"{rep}_k2")]
        fd.loc[rep] = dict(a=f"{base} over generator seeds 0, 1, 2", b="", seeds=0,
                           finding=f"{'replicated' if fs[0] != 'none' and len(set(fs)) == 1 else 'not replicated'} ({' / '.join(map(str, fs))})")
    fd.to_csv(RES / "findings.csv")
    print(fd.to_string()); print(con[con.cell == "main"].round(2).to_string(index=False))


def main() -> None:
    step, *a = sys.argv[1:]
    {"specs": lambda: specs(int(a[0])), "render": lambda: render(int(a[0]), a[1]), "check": check,
     "pools": lambda: pools(a[0]), "build": lambda: build(a[0], a[1]), "train": lambda: train(a[0], a[1], int(a[2])),
     "infer": lambda: infer(int(a[0])), "score": score}[step]()


if __name__ == "__main__":
    main()
