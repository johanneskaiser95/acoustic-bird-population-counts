#!/usr/bin/env python3
"""WP-E-04: how often do four detectors hear a generated call as the species it was generated for?

    $PY detect.py aria    [--versions ...] [--jobs 2]   ARIA (BirdNET-zoo + PERCH v2, fused), aria-inference   [GPU]
    $PY detect.py birdnet [--versions ...]              BirdNET 2.4 global (6 522 species), tflite            [CPU]
    $PY detect.py perch   [--versions ...]              PERCH v2 alone (14 795 classes), perch_hoplite        [GPU]
    $SA detect_birdset.py [--versions ...]              BirdSet ConvNeXt-XCL (9 736 species), own venv        [GPU]
    $PY detect.py score [--versions ... --out dir]      -> results/detector_clips.csv, results/detector.csv (or in dir)

Every detector writes work/det/<detector>/<cond>__<version>.npz: files, score (N x 8, one column per species of
config.SPECIES, so the background-only clips get a score for every species) and top1 (the detector's best label).
Scored per detector x version x species x source x condition:
    det_rate   score >= the detector's threshold: ARIA 0.3 (its default), BirdNET 0.3; PERCH and BirdSet have no
               calibrated default, they get the threshold with 5 % false alarms on bg_only
    rate_fpr5  the same with the 5 %-false-alarm threshold for every detector (comparable across detectors)
    auc        target score, clip with call vs the background-only clips of the same condition (threshold-free)
    top1       the detector's best label is the target species
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
import config as C

CLIPS = C.WORK / "clips"
DET = C.WORK / "det"
SP = list(C.SPECIES)
THR = {"aria": 0.3, "birdnet": 0.3}
DETECTORS = ("aria", "birdnet", "perch", "birdset")


def dirs(versions: list[str] | None) -> list[tuple[str, str, Path]]:
    """(cond, version, dir) of every finished clip dir, plus the background-only controls as version 'bg_only'"""
    out = [(c, "bg_only", CLIPS / "bg_only" / c) for c in ("clean", "aviary")]
    for c in ("clean", "aviary"):
        for d in sorted((CLIPS / c).iterdir()):
            if (d / "DONE").exists() and (versions is None or d.name in versions):
                out.append((c, d.name, d))
    return out


def save(det: str, cond: str, version: str, files, score, top1, **extra) -> None:
    (DET / det).mkdir(parents=True, exist_ok=True)
    tmp = DET / det / f".tmp_{os.getpid()}.npz"              # todo() trusts an existing file: a kill must not leave half of one
    np.savez(tmp, files=np.array(files), score=np.asarray(score, np.float32), top1=np.array(top1), **extra)
    os.replace(tmp, DET / det / f"{cond}__{version}.npz")


def todo(det: str, versions) -> list[tuple[str, str, Path]]:
    return [(c, v, d) for c, v, d in dirs(versions) if not (DET / det / f"{c}__{v}.npz").exists()]


# ---------------------------------------------------------------- ARIA
def aria_errors(log: Path) -> int:
    """clips aria-inference gave up on, by the line it prints for each"""
    return log.read_text(errors="ignore").count(" ERROR: ") if log.exists() else 0


def aria(versions, jobs: int) -> None:
    sys.path.insert(0, str(C.BASE))
    from run_baseline import gpu_env
    env = gpu_env(); env.pop("CUDA_VISIBLE_DEVICES", None); env["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
    raw = DET / "aria_raw"; raw.mkdir(parents=True, exist_ok=True)
    label = {C.SPECIES[s]: k for k, s in enumerate(SP)}

    def one(job):
        c, v, d = job
        o = raw / f"{c}__{v}.csv"
        if not (o.exists() and o.stat().st_size > 0):
            subprocess.run([C.VENV / "bin/python", Path(__file__).resolve().parent / "archive/scene/aria_fast.py", "detect", "--input", d, "--output", o, "--model-dir",
                            C.BASE / "models", "--min-confidence", "0.05"], check=True, env=env,
                           stdout=open(raw / f"{c}__{v}.log", "w"), stderr=subprocess.STDOUT)
        failed = aria_errors(raw / f"{c}__{v}.log")
        if failed:      # aria-inference logs a failed clip and exits 0; below it would count as score 0 (GPU hang, Xid 8, WP-F-07)
            o.unlink()  # so the next run computes it again
            raise RuntimeError(f"ARIA {c}/{v}: {failed} clips failed, see {raw / f'{c}__{v}.log'}")
        r = pd.read_csv(o)
        r["file"] = r["File name"].map(lambda s: Path(s).name)
        files = sorted(f.name for f in d.glob("*.wav"))
        score = np.zeros((len(files), len(SP)), np.float32)
        top = r.loc[r.groupby("file").Confidence.idxmax()].set_index("file").Species if len(r) else pd.Series(dtype=str)
        best = r[r.Species.isin(label)].groupby(["file", "Species"]).Confidence.max()
        pos = {f: k for k, f in enumerate(files)}
        for (f, s), x in best.items():
            if f in pos:
                score[pos[f], label[s]] = x
        save("aria", c, v, files, score, [top.get(f, "") for f in files])
        return f"aria {c}/{v}"

    with ThreadPoolExecutor(jobs) as pool:
        for m in pool.map(one, todo("aria", versions)):
            print(m, flush=True)


# ---------------------------------------------------------------- BirdNET 2.4 global
BN = C.VENV / "lib/python3.12/site-packages/birdnetlib/models/analyzer"


def _birdnet_dir(job) -> str:
    c, v, d = job
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    from scipy.signal import resample_poly
    import tensorflow as tf
    labels = [l.strip() for l in open(BN / "BirdNET_GLOBAL_6K_V2.4_Labels.txt")]
    idx = [[l.split("_")[0] for l in labels].index(C.SCI[s]) for s in SP]
    it = tf.lite.Interpreter(model_path=str(BN / "BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite"), num_threads=4)
    inp, out = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    files = sorted(d.glob("*.wav"))
    B = 32
    it.resize_tensor_input(inp, [B, 144_000]); it.allocate_tensors()
    S, T = [], []
    for k in range(0, len(files), B):
        x = np.zeros((B, 144_000), np.float32)
        for j, f in enumerate(files[k:k + B]):
            y = resample_poly(sf.read(f, dtype="float32")[0], 3, 2).astype(np.float32)[:144_000]
            x[j, :len(y)] = y
        it.set_tensor(inp, x); it.invoke()
        p = 1 / (1 + np.exp(-np.clip(it.get_tensor(out)[:len(files[k:k + B])], -15, 15)))    # BirdNET sigmoid, sensitivity 1
        S.append(p[:, idx]); T += [labels[i] for i in p.argmax(1)]
    save("birdnet", c, v, [f.name for f in files], np.concatenate(S), T)
    return f"birdnet {c}/{v}"


def birdnet(versions, jobs: int) -> None:
    with ProcessPoolExecutor(jobs) as pool:
        for m in pool.map(_birdnet_dir, todo("birdnet", versions)):
            print(m, flush=True)


# ---------------------------------------------------------------- PERCH v2 alone
def perch(versions) -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3"); os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
    from perch_hoplite.zoo import model_configs
    import tensorflow as tf
    m = model_configs.load_model_by_name("perch_v2_gpu" if tf.config.list_physical_devices("GPU") else "perch_v2_cpu")
    classes = list(m.class_list["labels"].classes)
    idx = [classes.index(C.SCI[s]) for s in SP]
    zoo = np.array(list(json.loads((C.BASE / "models/perch_v2_zoo_species_mapping.json").read_text()).values()))
    for c, v, d in todo("perch", versions):
        files = sorted(d.glob("*.wav"))
        S, T, E, Z = [], [], [], []
        for k in range(0, len(files), 64):
            x = np.stack([np.pad(sf.read(f, dtype="float32")[0], (0, 5 * C.SR))[:5 * C.SR] for f in files[k:k + 64]])
            o = m.batch_embed(x[:, None, :])
            lg = np.asarray(o.logits["label"]).reshape(len(x), -1, len(classes)).mean(1)
            S.append(lg[:, idx]); T += [classes[i] for i in lg.argmax(1)]
            E.append(np.asarray(o.embeddings).reshape(len(x), -1, 1536).mean(1)); Z.append(lg[:, zoo])
        # embeddings and the 92 zoo-species logits (ARIA's PERCH mapping) feed metrics.py
        save("perch", c, v, [f.name for f in files], np.concatenate(S), T, emb=np.concatenate(E).astype(np.float16),
             zoo=np.concatenate(Z))
        print(f"perch {c}/{v}", flush=True)


# ---------------------------------------------------------------- scoring
TARGET_LABEL = {"aria": lambda s: C.SPECIES[s], "birdnet": lambda s: f"{C.SCI[s]}_", "perch": lambda s: C.SCI[s],
                "birdset": lambda s: C.EBIRD[s]}


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score of a call clip > score of a background clip), ties count half"""
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()[:len(pos)]
    return float((r.sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def score(versions: list[str] | None = None, out: Path = C.RESULTS) -> pd.DataFrame:
    rows, clips = [], []
    for det in DETECTORS:
        if not (DET / det).exists():
            continue
        for cond in ("clean", "aviary"):
            negp = DET / det / f"{cond}__bg_only.npz"
            if not negp.exists():
                continue
            neg = np.load(negp)["score"]
            for p in sorted((DET / det).glob(f"{cond}__*.npz")):
                v = p.stem.split("__", 1)[1]
                if v == "bg_only" or (versions is not None and v not in versions):
                    continue
                z = np.load(p)
                f = pd.Series(z["files"]).str.removesuffix(".wav")
                sp = f.str.split("__").str[0]; src = f.str.split("__").str[1].str.split("_").str[0]
                k = sp.map({s: i for i, s in enumerate(SP)}).to_numpy()
                tgt = z["score"][np.arange(len(k)), k]
                top = np.array([str(t).startswith(TARGET_LABEL[det](s)) if det == "birdnet" else str(t) == TARGET_LABEL[det](s)
                                for t, s in zip(z["top1"], sp)])
                t5 = np.quantile(neg, 0.95, axis=0)                       # per species: 5 % false alarms on bg_only
                thr = np.full(len(SP), THR[det]) if det in THR else t5
                clips.append(pd.DataFrame(dict(detector=det, cond=cond, version=v, name=f, species=sp, source=src,
                                               score=tgt, top1=top, det=tgt >= thr[k], det_fpr5=tgt > t5[k])))
                for (s, so), g in clips[-1].groupby(["species", "source"]):
                    ns = neg[:, SP.index(s)]
                    rows.append(dict(detector=det, cond=cond, version=v, species=s, source=so, n=len(g),
                                     det_rate=float(g.det.mean()), rate_fpr5=float(g.det_fpr5.mean()),
                                     auc=auc(g.score.to_numpy(), ns), top1=float(g.top1.mean()),
                                     mean_score=float(g.score.mean()), fa_rate=float((ns >= thr[SP.index(s)]).mean())))
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(clips).to_csv(out / "detector_clips.csv.gz", index=False)
    r = pd.DataFrame(rows).round(4)
    r.to_csv(out / "detector.csv", index=False)
    print(r.query("cond == 'aviary' and source == 'xc'").pivot_table(index=["detector", "species"], columns="version",
                                                                     values="det_rate").round(2).to_string())
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["aria", "birdnet", "perch", "score"])
    ap.add_argument("--versions", nargs="+", default=None)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", type=Path, default=C.RESULTS, help="score: output directory")
    a = ap.parse_args()
    if a.step == "perch" and os.environ.get("DATA_GEN_TF_ENV") != "1":
        # TensorFlow finds the venv's CUDA libs only through LD_LIBRARY_PATH, read at process start: re-exec with it
        sys.path.insert(0, str(C.BASE))
        from run_baseline import gpu_env
        os.execve(sys.executable, [sys.executable, *sys.argv], {**gpu_env(), "DATA_GEN_TF_ENV": "1"})
    if a.step == "aria":
        aria(a.versions, a.jobs)
    elif a.step == "birdnet":
        birdnet(a.versions, a.jobs)
    elif a.step == "perch":
        perch(a.versions)
    else:
        score(a.versions, a.out)
