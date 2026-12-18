#!/usr/bin/env python3
"""WP-S-08: fit the flamingo scene parameters to a real aviary instead of setting them by hand.

Target = a real dev aviary with its clip schedule and population (dev_aviary_5, N = 52, d1 06-08 h); holdout = dev_aviary_6
(N = 52, same hours). A trial composes the scene with one parameter set and is scored on exactly the real clips by
scene/check.py's measures:
    ARIA flamingo-positive share · number of ARIA bouts · KS of the gaps between bouts · reference CRNN p50 / p90 / p99
loss = |d share| / 0.05 + |log bouts ratio| + KS / 0.1 + sum over the CRNN quantiles of |log((sim + 0.1) / (real + 0.1))|
Search: rounds of random trials, the first over the whole box, later ones perturbing the best so far. ARIA runs once per
round over all of the round's scenes (one model load).

    GPU env: $PY scene/calibrate.py search [--rounds 3 --per 8]   -> data_gen/archive/results/calibration.csv, scene/configs/calibrated.yaml
    GPU env: $PY scene/calibrate.py search --tag v2               the same with the real texture layer (BOX_V2) -> *_v2
    GPU env: $PY scene/calibrate.py holdout                        -> data_gen/archive/results/calibration_holdout.csv
"""
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
from scipy.stats import ks_2samp

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import config as C                                                  # noqa: E402
import check as CK, sequence as Q                                   # noqa: E402
from compose import compose                                         # noqa: E402

TARGET, HOLDOUT, N, HOURS = "dev_aviary_5", "dev_aviary_6", 52, [6, 8]
CFG = HERE / "configs/calib"
WORK = C.WORK / "calib"
BOX = dict(lam_per_h=(4.0, 32.0, "log"), bout_scale=(0.5, 2.0, "lin"), chorus_per_h=(2.0, 40.0, "log"), fraction=(0.0, 0.3, "lin"),
           level_hi=(-14.0, 0.0, "lin"), murmur_rate=(0.0, 20.0, "lin"), murmur_db=(-36.0, -10.0, "lin"), lowpass_hz=(800.0, 4000.0, "log"))
# v2: + the real flock-sound texture (scene/flocknoise.py textures); murmur off, because v1 showed the counter counts it
BOX_V2 = {**{k: v for k, v in BOX.items() if not k.startswith(("murmur", "lowpass"))}, "kappa": (0.002, 0.1, "log"), "tex_db": (-18.0, 6.0, "lin")}


def draw(rng, around: dict | None = None, scale: float = 0.25, box: dict = BOX) -> dict:
    out = {}
    for k, (lo, hi, kind) in box.items():
        if around is None:
            u = rng.uniform()
        else:
            u0 = (np.log(around[k] / lo) / np.log(hi / lo)) if kind == "log" else (around[k] - lo) / (hi - lo)
            u = float(np.clip(u0 + rng.normal(0, scale), 0, 1))
        out[k] = float(lo * (hi / lo) ** u) if kind == "log" else float(lo + u * (hi - lo))
    return out


def config(name: str, p: dict, aviary: str) -> dict:
    sp = dict(n=N, a=[0.5, 1.0], lam_per_h=round(p["lam_per_h"], 3), bout_scale=round(p["bout_scale"], 3),
              synchrony=dict(chorus_per_h=round(p["chorus_per_h"], 3), fraction=round(p["fraction"], 3), jitter_s=2.0),
              individuals=dict(voice_between=0.5, level_db=[round(p["level_hi"] - 18, 2), round(p["level_hi"], 2)]),
              calls_per_individual=20)
    if p.get("kappa", 0) > 0:
        sp["texture"] = dict(kappa=round(p["kappa"], 5), level_db=round(p["tex_db"], 2))
    if p.get("murmur_rate", 0) > 0.05:
        sp["murmur"] = dict(calls_per_bird_min=round(p["murmur_rate"], 3), level_db=round(p["murmur_db"], 2), lowpass_hz=round(p["lowpass_hz"], 1))
    return dict(name=name, seed=5, generator="cfm_g2", aviary=name, schedule=dict(aviary=aviary, species="flamingo", days=["d1"], hours=HOURS),
                background=dict(level_db=-6), species=dict(flamingo=sp))


def real(aviary: str, files: pd.Series, t: np.ndarray) -> dict:
    det = pd.read_csv(C.BASE / "detections" / f"{aviary}_detections.csv")
    cr = pd.concat([pd.read_csv(CK.MODELS / f"flamingo_seed{s}" / f"clips_{aviary}.csv").set_index("file")["count"] for s in (0, 1, 2)], axis=1).median(1)
    pos = CK.aria_positive(det, files)
    return dict(pos=pos, crnn=cr.reindex(files).to_numpy(), gaps=Q.bout_gaps(t, pos))


def score(sim: dict, ref: dict) -> dict:
    q = lambda x: np.percentile(x, [50, 90, 99])
    qs, qr = q(sim["crnn"]), q(ref["crnn"])
    nb_s, nb_r = len(sim["gaps"]) + 1, len(ref["gaps"]) + 1
    ks = ks_2samp(sim["gaps"], ref["gaps"]).statistic if len(sim["gaps"]) > 1 else 1.0
    parts = dict(share=abs(sim["pos"].mean() - ref["pos"].mean()) / 0.05, bouts=abs(np.log(nb_s / nb_r)), ks=ks / 0.1,
                 crnn=float(np.abs(np.log((qs + 0.1) / (qr + 0.1))).sum()))
    return dict(loss=sum(parts.values()), **{f"l_{k}": v for k, v in parts.items()}, share=sim["pos"].mean(), share_real=ref["pos"].mean(),
                bouts=nb_s, bouts_real=nb_r, ks=ks, p50=qs[0], p90=qs[1], p99=qs[2], p50_real=qr[0], p90_real=qr[1], p99_real=qr[2])


def aria_round(names: list[str]) -> None:
    """one aria-inference over hard-linked copies of the round's aviaries. ARIA writes bare file names and every trial uses
    the same schedule, so the copies are flat and prefixed with the scene: '<scene>__<file>'"""
    sys.path.insert(0, str(C.BASE))
    from run_baseline import gpu_env
    env = gpu_env(); env.pop("CUDA_VISIBLE_DEVICES", None)
    batch = WORK / "aria_batch"
    shutil.rmtree(batch, ignore_errors=True); batch.mkdir(parents=True)
    for n in names:
        for w in (C.WORK / "scenes" / n / "aviaries" / n).rglob("*.wav"):
            os.link(w, batch / f"{n}__{w.name}")
    out = WORK / "aria_batch.csv"
    subprocess.run([str(C.VENV / "bin/aria-inference"), "detect", "--input", str(batch), "--output", str(out), "--model-dir",
                    str(C.BASE / "models"), "--min-confidence", "0.05"], check=True, env=env,
                   stdout=open(WORK / "aria_batch.log", "w"), stderr=subprocess.STDOUT)
    det = pd.read_csv(out)
    base = det["File name"].astype(str).str.split("/").str[-1]
    det["scene"], det["File name"] = base.str.split("__").str[0], base.str.split("__").str[1]
    for n in names:
        det[det.scene == n].drop(columns="scene").to_csv(C.WORK / "scenes" / n / "aria_detections.csv", index=False)


def evaluate(names: list[str], aviary: str) -> list[dict]:
    import soundfile as sf, torch
    out = []
    ref = None
    for n in names:
        root = C.WORK / "scenes" / n
        k = pd.read_parquet(root / "clips.parquet")
        if ref is None:
            ref = real(aviary, k.file, k.start_s.to_numpy())
        x = torch.from_numpy(np.stack([sf.read(root / "aviaries" / n / d / f, dtype="float32")[0] for f, d in zip(k.file, k.day)]))
        det = pd.read_csv(root / "aria_detections.csv")
        pos = CK.aria_positive(det, k.file)
        sim = dict(pos=pos, crnn=CK.crnn_counts(x), gaps=Q.bout_gaps(k.start_s.to_numpy(), pos))
        out.append(dict(name=n, **score(sim, ref)))
    return out


def run_trials(params: list[dict], tag: str, aviary: str) -> pd.DataFrame:
    CFG.mkdir(parents=True, exist_ok=True); WORK.mkdir(parents=True, exist_ok=True)
    names = []
    for i, p in enumerate(params):
        n = f"calib_{tag}_{i:02d}"
        f = CFG / f"{n}.yaml"
        f.write_text(f"# WP-S-08 calibration trial ({aviary})\n" + yaml.safe_dump(config(n, p, aviary), sort_keys=False))
        compose(f)
        names.append(n)
    aria_round(names)
    return pd.DataFrame([dict(r, **p) for r, p in zip(evaluate(names, aviary), params)])


def search(rounds: int, per: int, tag: str = "") -> None:
    box = BOX_V2 if tag == "v2" else BOX
    out = C.RESULTS / f"calibration{'_' + tag if tag else ''}.csv"
    rng, hist = np.random.default_rng(0), []
    for r in range(rounds):
        best = None if not hist else pd.concat(hist).sort_values("loss").iloc[0][list(box)].to_dict()
        params = [draw(rng, best, scale=0.25 / (r or 1), box=box) for _ in range(per)]
        t = run_trials(params, f"{tag}r{r}", TARGET).assign(round=r)
        hist.append(t)
        h = pd.concat(hist).sort_values("loss")
        h.round(4).to_csv(out, index=False)
        print(f"round {r}: best loss {h.loss.iloc[0]:.2f} ({h.name.iloc[0]}) share {h.share.iloc[0]:.2f}/{h.share_real.iloc[0]:.2f} "
              f"p99 {h.p99.iloc[0]:.1f}/{h.p99_real.iloc[0]:.1f}", flush=True)
    b = pd.concat(hist).sort_values("loss").iloc[0]
    cfg = config("calibrated", b[list(box)].to_dict(), TARGET)
    (HERE / f"configs/calibrated{'_' + tag if tag else ''}.yaml").write_text(
        f"# WP-S-08: best calibration trial ({tag or 'v1'}) against dev_aviary_5 (d1 06-08 h); flamingo part only\n" + yaml.safe_dump(cfg, sort_keys=False))


def holdout() -> None:
    """best of v1 and v2 and the hand-set demo_cal2 on the holdout aviary"""
    rows, names = [], []
    for tag, box in (("", BOX), ("v2", BOX_V2)):
        f = C.RESULTS / f"calibration{'_' + tag if tag else ''}.csv"
        if f.exists():
            rows.append(pd.read_csv(f).sort_values("loss").iloc[0][list(box)].to_dict()); names.append(f"calibrated {tag or 'v1'}")
    rows.append(dict(lam_per_h=16.0, bout_scale=1.0, chorus_per_h=20.0, fraction=0.1, level_hi=-6.0, murmur_rate=0.0, murmur_db=-20.0,
                     lowpass_hz=2000.0)); names.append("demo_cal2 (by hand, S-06)")
    t = run_trials(rows, "holdout", HOLDOUT).assign(params=names)
    t.round(4).to_csv(C.RESULTS / "calibration_holdout.csv", index=False)
    print(t[["params", "loss", "share", "share_real", "bouts", "bouts_real", "ks", "p50", "p50_real", "p90", "p90_real", "p99", "p99_real"]].round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["search", "holdout"])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--per", type=int, default=8)
    ap.add_argument("--tag", default="", help="v2 = search with the real texture layer instead of murmur")
    a = ap.parse_args()
    search(a.rounds, a.per, a.tag) if a.step == "search" else holdout()
