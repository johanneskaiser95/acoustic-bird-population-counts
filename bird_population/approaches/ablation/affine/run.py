#!/usr/bin/env python3
"""WP-R-05: a count estimator that allows a floor in the reference's tail statistic.

The reference divides its tail statistic by one rate per individual (feature = b * N). In the synthetic challenge sets v3/v4 it
ranks the populations almost perfectly but compresses them (MAE 51-52; Yang with an intercept 13-16), and the real p99 has a floor
too (R-04: N = 11 -> p99 4.3). Candidates = feature x estimator:

    feature    ref     CRNN p99 (flamingo) / top 1 % per day (ibis), as the reference (hours/run.py value 'ref')
               flock   flamingo: ref x the baseline's flock factor (ablation crnn+tail; found with eval known)
    estimator  prop    one rate per individual (ablation stage 3, the reference)
               affine  OLS feature = a + b N on the calibration aviaries, N = (f - a) / b      (flamingo only)
               power   log f = a + b log N                                                     (flamingo only)
               floor   floor = the same statistic over the aviary's ARIA-negative clips, then prop on f - floor
dev rows leave-one-aviary-out, eval rows calibrated on all dev aviaries. Per seed the feature, the median over seeds 0-2.

    $PY affine/run.py select      dev-LOO only -> affine/results/dev.csv, affine/selection.json (frozen, sha256)
    $PY affine/run.py evaluate    eval once + paired 3-seed bootstrap -> affine/results/eval.csv, bootstrap.csv
    $PY affine/run.py synthetic   the estimators on challenge sets v3/v4 (data_gen) -> affine/results/synthetic.csv
"""
from __future__ import annotations
import argparse, datetime, hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import config as C, s2_aviary as S2, s3_estimate as S3  # noqa: E402
import importlib.util                                    # noqa: E402
_spec = importlib.util.spec_from_file_location("hours_run", HERE.parent / "hours/run.py")   # not ablation/run.py
H = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(H)                     # clips, value, POOL

RES = HERE / "results"
SEL = HERE / "selection.json"
CANDIDATES = {"flamingo": [(f, e) for f in ("ref", "flock") for e in ("prop", "affine", "power", "floor")],
              "ibis": [("ref", "prop"), ("ref", "floor")]}
_FLOCK = None


def flock_factor(av: str) -> float:
    global _FLOCK
    if _FLOCK is None:
        _FLOCK = S2.baseline_features()
    b = _FLOCK.loc[(av, C.SPECIES["flamingo"])]
    return float(1.0 + b.flock_index * b.positive_audio_fraction ** 2)


def features(sp: str, feat: str, seeds) -> pd.DataFrame:
    rows = []
    for av in C.aviaries(sp):
        if (sp, av) not in H._D:
            H._D[(sp, av)] = H.clips(sp, av)
        d = H._D[(sp, av)]
        neg = d[~d.positive.astype(bool)]
        f = np.median([H.value(d, f"s{s}", sp, "ref") for s in seeds])
        fl = np.median([H.value(neg, f"s{s}", sp, "ref") for s in seeds])
        k = flock_factor(av) if feat == "flock" else 1.0
        rows.append(dict(aviary=av, split=av.split("_")[0], true_count=(C.DEV[sp] | C.EVAL[sp])[av], f=f * k, floor=fl * k))
    return pd.DataFrame(rows)


def estimate(t: pd.DataFrame, est: str) -> pd.DataFrame:
    """t: aviary, split, true_count, f, floor -> predicted_count, err (dev LOO, eval on all dev)"""
    if est in ("prop", "floor"):
        x = t.assign(feature=t.f - (t.floor if est == "floor" else 0.0))
        return S3.estimate(x[["aviary", "split", "true_count", "feature"]]).assign(err=lambda e: (e.predicted_count - e.true_count).abs())
    dev = t[t.split == "dev"].set_index("aviary")
    out = []
    for r in t.itertuples():
        cal = dev.drop(r.aviary) if r.split == "dev" else dev
        if est == "affine":
            b, a = np.polyfit(cal.true_count, cal.f, 1)
            p = (r.f - a) / b if b > 0 else np.nan
        else:
            b, a = np.polyfit(np.log(cal.true_count), np.log(cal.f), 1)
            p = np.exp((np.log(r.f) - a) / b) if b > 0 else np.nan
        out.append(dict(aviary=r.aviary, split=r.split, true_count=r.true_count, feature=r.f,
                        predicted_count=max(int(round(p)), 0) if np.isfinite(p) else np.nan))
    return pd.DataFrame(out).assign(err=lambda e: (e.predicted_count - e.true_count).abs())


def select() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    rows = []
    for sp, cands in CANDIDATES.items():
        for feat, est in cands:
            e = estimate(features(sp, feat, C.SEEDS), est)
            dev = e[e.split == "dev"]                                   # eval rows are neither saved nor printed here
            rows.append(dict(species=sp, feature=feat, estimator=est, dev_mae=dev.err.mean(),
                             **{f"pred_{a}": p for a, p in zip(dev.aviary, dev.predicted_count)}))
    t = pd.DataFrame(rows).round(3)
    t.to_csv(RES / "dev.csv", index=False)
    choice = {}
    for sp, g in t.groupby("species"):
        ref = float(g[(g.feature == "ref") & (g.estimator == "prop")].dev_mae.iloc[0])
        best = g.sort_values(["dev_mae", "feature", "estimator"]).iloc[0]
        wins = best.dev_mae < ref - 1e-9
        choice[sp] = dict(feature=best.feature if wins else "ref", estimator=best.estimator if wins else "prop",
                          dev_mae=float(best.dev_mae if wins else ref), ref_dev_mae=ref, replaces_reference=bool(wins))
    SEL.write_text(json.dumps(dict(
        rule="per species the candidate with the lowest dev-LOO MAE (seeds 0-2); the reference (ref, prop) unless strictly better",
        choice=choice, frozen=datetime.datetime.now().isoformat(timespec="seconds"),
        dev_csv_sha256=hashlib.sha256((RES / "dev.csv").read_bytes()).hexdigest(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=1))
    print(t.to_string(index=False)); print(json.dumps(choice, indent=1))


def evaluate() -> None:
    sel = json.loads(SEL.read_text())["choice"]
    rows, boot, rng = [], [], np.random.default_rng(0)
    for sp, cands in CANDIDATES.items():
        ch = (sel[sp]["feature"], sel[sp]["estimator"])
        for feat, est in cands:                                         # every candidate, the chosen one marked
            e = estimate(features(sp, feat, C.SEEDS), est)
            rows.append(dict(species=sp, feature=feat, estimator=est, chosen=(feat, est) == ch, dev_mae=e[e.split == "dev"].err.mean(),
                             eval_mae=e[e.split == "eval"].err.mean(), **{f"pred_{a}": p for a, p in zip(e.aviary, e.predicted_count)}))
        draws = [list(rng.choice(list(H.POOL[sp]), 3, replace=False)) for _ in range(300)]
        for name, (feat, est) in {"ref": ("ref", "prop"), "chosen": ch}.items():
            for i, s in enumerate(draws):
                b = estimate(features(sp, feat, s), est)
                boot.append(dict(species=sp, system=name, draw=i, dev=b[b.split == "dev"].err.mean(), eval=b[b.split == "eval"].err.mean()))
    t = pd.DataFrame(rows).round(3)
    t.to_csv(RES / "eval.csv", index=False)
    b = pd.DataFrame(boot)
    b.to_csv(RES / "bootstrap.csv", index=False)
    print(t.to_string(index=False))
    print(b.groupby(["species", "system"])[["dev", "eval"]].quantile([0.05, 0.5, 0.95]).unstack().round(2).to_string())
    for sp, g in b.groupby("species"):
        p = g.pivot(index="draw", columns="system", values="eval")
        print(f"{sp}: chosen better in {(p.chosen < p.ref).mean():.2f}, worse in {(p.chosen > p.ref).mean():.2f} of the draws, "
              f"median difference {(p.chosen - p.ref).median():+.2f}")


def synthetic() -> None:
    """challenge sets v3/v4 (data_gen/scene/challenge.py): the reference statistic per aviary, three estimators fitted on the
    synthetic dev aviaries; the truth is known, so this is independent of the real eval"""
    rows = []
    for tag in ("v3", "v4"):
        S = C.ROOT / f"data/data_gen/challenge_{tag}"
        av = pd.read_csv(S / "aviaries.csv")
        f = []
        for r in av.itertuples():
            c = pd.read_parquet(S / r.split / "crnn" / f"{r.aviary}.parquet")
            f.append(float(np.median([np.percentile(c[f"seed{s}"], 99) for s in (0, 1, 2)])))
        t = av.assign(f=f, floor=0.0, true_count=av.n)[["aviary", "split", "true_count", "f", "floor"]]
        for est in ("prop", "affine", "power"):
            e = estimate(t, est)
            g = e[e.split == "eval"]
            rows.append(dict(set=tag, estimator=est, dev_loo_mae=e[e.split == "dev"].err.mean(), eval_mae=g.err.mean(),
                             eval_preds=" ".join(f"{int(n)}:{p:.0f}" for n, p in zip(g.true_count, g.predicted_count))))
    t = pd.DataFrame(rows).round(2)
    RES.mkdir(parents=True, exist_ok=True)
    t.to_csv(RES / "synthetic.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["select", "evaluate", "synthetic"])
    {"select": select, "evaluate": evaluate, "synthetic": synthetic}[ap.parse_args().step]()
