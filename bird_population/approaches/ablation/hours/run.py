#!/usr/bin/env python3
"""WP-R-03: does the reference count better when its tail statistic knows the time of day?

S-10 found the real CRNN tail swinging more over a day inside one aviary than between populations (dev_aviary_4, N = 161:
p99 4.5 at 08/14 h, 24 at 20 h). The reference pools every clip (flamingo p99, ibis top 1 % per day), so the mix of quiet
and busy hours enters the feature. Variants of the aviary value, the estimator unchanged (ablation stage 3):

    ref          the reference statistic (flamingo p99 over all clips, ibis top 1 % per day, mean over days)
    top<k>h      only the k hours per day with the highest ARIA share of the species (k = 4, 8, 12)
    hour_med     the statistic per (day, hour) with >= MIN_CLIPS clips, median over those hours
    hour_q75     the same, upper quartile
    night/day    fixed clock windows 20-04 h / 08-16 h
    excess       clip count minus its (day, hour) median, then the statistic (the tail above the hour's floor)
Clip counts: new_approach/models/<sp>_seed<s>/clips_<aviary>.csv (nothing retrained); hours and ARIA positives from
ablation/runs/_shared/clips_aria. Per seed, then the median over seeds 0-2, as the reference.

    $PY hours/run.py select      dev-LOO only -> hours/results/dev.csv, hours/selection.json (sha256, frozen time)
    $PY hours/run.py evaluate    eval once with the frozen choice + paired 3-seed bootstrap -> hours/results/eval.csv,
                                 bootstrap.csv, hours/predictions.csv (summary_schema format)
"""
from __future__ import annotations
import argparse, datetime, hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import config as C, s3_estimate as S3  # noqa: E402

SPECIES = ("flamingo", "ibis")
POOL = {"flamingo": range(10), "ibis": range(5)}
MIN_CLIPS = 50
RES = HERE / "results"
SEL = HERE / "selection.json"
TAILF = {"p99": lambda x: float(np.percentile(x, 99)) if len(x) else np.nan,
         "top1pct": lambda x: float(np.sort(x)[-max(1, len(x) // 100):].mean()) if len(x) else np.nan}


def clips(sp: str, av: str) -> pd.DataFrame:
    a = pd.read_parquet(C.SHARED / "clips_aria" / sp / f"{av}.parquet")
    a = a[a.segment.astype(str) == "0"][["file", "day", "start", "positive"]].drop_duplicates("file")
    out = a.assign(hour=a.start.dt.hour).set_index("file")
    for s in POOL[sp]:
        c = pd.read_csv(C.MODELS / f"{sp}_seed{s}" / f"clips_{av}.csv").set_index("file")["count"]
        out[f"s{s}"] = c.reindex(out.index)
    return out.dropna(subset=[f"s{POOL[sp][0]}"])


def per_day(d: pd.DataFrame, col: str, f) -> float:
    return float(np.nanmean([f(g[col].to_numpy()) for _, g in d.groupby("day")]))


def value(d: pd.DataFrame, col: str, sp: str, variant: str) -> float:
    f = TAILF[C.TAIL[sp]]
    agg = (lambda x: per_day(x, col, f)) if sp == "ibis" else (lambda x: f(x[col].to_numpy()))
    if variant == "ref":
        return agg(d)
    if variant.startswith("top"):
        k = int(variant[3:-1])
        share = d.groupby(["day", "hour"]).positive.mean()
        keep = share.groupby(level=0, group_keys=False).nlargest(k).index
        return agg(d[pd.MultiIndex.from_arrays([d.day, d.hour]).isin(keep)])
    if variant in ("hour_med", "hour_q75"):
        v = [f(g[col].to_numpy()) for _, g in d.groupby(["day", "hour"]) if len(g) >= MIN_CLIPS]
        return float(np.median(v) if variant == "hour_med" else np.percentile(v, 75))
    if variant == "night":
        return agg(d[(d.hour >= 20) | (d.hour < 4)])
    if variant == "day":
        return agg(d[(d.hour >= 8) & (d.hour < 16)])
    if variant == "excess":
        x = d[col] - d.groupby(["day", "hour"])[col].transform("median")
        return agg(d.assign(**{col: x}))
    raise ValueError(variant)


VARIANTS = ("ref", "top4h", "top8h", "top12h", "hour_med", "hour_q75", "night", "day", "excess")
_D: dict = {}


def table(sp: str, variant: str, seeds) -> pd.DataFrame:
    rows = []
    for av in C.aviaries(sp):
        if (sp, av) not in _D:
            _D[(sp, av)] = clips(sp, av)
        d = _D[(sp, av)]
        rows.append(dict(aviary=av, split=av.split("_")[0], true_count=(C.DEV[sp] | C.EVAL[sp])[av],
                         feature=float(np.median([value(d, f"s{s}", sp, variant) for s in seeds]))))
    return S3.estimate(pd.DataFrame(rows)).assign(err=lambda x: (x.predicted_count - x.true_count).abs())


def select() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    rows = []
    for sp in SPECIES:
        for v in VARIANTS:
            e = table(sp, v, C.SEEDS)
            dev = e[e.split == "dev"]                                   # eval rows exist but are neither saved nor printed
            rows.append(dict(species=sp, variant=v, dev_mae=dev.err.mean(), **{f"pred_{a}": p for a, p in zip(dev.aviary, dev.predicted_count)}))
    t = pd.DataFrame(rows).round(3)
    t.to_csv(RES / "dev.csv", index=False)
    choice = {}
    for sp, g in t.groupby("species"):
        ref = float(g[g.variant == "ref"].dev_mae.iloc[0])
        best = g.sort_values(["dev_mae", "variant"]).iloc[0]
        wins = best.dev_mae < ref - 1e-9                               # strictly better on dev, else the reference stays
        choice[sp] = dict(variant=best.variant if wins else "ref", dev_mae=float(best.dev_mae if wins else ref), ref_dev_mae=ref,
                          replaces_reference=bool(wins))
    body = dict(rule="per species the variant with the lowest dev-LOO MAE (seeds 0-2); the reference unless strictly better",
                choice=choice, frozen=datetime.datetime.now().isoformat(timespec="seconds"),
                dev_csv_sha256=hashlib.sha256((RES / "dev.csv").read_bytes()).hexdigest(),
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    SEL.write_text(json.dumps(body, indent=1))
    print(t.to_string(index=False)); print(json.dumps(choice, indent=1))


def evaluate() -> None:
    sel = json.loads(SEL.read_text())
    rows, boot, rng = [], [], np.random.default_rng(0)
    for sp in SPECIES:
        draws = [list(rng.choice(list(POOL[sp]), 3, replace=False)) for _ in range(300)]   # the same seed sets for every variant
        for v in sorted({"ref", sel["choice"][sp]["variant"]}):
            e = table(sp, v, C.SEEDS)
            rows.append(dict(species=sp, variant=v, chosen=v == sel["choice"][sp]["variant"], dev_mae=e[e.split == "dev"].err.mean(),
                             eval_mae=e[e.split == "eval"].err.mean(),
                             **{f"pred_{a}": p for a, p in zip(e.aviary, e.predicted_count)}))
            for i, s in enumerate(draws):
                b = table(sp, v, s)
                boot.append(dict(species=sp, variant=v, draw=i, dev=b[b.split == "dev"].err.mean(), eval=b[b.split == "eval"].err.mean()))
    t = pd.DataFrame(rows).round(3)
    t.to_csv(RES / "eval.csv", index=False)
    pred = [dict(aviary_id=av, species=C.SPECIES[r.species], split=av.split("_")[0], level="aviary", day="", predicted_count=int(r[f"pred_{av}"]),
                 lo95="", hi95="", seed="", variant="hours_chosen" if r["chosen"] else "hours_ref",
                 method=f"crnn {r.variant} + one rate per individual" + (" (LOO)" if av.startswith("dev") else ""))
            for _, r in t.iterrows() for av in C.aviaries(r.species)]
    pd.DataFrame(pred).to_csv(HERE / "predictions.csv", index=False)       # summary_schema.COLS
    b = pd.DataFrame(boot)
    b.to_csv(RES / "bootstrap.csv", index=False)
    print(t.to_string(index=False))
    print(b.groupby(["species", "variant"])[["dev", "eval"]].quantile([0.05, 0.5, 0.95]).unstack().round(2).to_string())
    for sp, g in b.groupby("species"):
        p = g.pivot(index="draw", columns="variant", values="eval")
        for v in set(p) - {"ref"}:
            print(f"{sp} {v} vs ref, paired eval: better in {(p[v] < p.ref).mean():.2f}, worse in {(p[v] > p.ref).mean():.2f} of the draws, "
                  f"median difference {(p[v] - p.ref).median():+.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["select", "evaluate"])
    {"select": select, "evaluate": evaluate}[ap.parse_args().step]()
