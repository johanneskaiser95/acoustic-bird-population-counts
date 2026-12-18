#!/usr/bin/env python3
"""Aviary MAE of every arm and seed through the reference pipeline, decision on dev, then eval once.

    $PY evaluate.py reference         the original checkpoints (new_approach/models) through the same path: must give
                                      the reference (flamingo 18.25 / 18.0, ibis 0.00 / 0.50)  -> results/reference.csv
    $PY evaluate.py dev               needs prereg.json; per species x arm x seed dev-LOO MAE, decision by the frozen
                                      rule -> results/runs_dev.csv, results/decision.json (eval columns not written)
    $PY evaluate.py eval [--factorial]  needs decision.json; the same runs with eval -> results/runs.csv,
                                      results/seeds.csv, predictions.csv; --factorial: the 8 CRNN switch sets per arm
                                      (3-seed system) for the record -> results/factorial.csv

The pipeline is approaches/ablation stages 1-4, unchanged: run.run(switches) with its config's MODELS, SEEDS, SPECIES,
RUNS and SHARED pointed at one arm's counters and a work folder under data/mix/synthaug/eval/. A seed alone is S1 with
SEEDS = (s,) (the median over one seed is that seed); the system is SEEDS = (0, 1, 2), as the reference.
Model folders are named <species>_<arm>_seed<s>; S1 expects <species>_seed<s>, so each arm gets a folder of symlinks.
"""
from __future__ import annotations
import argparse, datetime as dt, hashlib, json, shutil
from contextlib import contextmanager
from pathlib import Path
import numpy as np, pandas as pd
import arms as AR
import prereg as PR

R = AR.ablation()
C = R.C
WORK = AR.DATA / "eval"
SYSTEM = (0, 1, 2)
DECISION = AR.RESULTS / "decision.json"


@contextmanager
def pointed(sp: str, models: Path, seeds, work: Path):
    keep = {k: getattr(C, k) for k in ("MODELS", "SEEDS", "SPECIES", "RUNS", "SHARED")}
    C.MODELS, C.SEEDS, C.SPECIES = Path(models), tuple(seeds), {sp: keep["SPECIES"][sp]}
    C.RUNS, C.SHARED = work, work / "_shared"
    try:
        yield
    finally:
        for k, v in keep.items():
            setattr(C, k, v)


def score(sp: str, models: Path, seeds, work: Path, configs=None, fresh: bool = True) -> dict[str, pd.DataFrame]:
    """switch set name -> ablation's predictions.csv rows of `sp` (dev rows leave-one-out, eval rows)"""
    configs = configs or [AR.CONFIG[sp]]
    for s in seeds:
        for av in C.aviaries(sp):
            if not (Path(models) / f"{sp}_seed{s}" / f"clips_{av}.csv").exists():
                raise SystemExit(f"no per-clip counts {models}/{sp}_seed{s}/clips_{av}.csv (infer.py)")
    if fresh and work.exists():
        shutil.rmtree(work)                       # S1 tables are cached by path; a stale one would be another model's
    with pointed(sp, models, seeds, work):
        out = {}
        for on in configs:
            name = C.name(on)
            if fresh or not (work / name / "predictions.csv").exists():
                R.run(on)
            out[name] = pd.read_csv(work / name / "predictions.csv")
    return out


def view(arm: str) -> Path:
    if arm == "ref":
        return AR.APPR / "new_approach/models"
    v = AR.DATA / "views" / arm
    v.mkdir(parents=True, exist_ok=True)
    for sp in AR.SPECIES:
        for s in AR.SEEDS[sp][arm]:
            link = v / f"{sp}_seed{s}"
            if not link.is_symlink():
                link.symlink_to(AR.model_dir(sp, arm, s).resolve(), target_is_directory=True)
    return v


def row(sp: str, arm: str, seed, p: pd.DataFrame) -> dict:
    e = p[p.split == "eval"]
    return dict(species=sp, arm=arm, seed=seed, config="+".join(AR.CONFIG[sp]),
                dev_mae=float(p[p.split == "dev"].abs_err.mean()), eval_mae=float(e.abs_err.mean()),
                eval_pred=" / ".join(str(int(v)) for v in e.predicted_count))


def runs(arms, seeds_of, fresh: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """one row per species x arm x (seed | 'system'); plus the system's per-aviary predictions"""
    rows, preds = [], []
    for sp in AR.SPECIES:
        for arm in arms:
            name = C.name(AR.CONFIG[sp])
            for s in seeds_of(sp, arm):
                p = score(sp, view(arm), (s,), WORK / arm / sp / f"seed{s}", fresh=fresh)[name]
                rows.append(row(sp, arm, s, p))
            p = score(sp, view(arm), SYSTEM, WORK / arm / sp / "system", fresh=fresh)[name]
            rows.append(row(sp, arm, "system", p))
            preds.append(p.assign(arm=arm))
            print(f"{sp:8s} {arm:3s} dev " + " ".join(f"{r['dev_mae']:.2f}" for r in rows if r["species"] == sp
                                                       and r["arm"] == arm), flush=True)
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def decide(dev: pd.DataFrame, rec: dict) -> dict:
    out = {}
    for sp in AR.SPECIES:
        d = dev[(dev.species == sp) & (dev.seed != "system")].assign(seed=lambda x: x.seed.astype(int))
        a = d[d.arm == "A"].set_index("seed").dev_mae
        res = {}
        for arm in ("B", "C"):
            x = d[d.arm == arm].set_index("seed").dev_mae
            pair = sorted(set(a.index) & set(x.index))
            better = int((x[pair] < a[pair]).sum())
            res[arm] = dict(paired=len(pair), mean=float(x[pair].mean()), mean_A=float(a[pair].mean()),
                            sd=float(x[pair].std()), better=better,
                            passes=bool(x[pair].mean() < a[pair].mean() and better > len(pair) / 2))
        ok = [k for k in res if res[k]["passes"]]
        chosen = min(ok, key=lambda k: res[k]["mean"]) if ok else "A"
        replaces = chosen != "A"
        if sp == "quelea" and replaces:
            sysdev = float(dev[(dev.species == sp) & (dev.arm == chosen) & (dev.seed == "system")].dev_mae.iloc[0])
            replaces = sysdev < rec["decision"]["quelea_reference_dev"]
        out[sp] = dict(arms=res, chosen=chosen, replaces_reference=bool(replaces))
    return out


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["reference", "dev", "eval"])
    ap.add_argument("--factorial", action="store_true")
    a = ap.parse_args()
    AR.RESULTS.mkdir(exist_ok=True)
    if a.phase == "reference":
        ref = view("ref")
        have = lambda sp: sorted(int(p.name.rsplit("seed", 1)[1]) for p in ref.glob(f"{sp}_seed*"))
        r, _ = runs(["ref"], lambda sp, arm: have(sp))
        r.to_csv(AR.RESULTS / "reference.csv", index=False)
        print(r[r.seed == "system"].to_string(index=False))
        return
    rec = PR.check(AR.PREREG)
    if a.phase == "dev":
        r, _ = runs(AR.ARMS, lambda sp, arm: AR.SEEDS[sp][arm])
        r.drop(columns=["eval_mae", "eval_pred"]).to_csv(AR.RESULTS / "runs_dev.csv", index=False)
        d = dict(created=dt.datetime.now().isoformat(timespec="seconds"), prereg_sha256=rec["sha256"],
                 runs_dev_sha256=sha(AR.RESULTS / "runs_dev.csv"), decision=decide(r, rec), eval_runs=[])
        DECISION.write_text(json.dumps(d, indent=1))
        print(json.dumps({sp: (v["chosen"], v["replaces_reference"]) for sp, v in d["decision"].items()}))
        return
    if not DECISION.exists():
        raise SystemExit("no decision.json: evaluate.py dev first")
    d = json.loads(DECISION.read_text())
    if d["runs_dev_sha256"] != sha(AR.RESULTS / "runs_dev.csv") or d["prereg_sha256"] != rec["sha256"]:
        raise SystemExit("runs_dev.csv or prereg.json changed after the decision")
    r, p = runs(AR.ARMS, lambda sp, arm: AR.SEEDS[sp][arm], fresh=False)   # the dev phase's work folders
    dev = pd.read_csv(AR.RESULTS / "runs_dev.csv")
    if not np.allclose(r.dev_mae.to_numpy(), dev.dev_mae.to_numpy()):
        raise SystemExit("dev numbers differ from the frozen runs_dev.csv")
    r.to_csv(AR.RESULTS / "runs.csv", index=False)
    s = r[r.seed != "system"]
    g = s.groupby(["species", "arm"])
    t = pd.DataFrame(dict(seeds=g.size(), dev_mean=g.dev_mae.mean(), dev_sd=g.dev_mae.std(),
                          eval_mean=g.eval_mae.mean(), eval_sd=g.eval_mae.std())).reset_index()
    sysr = r[r.seed == "system"].set_index(["species", "arm"])
    t["dev_system"] = [sysr.dev_mae[(x.species, x.arm)] for x in t.itertuples()]
    t["eval_system"] = [sysr.eval_mae[(x.species, x.arm)] for x in t.itertuples()]
    dec = d["decision"]
    t["dev_better_than_A"] = [dec[x.species]["arms"].get(x.arm, {}).get("better", np.nan) for x in t.itertuples()]
    t["eval_better_than_A"] = np.nan
    for x in t.itertuples():
        if x.arm != "A":
            e = s[s.species == x.species].assign(seed=lambda q: q.seed.astype(int)).pivot(index="seed", columns="arm", values="eval_mae")
            e = e[[x.arm, "A"]].dropna()
            t.loc[x.Index, "eval_better_than_A"] = int((e[x.arm] < e["A"]).sum())
    t["chosen"] = [dec[x.species]["chosen"] == x.arm for x in t.itertuples()]
    t.to_csv(AR.RESULTS / "seeds.csv", index=False)
    p.assign(chosen=[dec[sp]["chosen"] == arm for sp, arm in zip(p.species, p.arm)]).to_csv(AR.PREDICTIONS, index=False)
    if a.factorial:
        ons = [on for on in C.factorial() if "crnn" in on]
        f = []
        for arm in AR.ARMS:
            for sp in AR.SPECIES:
                for name, q in score(sp, view(arm), SYSTEM, WORK / arm / sp / "factorial", ons).items():
                    f.append(dict(species=sp, arm=arm, run=name, dev_mae=q[q.split == "dev"].abs_err.mean(),
                                  eval_mae=q[q.split == "eval"].abs_err.mean()))
        pd.DataFrame(f).to_csv(AR.RESULTS / "factorial.csv", index=False)
    d["eval_runs"].append(dt.datetime.now().isoformat(timespec="seconds"))
    DECISION.write_text(json.dumps(d, indent=1))
    print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
