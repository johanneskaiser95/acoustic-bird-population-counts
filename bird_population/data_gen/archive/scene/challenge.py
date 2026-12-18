#!/usr/bin/env python3
"""A challenge-like synthetic set from scenes (WP-S-07): free populations, activity as a site property, then the
baseline and the reference counter on it, calibrated on dev only.

Continues approaches/archived/experiments/synthetic v1-v3 with what the scene pipeline adds: individuals, bouts,
chorus synchrony, a flock sound bed. Lessons kept: activity is a site property with contrast >= 2 between aviaries
(v3; memory when-the-tail-beats-the-mean) and is assigned to minimise its correlation with the population.

    $PY scene/challenge.py configs        -> scene/configs/challenge/<split>_<species>_N<n>.yaml, prereg.json
    CUDA_VISIBLE_DEVICES=0 $PY scene/challenge.py compose     (every config; resumable)
    GPU env: $PY scene/challenge.py detect                  ARIA per aviary + baseline features (feature_builder)
    CUDA_VISIBLE_DEVICES=0 $PY scene/challenge.py crnn      reference CRNN seeds 0-2 per clip
    $PY scene/challenge.py evaluate                         -> data_gen/archive/results/challenge.csv, challenge_summary.json

Tags v5*: (WP-A-02) occupancy falls with N, activity grid crossed with N, the steps cut into chunks so that one failure hits one chunk
(chunk = aviary name prefix, e.g. dev_flamingo_N011):
    configs -> banks --only C (GPU) -> compose --only C -> merge -> aria --only C (GPU) -> features --only C -> features_merge
    -> crnn --only C (GPU) -> evaluate
"""
from __future__ import annotations
import argparse, datetime, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import config as C                                                  # noqa: E402

TAG = os.environ.get("CHALLENGE_TAG", "")      # v2 = S-08: flamingo from the calibration, texture layer; v3 = S-10: joint calibration, whole day; v4 = S-11: own texture profile; v5* = WP-A-02
V5 = TAG.startswith("v5")
CFG = HERE / f"configs/challenge{'_' + TAG if TAG else ''}"
SET = C.WORK / f"challenge{'_' + TAG if TAG else ''}"
POP = {"flamingo": dict(dev=[5, 11, 25, 52, 107, 161, 195], eval=[8, 15, 35, 70, 130, 180]),
       "quelea": dict(dev=[20, 40, 61, 100, 153], eval=[30, 61, 90, 153]),
       "hadada": dict(dev=[1, 2, 4, 6, 8, 10], eval=[1, 2, 3, 5, 7, 9])}
SCHEDULE = {"flamingo": ("dev_aviary_5", "flamingo"), "quelea": ("dev_aviary_1", "quelea"), "hadada": ("dev_aviary_2", "ibis")}
ACTIVITY = (0.25, 0.5, 1.0)                                         # site activity levels: contrast 4 between extremes
# per species scene parameters: flamingo from the S-06 calibration (demo_cal2 + bed); quelea as a chorus species,
# hadada sparse with clustered bouts (S-04)
PARAMS = {
    "flamingo": dict(lam_per_h=16.0, bout_scale=1.0, synchrony=dict(chorus_per_h=20, fraction=0.1, jitter_s=2.0),
                     individuals=dict(voice_between=0.5, level_db=[-24, -6]), bed=dict(calls_per_bird_h=60, level_db=-12),
                     calls_per_individual=30),
    "quelea": dict(lam_per_h=4.0, bout_scale=1.0, synchrony=dict(chorus_per_h=10, fraction=0.2, jitter_s=1.0),
                   individuals=dict(voice_between=0.5, level_db=[-18, 0]), calls_per_individual=30),
    "hadada": dict(lam_per_h=2.0, episodes=dict(per_h=1.0, length_s=300), individuals=dict(level_db=[-12, 0]),
                   calls_per_individual=20)}
HOURS = (6, 18)
TAIL = {"flamingo": ("p99", False), "quelea": ("p99", False), "hadada": ("top1pct", True)}   # (statistic, per day)
BASE_FEATURE = {"flamingo": "flock_corrected_cwr", "quelea": "confidence_weighted_rate", "hadada": "bout_rate_per_hour"}


def name(split, sp, n):
    return f"{split}_{sp}_N{n:03d}"


def assign_activity(pops: list[int], seed: int) -> list[float]:
    """levels cycled over the aviaries, the permutation with the smallest |corr(activity, log N)| out of 200"""
    rng, best = np.random.default_rng(seed), None
    base = [ACTIVITY[i % len(ACTIVITY)] for i in range(len(pops))]
    for _ in range(200):
        a = list(rng.permutation(base))
        r = abs(np.corrcoef(a, np.log(pops))[0, 1]) if len(set(a)) > 1 else 0
        if best is None or r < best[0]:
            best = (r, a)
    return best[1]


def v2_flamingo(n: int, a: float) -> dict:
    """S-08 calibrated flamingo (scene/configs/calibrated_v2.yaml). The texture's presence follows the site activity, not the
    population: real empty-positive shares are 15-33 % without a trend in N (dev_aviary_2/4/5/6), so kappa is rescaled
    to give dev_aviary_5's presence at activity a_cal = 0.75 for any n."""
    cal = yaml.safe_load((HERE / "configs/calibrated_v2.yaml").read_text())["species"]["flamingo"]
    p = {k: v for k, v in cal.items() if k not in ("n", "a")}
    p["texture"] = dict(kappa=round(cal["texture"]["kappa"] * cal["n"] / n * a / 0.75, 6), level_db=cal["texture"]["level_db"])
    return p


JOINT_N = {"dev_aviary_2": 107, "dev_aviary_4": 161, "dev_aviary_5": 52, "dev_aviary_6": 52}


def day_profile(cal: dict, av: str, field: str = "act") -> np.ndarray:
    """a dev aviary's fitted factor at 02/08/14/20 h -> 24 h (periodic, linear in log between the window centres)"""
    w = sorted((x["hour"], np.log(cal[field][x["key"]])) for x in cal["windows"] if x["aviary"] == av)
    xs = np.array([h + 0.5 for h, _ in w]); ys = np.array([y for _, y in w])
    return np.exp(np.interp(np.arange(24) + 0.5, np.r_[xs - 24, xs, xs + 24], np.r_[ys, ys, ys]))


def v3_sources() -> dict:
    """S-10 (scene/configs/calibrated_joint.yaml, results/calibration_joint_beta.csv), v4 = S-11 (calibrated_tail.yaml, its own
    texture factor): per dev aviary its day profile(s) and its site level"""
    v4 = TAG == "v4" or V5
    cal = yaml.safe_load((HERE / f"configs/calibrated_{'tail' if v4 else 'joint'}.yaml").read_text())
    beta = float(pd.read_csv(C.RESULTS / f"calibration_joint{'_tail' if v4 else ''}_beta.csv").set_index("trial").beta[cal["trial"]])
    out = {}
    for av, n in JOINT_N.items():
        prof = day_profile(cal, av)
        out[av] = dict(n=n, profile=prof, site=float(np.exp(np.log(prof).mean() - beta * np.log(n / 52))),
                       tex=day_profile(cal, av, "tex") if v4 else None)
    return dict(shared=cal["shared"], beta=beta, sources=out)


def v3_flamingo(n: int, src: str, S: dict) -> tuple[dict, float]:
    """the source aviary's day profile moved to population n with the fitted beta: act(h) = act_src(h) * (n / n_src)^beta"""
    p, s = S["shared"], S["sources"][src]
    act = s["profile"] * (n / s["n"]) ** S["beta"]
    peak = float(act.max())
    sp = dict(lam_per_h=round(p["lam_per_h"] * peak, 4), bout_scale=round(p["bout_scale"], 3),
              synchrony=dict(chorus_per_h=round(p["chorus_per_h"] * peak, 4),
                             fraction=round(float(np.clip(p["f0"] * (n / 52) ** p["gamma"], 0, 1)), 4), jitter_s=2.0),
              individuals=dict(voice_between=0.5, level_db=[round(p["level_hi"] - 18, 2), round(p["level_hi"], 2)]),
              calls_per_individual=20, profile=[round(float(x), 4) for x in act / peak],
              texture=dict(kappa=round(p["kappa"] * 52 / n * peak, 6), level_db=round(p["tex_db"], 2), pool="flamingo_all"))
    if s.get("tex") is not None:                                     # v4: texture by its own profile, not moved by beta (no N trend)
        tp = float(s["tex"].max())
        sp["texture"].update(kappa=round(p["kappa"] * 52 / n * tp, 6), profile=[round(float(x), 4) for x in s["tex"] / tp])
    return sp, float(np.exp(np.log(act).mean()))


def assign_sources(pops: list[int], S: dict, seed: int) -> list[str]:
    """dev aviaries cycled as day-profile sources, the permutation with the smallest |corr(site level, log N)| out of 200"""
    rng, best, names = np.random.default_rng(seed), None, list(S["sources"])
    base = [names[i % len(names)] for i in range(len(pops))]
    for _ in range(200):
        a = list(rng.permutation(base))
        r = abs(np.corrcoef([S["sources"][x]["site"] for x in a], np.log(pops))[0, 1])
        if best is None or r < best[0]:
            best = (r, a)
    return best[1]


# WP-A-02 / approaches/ablation/synthetic/prereg.json. Grid and call source are frozen there; v5mix = its counter-check, v5smoke = code test
PREREG = C.ROOT / "approaches/ablation/synthetic/prereg.json"
V5_GRID = {"v5": {"flamingo": ([5, 8, 11, 15, 25, 52, 107, 161], (1, 2)), "quelea": ([30, 61, 100, 153], (1,)), "hadada": ([2, 4, 6, 8], (1,))},
           "v5mix": {"flamingo": ([5, 8, 11, 15, 25, 52, 107, 161], (1,))},
           "v5smoke": {"flamingo": ([5, 11, 52, 161], (1,)), "quelea": ([30, 153], (1,)), "hadada": ([2, 8], (1,))}}
V5_ACT = {"v5": ACTIVITY, "v5mix": ACTIVITY, "v5smoke": (0.25, 1.0)}
V5_CALLS = {"v5": "wpe_full_s0_g1", "v5mix": "mix_wpe_full_s0_g1", "v5smoke": "wpe_full_s0_g1"}
# two days, so that the switch `days` has something to act on; flamingo every 2nd clip of two whole days = the clips of one (its bouts
# are not used, the FI reads single clips); quelea and hadada keep every clip, their bouts need the real spacing, hence 12 h per day
V5_SCHEDULE = {"flamingo": dict(aviary="dev_aviary_5", species="flamingo", days=["d1", "d2"], hours=[0, 24], stride=2),
               "quelea": dict(aviary="dev_aviary_1", species="quelea", days=["d1", "d2"], hours=list(HOURS)),
               "hadada": dict(aviary="dev_aviary_2", species="ibis", days=["d2", "d3"], hours=list(HOURS))}


def v5_name(split, sp, n, a, rep):
    return f"{name(split, sp, n)}_a{int(round(a * 100)):03d}_r{rep}"


def occupancy_target(n: float, rule: dict) -> float:
    return float(1 - np.exp(-rule["tau0"] * (n / 52) ** rule["beta"]))


def texture_presence(n: float, rule: dict) -> float:
    """share of clips with texture so that ARIA's occupancy at activity 1 is the rule's: occ = p h + (1 - p) c(N)"""
    c = float(np.interp(np.log(n), np.log(rule["c_n"]), rule["c"]))
    return float(np.clip((occupancy_target(n, rule) - c) / (rule["h"] - c), 0.02, 0.97))


def tau_for(presence: float, shape: np.ndarray) -> float:
    """tau with mean over the hours of 1 - exp(-tau shape) = presence"""
    lo, hi = 0.0, 100.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.mean(1 - np.exp(-mid * shape)) < presence else (lo, mid)
    return (lo + hi) / 2


def gmean(x) -> float:
    return float(np.exp(np.mean(np.log(x))))


def v5_flamingo(n: int, a: float, src: str, S: dict, rule: dict) -> dict:
    """As v3_flamingo, except: a source aviary lends only the shape of its day, its level is removed, so the activity contrast between
    aviaries is exactly the contrast of a; the texture's presence comes from the occupancy rule (rises with N) and scales with a."""
    p, s = S["shared"], S["sources"][src]
    level = a * gmean([x["site"] for x in S["sources"].values()]) * (n / 52) ** S["beta"]
    act = s["profile"] / gmean(s["profile"]) * level
    peak = float(act.max())
    shape = s["tex"] / gmean(s["tex"])
    return dict(lam_per_h=round(p["lam_per_h"] * peak, 4), bout_scale=round(p["bout_scale"], 3),
                synchrony=dict(chorus_per_h=round(p["chorus_per_h"] * peak, 4),
                               fraction=round(float(np.clip(p["f0"] * (n / 52) ** p["gamma"], 0, 1)), 4), jitter_s=2.0),
                individuals=dict(voice_between=0.5, level_db=[round(p["level_hi"] - 18, 2), round(p["level_hi"], 2)]),
                calls_per_individual=20, profile=[round(float(x), 4) for x in act / peak],
                texture=dict(kappa=round(tau_for(texture_presence(n, rule), shape) * a * float(shape.max()) / n, 6), level_db=round(p["tex_db"], 2),
                             pool="flamingo_all", profile=[round(float(x), 4) for x in shape / shape.max()]))


def v5_other(sp: str, a: float) -> dict:
    """S-07's parameters; activity = bout rate and chorus rate times a"""
    p = yaml.safe_load(yaml.safe_dump(PARAMS[sp]))
    if "synchrony" in p:
        p["synchrony"]["chorus_per_h"] = round(p["synchrony"]["chorus_per_h"] * a, 4)
    return p | dict(calls_per_individual=20, a=[round(a * 0.9, 4), round(a * 1.1, 4)])


def v5_configs() -> list[dict]:
    if hashlib.sha256(PREREG.read_bytes()).hexdigest() != PREREG.with_suffix(".sha256").read_text().split()[0]:
        raise SystemExit(f"{PREREG} no longer matches its frozen hash")
    S, rule, rows = v3_sources(), json.loads((HERE / "configs/occupancy_rule.json").read_text()), []
    smoke = TAG == "v5smoke"
    for sp, (pops, reps) in V5_GRID[TAG].items():
        for split in ("dev", "eval"):
            cells = [(n, a, r) for n in pops for a in V5_ACT[TAG] for r in reps]
            rng = np.random.default_rng(int(hashlib.md5(f"{sp}/{split}/sources".encode()).hexdigest()[:6], 16))
            src = rng.permutation([list(S["sources"])[i % len(S["sources"])] for i in range(len(cells))])
            for (n, a, r), s in zip(cells, src):
                av = v5_name(split, sp, n, a, r)
                p = v5_flamingo(n, a, str(s), S, rule) if sp == "flamingo" else v5_other(sp, a)
                if sp == "flamingo":
                    p["a"] = [0.5, 1.0]
                scene = f"challenge_{TAG}_{av}"
                p.update(n=n, callbank=scene)                        # each aviary its own individuals, generated by its own task (banks)
                sched = dict(V5_SCHEDULE[sp])
                if smoke:                                            # the whole day's shape in a few hundred clips
                    sched["stride"] = 40 if sp == "flamingo" else 20
                    p["calls_per_individual"] = 5
                cfg = dict(name=scene, seed=int(hashlib.md5(av.encode()).hexdigest()[:6], 16), generator=V5_CALLS[TAG], aviary=av,
                           schedule=sched, background=dict(level_db=-6), species={sp: p})
                (CFG / f"{av}.yaml").write_text(f"# WP-A-02 {split} aviary, {sp} N={n}, activity {a}, repetition {r} (scene/challenge.py configs)\n"
                                                + yaml.safe_dump(cfg, sort_keys=False))
                rows.append(dict(aviary=av, split=split, species=sp, n=n, activity=a, rep=r, source=str(s)))
    return rows


def configs() -> None:
    CFG.mkdir(parents=True, exist_ok=True)
    rows = v5_configs() if V5 else []
    for sp, splits in ({} if V5 else POP).items():
        if TAG in ("v2", "v3", "v4") and sp != "flamingo":
            continue                                                 # quelea and hadada scenes are S-07's, unchanged
        for split, pops in splits.items():
            seed = int(hashlib.md5(f"{sp}/{split}".encode()).hexdigest()[:6], 16)
            if TAG in ("v3", "v4"):
                S = v3_sources()
                src = assign_sources(pops, S, seed)
            act = assign_activity(pops, seed=seed)
            for i, (n, a) in enumerate(zip(pops, act)):
                av, sched = SCHEDULE[sp]
                hours = list(HOURS)
                if TAG in ("v3", "v4"):                              # S-10/11: whole day, activity = the source's profile at n
                    p, a = v3_flamingo(n, src[i], S)
                    p.update(n=n, a=[0.5, 1.0]); hours = [0, 24]
                else:
                    p = v2_flamingo(n, float(a)) if TAG == "v2" else {k: v for k, v in PARAMS[sp].items()}
                    p.update(n=n, a=[round(float(a) * 0.9, 3), round(min(float(a) * 1.1, 1.0), 3)])
                cfg = dict(name=f"challenge{'_' + TAG if TAG else ''}_{name(split, sp, n)}", seed=int(hashlib.md5(name(split, sp, n).encode()).hexdigest()[:6], 16),
                           generator="cfm_g2", aviary=name(split, sp, n),
                           schedule=dict(aviary=av, species=sched, days=["d1"], hours=hours),
                           background=dict(level_db=-6), species={sp: p})
                (CFG / f"{name(split, sp, n)}.yaml").write_text(
                    f"# WP-S-07 {split} aviary, {sp} N={n}, site activity {a} (generated by scene/challenge.py configs)\n"
                    + yaml.safe_dump(cfg, sort_keys=False))
                rows.append(dict(aviary=name(split, sp, n), split=split, species=sp, n=n, activity=float(a),
                                 **({"source": src[i]} if TAG in ("v3", "v4") else {})))
    t = pd.DataFrame(rows)
    (SET).mkdir(parents=True, exist_ok=True)
    t.to_csv(SET / "aviaries.csv", index=False)
    for sp, g in t.groupby("species"):
        print(f"  {sp}: corr(activity, log N) dev {np.corrcoef(g[g.split == 'dev'].activity, np.log(g[g.split == 'dev'].n))[0, 1]:+.2f} "
              f"eval {np.corrcoef(g[g.split == 'eval'].activity, np.log(g[g.split == 'eval'].n))[0, 1]:+.2f}")
    prereg = dict(frozen=datetime.datetime.now().isoformat(timespec="seconds"),
                  systems={"baseline": "one rate per individual on the baseline feature " + json.dumps(BASE_FEATURE),
                           "reference": "one rate per individual on the reference CRNN statistic " + json.dumps(TAIL) + ", median over seeds 0-2",
                           "yang": "flamingo only: OLS on (mu, sigma) of the CRNN counts, seed median"},
                  calibration="dev aviaries only; eval scored once", test="paired Wilcoxon on |error| per eval aviary, per species and pooled",
                  configs_sha256=hashlib.sha256("".join(sorted(p.read_text() for p in CFG.glob("*.yaml"))).encode()).hexdigest())
    if V5:
        prereg |= dict(prereg=str(PREREG), prereg_sha256=hashlib.sha256(PREREG.read_bytes()).hexdigest())
    (SET / "prereg.json").write_text(json.dumps(prereg, indent=1))


def banks(only: str | None = None) -> None:
    """v5*: the call banks of a chunk (GPU), apart from composing (CPU); a bank is written at its end, so a killed run repeats it"""
    from callbank import build
    from individuals import sample_individuals
    for p in sorted(CFG.glob(f"{only or ''}*.yaml")):
        cfg = yaml.safe_load(p.read_text())
        for sp, sc in cfg["species"].items():
            if (C.WORK / "scenes" / sc["callbank"] / "callbank/callbank.parquet").exists():
                continue
            ind = sample_individuals(sp, sc["n"], {**sc.get("individuals", {}), "a": sc.get("a", [0.3, 0.9])}, seed=cfg["seed"])
            build(sc["callbank"], ind, sc["calls_per_individual"], cfg["generator"], cfg["seed"])
            print(f"  bank {sc['callbank']}: {sc['n']} x {sc['calls_per_individual']} calls", flush=True)


def compose_all(only: str | None = None) -> None:
    from compose import compose
    for p in sorted(CFG.glob(f"{only or ''}*.yaml")):
        root = C.WORK / "scenes" / yaml.safe_load(p.read_text())["name"]
        if (root / "clips.parquet").exists():
            continue
        compose(p)


def merged(split: str) -> Path:
    """one aviary root per split with links to the scene aviaries + merged aviary_config.json / ground_truth.csv"""
    root = SET / split / "aviaries"
    root.mkdir(parents=True, exist_ok=True)
    cfgs, gts = {}, []
    for p in sorted(CFG.glob(f"{split}_*.yaml")):
        cfg = yaml.safe_load(p.read_text())
        src = C.WORK / "scenes" / cfg["name"] / "aviaries"
        link = root / cfg["aviary"]
        if not link.exists():   # hard-linked copy, not a symlink: feature_builder's audio index does not follow symlinked dirs
            subprocess.run(["cp", "-al", str(src / cfg["aviary"]), str(link)], check=True)
        cfgs |= json.loads((src / "aviary_config.json").read_text())
        gts.append(pd.read_csv(src / "ground_truth.csv"))
    (root / "aviary_config.json").write_text(json.dumps(cfgs, indent=1))
    pd.concat(gts).to_csv(root / "ground_truth.csv", index=False)
    return root


def detector_env() -> dict:
    sys.path.insert(0, str(C.BASE))
    from run_baseline import gpu_env
    env = gpu_env(); env.pop("CUDA_VISIBLE_DEVICES", None); env["FEATURE_ANY_AVIARY"] = "1"
    return env


def split_of(only: str | None) -> tuple:
    return ("dev", "eval") if not only else (only.split("_")[0],)


def aria(only: str | None = None) -> None:
    """v5*: ARIA on a chunk, one process (the settings of detect); finished aviaries are skipped. Run `merge` first."""
    env = detector_env()
    for split in split_of(only):
        root, det = SET / split / "aviaries", SET / split / "detections"
        det.mkdir(parents=True, exist_ok=True)
        for avd in sorted(root.glob(f"{only or ''}*/")):
            o = det / f"{avd.name}_detections.csv"
            if not (o.exists() and o.stat().st_size):
                subprocess.run([str(C.VENV / "bin/aria-inference"), "detect", "--input", str(avd), "--output", str(o), "--model-dir", str(C.BASE / "models"),
                                "--min-confidence", "0.05"], check=True, env=env, stdout=open(det / f"{avd.name}.log", "w"), stderr=subprocess.STDOUT)
            print(f"  aria {split} {avd.name}", flush=True)


def features(only: str, workers: int = 8) -> None:
    """v5*: feature_builder on a chunk (as detect, 16 workers on the whole split would be one task of many hours), audio roots per aviary"""
    env, split = detector_env(), only.split("_")[0]
    root, det = SET / split / "aviaries", SET / split / "detections"
    part = SET / split / "features_parts"
    tmp = part / only / "detections"
    tmp.mkdir(parents=True, exist_ok=True)
    out = part / f"{only}.csv"
    if out.exists():
        return
    avs = sorted(p.name for p in root.glob(f"{only}*/"))
    for av in avs:
        link = tmp / f"{av}_detections.csv"
        if not link.is_symlink():
            link.symlink_to(det / link.name)
    gt = pd.read_csv(root / "ground_truth.csv")
    gt[gt.aviary_id.isin(avs)].to_csv(part / only / "ground_truth.csv", index=False)
    subprocess.run([str(C.VENV / "bin/python"), str(C.BASE / "scripts/normalize_detections.py"), str(tmp)], check=True, env=env)
    subprocess.run([str(C.VENV / "bin/python"), str(C.BASE / "repo/feature_builder.py"), "--detections-dir", str(tmp),
                    "--aviary-csv", str(part / only / "ground_truth.csv"), "--aviary-config", str(root / "aviary_config.json"),
                    *[x for av in avs for x in ("--audio-root", str(root / av))], "--device", "cuda", "--workers", str(workers),
                    "--output", str(out)], check=True, env=env, stdout=open(part / f"{only}.log", "w"), stderr=subprocess.STDOUT)


def features_merge() -> None:
    for split in ("dev", "eval"):
        pd.concat([pd.read_csv(p) for p in sorted((SET / split / "features_parts").glob("*.csv"))]).to_csv(SET / split / "features.csv", index=False)


def detect(jobs: int = 2) -> None:
    env = detector_env()
    from concurrent.futures import ThreadPoolExecutor
    for split in ("dev", "eval"):
        root = merged(split)
        det = SET / split / "detections"; det.mkdir(parents=True, exist_ok=True)
        avs = sorted(p.name for p in root.iterdir() if p.is_dir())

        def one(av):
            o = det / f"{av}_detections.csv"
            if not (o.exists() and o.stat().st_size):
                subprocess.run([str(C.VENV / "bin/aria-inference"), "detect", "--input", str(root / av), "--output", str(o),
                                "--model-dir", str(C.BASE / "models"), "--min-confidence", "0.05"], check=True, env=env,
                               stdout=open(det / f"{av}.log", "w"), stderr=subprocess.STDOUT)
            return av

        with ThreadPoolExecutor(jobs) as pool:
            for av in pool.map(one, avs):
                print(f"  aria {split} {av}", flush=True)
        subprocess.run([str(C.VENV / "bin/python"), str(C.BASE / "scripts/normalize_detections.py"), str(det)], check=True, env=env)
        subprocess.run([str(C.VENV / "bin/python"), str(C.BASE / "repo/feature_builder.py"), "--detections-dir", str(det),
                        "--aviary-csv", str(root / "ground_truth.csv"), "--aviary-config", str(root / "aviary_config.json"),
                        "--audio-root", str(root), "--device", "cuda", "--workers", "16", "--output", str(SET / split / "features.csv")],
                       check=True, env=env, stdout=open(SET / split / "features.log", "w"), stderr=subprocess.STDOUT)


def crnn(only: str | None = None) -> None:
    import soundfile as sf, torch
    sys.path.insert(0, str(C.APPR / "new_approach"))
    from crnn import CRNN
    model_sp = {"flamingo": "flamingo", "quelea": "quelea", "hadada": "ibis"}
    for split in split_of(only):
        root = SET / split / "aviaries" if V5 else merged(split)
        out = SET / split / "crnn"; out.mkdir(exist_ok=True)
        for avd in sorted(p for p in root.glob(f"{only or ''}*/") if p.is_dir()):
            sp = avd.name.split("_")[1]
            o = out / f"{avd.name}.parquet"
            if o.exists():
                continue
            files = sorted(avd.rglob("*.wav"))
            x = torch.from_numpy(np.stack([sf.read(f, dtype="float32")[0] for f in files]))
            rows = {"file": [f.name for f in files], "day": [f.parent.name for f in files]}
            for s in (0, 1, 2):
                m = CRNN().cuda(); m.load_state_dict(torch.load(C.APPR / f"new_approach/models/{model_sp[sp]}_seed{s}/best.pt", map_location="cuda")); m.eval()
                with torch.no_grad():
                    rows[f"seed{s}"] = torch.cat([m(x[i:i + 256].cuda()).cpu() for i in range(0, len(x), 256)]).numpy()
            pd.DataFrame(rows).to_parquet(o, index=False)
            print(f"  crnn {split} {avd.name}: {len(files)} clips", flush=True)


def stat(x: np.ndarray, kind: str) -> float:
    return float(np.percentile(x, 99)) if kind == "p99" else float(np.sort(x)[-max(1, len(x) // 100):].mean())


def evaluate() -> None:
    from scipy.stats import spearmanr, wilcoxon
    av = pd.read_csv(SET / "aviaries.csv")
    feats = pd.concat([pd.read_csv(SET / s / "features.csv") for s in ("dev", "eval")])
    feats["species"] = feats.species.str.lower()
    rows = []
    for r in av.itertuples():
        c = pd.read_parquet(SET / r.split / "crnn" / f"{r.aviary}.parquet")
        kind, per_day = TAIL[r.species]
        per_seed = [np.mean([stat(g[f"seed{s}"].to_numpy(), kind) for _, g in c.groupby("day")]) if per_day else stat(c[f"seed{s}"].to_numpy(), kind)
                    for s in (0, 1, 2)]
        name_ = {"flamingo": "greater flamingo", "quelea": "red-billed quelea", "hadada": "hadada ibis"}[r.species]
        f = feats[(feats.aviary == r.aviary) & (feats.species == name_)]
        mu = np.median([c[f"seed{s}"].mean() for s in (0, 1, 2)]); sd = np.median([c[f"seed{s}"].std() for s in (0, 1, 2)])
        rows.append(dict(aviary=r.aviary, split=r.split, species=r.species, n=r.n, activity=r.activity,
                         reference=float(np.median(per_seed)), baseline=float(f[BASE_FEATURE[r.species]].iloc[0]) if len(f) else np.nan,
                         mu=mu, sigma=sd))
    t = pd.DataFrame(rows)
    out = []
    for sp, g in t.groupby("species"):
        dev, ev = g[g.split == "dev"], g[g.split == "eval"]
        for system in ("baseline", "reference"):
            rate = (dev[system] / dev.n).mean()
            pred = np.maximum(np.round(ev[system] / rate), 0)
            out += [dict(species=sp, system=system, aviary=a, n=n, activity=act, pred=p) for a, n, act, p in zip(ev.aviary, ev.n, ev.activity, pred)]
        if sp == "flamingo":
            X = np.c_[dev.mu, dev.sigma, np.ones(len(dev))]; w = np.linalg.lstsq(X, dev.n.to_numpy(float), rcond=None)[0]
            pred = np.maximum(np.round(np.c_[ev.mu, ev.sigma, np.ones(len(ev))] @ w), 0)
            out += [dict(species=sp, system="yang", aviary=a, n=n, activity=act, pred=p) for a, n, act, p in zip(ev.aviary, ev.n, ev.activity, pred)]
    o = pd.DataFrame(out).assign(err=lambda x: (x.pred - x.n).abs(), rel=lambda x: (x.pred - x.n).abs() / x.n)
    o.to_csv(C.RESULTS / f"challenge{'_' + TAG if TAG else ''}.csv", index=False)
    summ = {}
    for sp, g in o.groupby("species"):
        p = g.pivot(index="aviary", columns="system", values="err")
        summ[sp] = {s: dict(mae=float(p[s].mean()), median_rel=float(g[g.system == s].rel.median()),
                            spearman_pred_n=float(spearmanr(g[g.system == s].pred, g[g.system == s].n)[0]),
                            corr_signed_err_activity=float(np.corrcoef(g[g.system == s].pred - g[g.system == s].n, g[g.system == s].activity)[0, 1]))
                    for s in p}
        if "baseline" in p and "reference" in p and (p.baseline != p.reference).any():
            w = wilcoxon(p.baseline, p.reference)
            summ[sp]["wilcoxon_baseline_vs_reference"] = dict(p=float(w.pvalue), reference_better=int((p.reference < p.baseline).sum()), n=len(p))
    (C.RESULTS / f"challenge{'_' + TAG if TAG else ''}_summary.json").write_text(json.dumps(summ, indent=1))
    print(o.groupby(["species", "system"])[["err", "rel"]].agg(["mean", "median"]).round(2).to_string())
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["configs", "compose", "detect", "crnn", "evaluate", "banks", "merge", "aria", "features", "features_merge"])
    ap.add_argument("--only", help="v5*: chunk, an aviary name prefix")
    a = ap.parse_args()
    {"configs": configs, "detect": detect, "evaluate": evaluate, "features_merge": features_merge, "merge": lambda: [merged(x) for x in ("dev", "eval")],
     "compose": lambda: compose_all(a.only), "crnn": lambda: crnn(a.only), "banks": lambda: banks(a.only), "aria": lambda: aria(a.only),
     "features": lambda: features(a.only)}[a.step]()
