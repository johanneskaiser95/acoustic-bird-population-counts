#!/usr/bin/env python3
"""Baseline stage-2 features on clip subsets (WP-807, WP-811): the official feature_builder.py,
imported unchanged, fed only the ARIA segments and detections of one regime.

Why import instead of running the script on filtered CSVs: one AcousticIndexExtractor per aviary
keeps its per-segment cache across subsets, so a segment's maad indices are computed once.
Spectrograms on CPU (the GPU is shared); the 'all' subset goes through the same path, so it is
checked against the stored stage-2 features instead of being copied from them.

Subsets per (aviary, species): all | einzel | chor. Real clips: results/regime/<aviary>.csv (WP-805;
non-target clips are einzel). Synthetic v3 aviaries: `est` = the WP-805 rule on the v3 counters
(target = CRNN >= 0.5 or ARIA >= 0.3, chor = target and CRNN >= theta_c), `true` = the build labels
(chor = n_calls >= 2: the generator draws k ~ Binomial(P, c) birds per clip, one call each).

Eval (WP-810, only after the regime_rules freeze, checked here): the same subsets on the six target
eval aviaries, N unknown (feature_builder only stores it), and for hadada also per day
(`<subset>@<day>`, no acoustic indices: the bout rate needs none) for the day-level test.

    ./subsets.py real                      -> results/regime_baseline/features_real.csv
    ./subsets.py eval                      -> results/regime_baseline/features_eval.csv
    ./subsets.py synthetic <dev|eval|test> -> results/regime_synthetic/regime_<split>.csv, features_<split>.csv
"""
from __future__ import annotations
import importlib.util, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

os.environ["CUDA_VISIBLE_DEVICES"] = ""                                    # feature_builder probes torch.cuda
HERE = Path(__file__).resolve().parent
APPR = HERE.parents[1]
DATA = APPR.parent / "data"
RES = HERE / "results"
_spec = importlib.util.spec_from_file_location("feature_builder", APPR / "baseline/repo/feature_builder.py")
FB = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(FB)
FB.tqdm = None                                                            # no progress bars in the logs

NORM = {"flamingo": "greater flamingo", "hadada": "hadada ibis", "quelea": "red billed quelea"}
ARIA = {"flamingo": ("Greater Flamingo", "American Flamingo", "Chilean Flamingo"), "hadada": ("Hadada Ibis",)}
DEV = {"flamingo": {"dev_aviary_2": 107, "dev_aviary_4": 161, "dev_aviary_5": 52, "dev_aviary_6": 52},
       "quelea": {"dev_aviary_1": 153, "dev_aviary_3": 61}, "hadada": {"dev_aviary_2": 6, "dev_aviary_4": 4}}
EVAL = {"flamingo": ("eval_aviary_4", "eval_aviary_8"), "quelea": ("eval_aviary_1", "eval_aviary_2"),
        "hadada": ("eval_aviary_6", "eval_aviary_7")}
PER_DAY = ("hadada",)                                                     # day-level test only for the ibis
THETA_C = {"flamingo": 3.0, "hadada": 2.0}                              # results/regime_threshold.csv (WP-805)
TARGET_CRNN, TARGET_ARIA = 0.5, 0.3
KEEP = {"recording_hours": "h_sub", "total_detections": "detections", "confidence_weighted_rate": "cwr",
        "bout_rate_per_hour": "bout_rate", "flock_corrected_cwr": "fcwr", "flock_index": "flock_index",
        "positive_audio_fraction": "occupancy", "acoustic_positive_window_count": "n_pos_acoustic",
        "acoustic_background_window_count": "n_bg_acoustic"}
MAX_SEG = 1500                                                            # feature_builder defaults
SYN = lambda split: DATA / f"synthetic_{split}"


def run(job) -> list[dict]:
    """One aviary: parse its detections once, then every (species, subset) with a shared extractor."""
    name, det, root, days, species, workers = job                        # species: [(sp, N, {subset: files|None})]
    segs, dets = FB.parse_aria_inference_csv(str(det), day_mapping=days)
    ext = FB.AcousticIndexExtractor([str(root)], FB.DEFAULT_SPECIES_BANDS, FB.NARROW_SPECIES_BANDS, device="cpu",
                                    max_workers=workers)
    h_all, rows = FB.compute_audio_hours(segs), []
    for sp, n, subsets in species:
        gt = FB.AviaryGroundTruth(name, {NORM[sp]: n}, {NORM[sp]: NORM[sp]}, {NORM[sp]: ""})
        for sub, files in subsets.items():
            s = segs if files is None else [x for x in segs if x["file_base"] in files]
            d = dets if files is None else [x for x in dets if x["file_base"] in files]
            f = FB.extract_target_species_features(name, gt, s, d, [name], FB.EmbeddingCache(None), None if "@" in sub else ext,
                                                   FB.DEFAULT_BOUT_GAP_SECONDS, MAX_SEG, MAX_SEG, MAX_SEG) if s else []
            p = f[0].payload if f else {}
            rows.append(dict(aviary=name, species=sp, N=n, subset=sub, n_clips=len(s), h_all=h_all,
                             **{v: p.get(k, 0.0 if k in ("total_detections", "confidence_weighted_rate", "bout_rate_per_hour")
                                         else np.nan) for k, v in KEEP.items()}))
            if not f:
                rows[-1]["h_sub"] = FB.compute_audio_hours(s) if s else np.nan
            print({k: rows[-1][k] for k in ("aviary", "species", "subset", "n_clips", "cwr", "fcwr")}, flush=True)
    return rows


def _pool(jobs, out: Path, procs: int) -> pd.DataFrame:
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(procs) as ex:
        rows = [r for rs in ex.map(run, jobs) for r in rs]
    out.parent.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(rows).sort_values(["species", "aviary", "subset"])
    t.to_csv(out, index=False)
    return t


def real_regime(av: str, sp: str) -> pd.DataFrame:
    return pd.read_csv(RES / "regime" / f"{av}.csv").query("species == @sp")


def real(procs: int = 6, workers: int = 5) -> pd.DataFrame:
    days = FB.load_aviary_day_mappings(str(APPR / "baseline/repo/aviary_config.json"))
    per = {}
    for sp, dev in DEV.items():
        for av, n in dev.items():
            r = real_regime(av, sp)
            per.setdefault(av, []).append((sp, n, {"all": None, "einzel": set(r["clip"][r.regime == "einzel"]),
                                                   "chor": set(r["clip"][r.regime == "chor"])}))
    jobs = [(av, APPR / f"baseline/detections/{av}_detections.csv", DATA / "biodcase2026" / av, days.get(av, {}), sp, workers)
            for av, sp in sorted(per.items())]
    return _pool(jobs, RES / "regime_baseline/features_real.csv", procs)


def frozen(log: bool = False) -> dict:
    """Raises unless the regime_rules pre-registration covers every *.py here, unchanged."""
    spec = importlib.util.spec_from_file_location("freeze", APPR / "archived/custom_1/freeze.py")
    fr = importlib.util.module_from_spec(spec); spec.loader.exec_module(fr)
    return fr.check(HERE, "regime_rules", current=["*.py"], log=log)


def real_eval(procs: int = 6, workers: int = 5) -> pd.DataFrame:
    frozen(log=True)
    days = FB.load_aviary_day_mappings(str(APPR / "baseline/repo/eval_aviary_config.json"))
    split = lambda g: {"einzel": set(g["clip"][g.regime == "einzel"]), "chor": set(g["clip"][g.regime == "chor"])}
    per = {}
    for sp, avs in EVAL.items():
        for av in avs:
            r = real_regime(av, sp)
            subs = {"all": None, **split(r)}
            if sp in PER_DAY:
                for day, g in r.groupby("day"):
                    subs.update({f"all@{day}": set(g["clip"]), **{f"{k}@{day}": v for k, v in split(g).items()}})
            per.setdefault(av, []).append((sp, 0, subs))
    jobs = [(av, APPR / f"baseline/detections/{av}_detections.csv", DATA / "biodcase2026" / av, days.get(av, {}), sp, workers)
            for av, sp in sorted(per.items())]
    return _pool(jobs, RES / "regime_baseline/features_eval.csv", procs)


# ---- synthetic v3 (WP-811) ------------------------------------------------------------------------
def syn_aviaries(split: str) -> dict:
    gt = pd.read_csv(SYN(split) / "aviaries_v3/ground_truth.csv")
    return {a: (a.rsplit("_N", 1)[0], int(n)) for a, n in zip(gt.aviary_id, gt["count"]) if a.rsplit("_N", 1)[0] in THETA_C}


def syn_regime(split: str) -> pd.DataFrame:
    """Per clip: true calls, CRNN (median of the three plain v3 counters), ARIA target confidence,
    and both regimes."""
    lab = pd.read_csv(SYN(split) / "aviaries_v3/labels.csv")
    out = []
    for av, (sp, n) in syn_aviaries(split).items():
        d = lab[lab.aviary_id == av][["aviary_id", "day", "file", "n_calls"]].rename(columns={"aviary_id": "aviary"})
        cr = pd.concat([pd.read_csv(SYN(split) / f"crnn_v3/{sp}_seed{s}/clips_{av}.csv").set_index("file")["count"]
                        for s in range(3)], axis=1).median(1)
        det = pd.read_csv(SYN(split) / f"baseline_v3/detections/{av}_detections.csv")
        conf = det[det.Species.isin(ARIA[sp])].groupby("File").Confidence.max()
        d = d.assign(species=sp, N=n, crnn=d.file.map(cr).round(3), aria_conf=d.file.map(conf).fillna(0.0))
        d["target_true"], d["chor_true"] = d.n_calls >= 1, d.n_calls >= 2
        d["target_est"] = (d.crnn >= TARGET_CRNN) | (d.aria_conf >= TARGET_ARIA)
        d["chor_est"] = d.target_est & (d.crnn >= THETA_C[sp])
        out.append(d)
    t = pd.concat(out)
    (RES / "regime_synthetic").mkdir(parents=True, exist_ok=True)
    t.to_csv(RES / f"regime_synthetic/regime_{split}.csv", index=False)
    return t


def synthetic(split: str, procs: int = 6, workers: int = 5) -> pd.DataFrame:
    reg = syn_regime(split)
    days = json.loads((SYN(split) / "aviaries_v3/aviary_config.json").read_text())
    jobs = []
    for av, g in reg.groupby("aviary"):
        subs = {"all": None}
        for src in ("true", "est"):
            subs[f"einzel_{src}"], subs[f"chor_{src}"] = set(g.file[~g[f"chor_{src}"]]), set(g.file[g[f"chor_{src}"]])
        jobs.append((av, SYN(split) / f"baseline_v3/detections/{av}_detections.csv", SYN(split) / "aviaries_v3" / av,
                     days[av]["day_mapping"], [(g.species.iloc[0], int(g.N.iloc[0]), subs)], workers))
    return _pool(jobs, RES / f"regime_synthetic/features_{split}.csv", procs)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 200):
        if cmd == "real":
            print(real())
        elif cmd == "eval":
            print(real_eval())
        elif cmd == "synthetic" and len(sys.argv) > 2:
            print(synthetic(sys.argv[2]))
        else:
            sys.exit(__doc__)
