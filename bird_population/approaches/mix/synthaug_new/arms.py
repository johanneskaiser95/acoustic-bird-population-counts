"""Arms, seeds, paths of WP-G-10 and the importer that lets the original folders be used side by side.

    A  original snippet pool (the reference recipe, retrained: measures the retraining noise)
    B  every training call position is real or its generated twin, 1:1 (WING paper, experiment 2)
    C  every training call position is the generated twin

A twin is one generated call with the conditions (call type, duration, voice) of the real training call it replaces,
so B and C keep the pool's size, order and recording ids. The original builders then draw the same backgrounds,
interferers, gains and onsets in every arm; only the calls differ (build.py checks this).
"""
from __future__ import annotations
import importlib.util, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
APPR = HERE.parents[1]
ROOT = APPR.parent
DATA = ROOT / "data/mix/synthaug"                # pools, clip sets, checkpoints, per-clip counts (gitignored)
RESULTS = HERE / "results"
PREREG = HERE / "prereg.json"
PREDICTIONS = HERE / "predictions.csv"
R1 = APPR / "r1_yang_crnn"                       # flamingo builder + training
CRNN_R1 = APPR / "archived/crnn_r1"              # quelea / ibis builder + training
ABLATION = APPR / "ablation"
DATA_GEN = ROOT / "data_gen/archive"

ARMS = ("A", "B", "C")
GENERATOR = "cfm_g2"                             # best learned version in data_gen/results/downstream.csv
SPECIES = {   # dg = data_gen species name; calls = the original snippet table; sfx = the flamingo set is variant v2
    "flamingo": dict(dg="flamingo", orig=ROOT / "data/synthetic_flamingo", calls="snippets_flamingo_v2.csv", sfx="_v2"),
    "quelea": dict(dg="quelea", orig=ROOT / "data/synthetic_quelea", calls="snippets.csv", sfx=""),
    "ibis": dict(dg="hadada", orig=ROOT / "data/synthetic_ibis", calls="snippets.csv", sfx=""),
}
# one flamingo seed moves eval by 4-6 MAE (WP-K-107): ten seeds where the comparison A vs B is the main question
SEEDS = {sp: {arm: list(range(10)) if sp == "flamingo" and arm in "AB" else [0, 1, 2] for arm in ARMS} for sp in SPECIES}
# the reference's switches (ablation/config.py REFERENCE); quelea's reference is the baseline CWR, its counter is
# evaluated in the CRNN configuration it would have
CONFIG = {"flamingo": ("crnn", "tail", "plain"), "quelea": ("crnn", "tail", "plain"), "ibis": ("crnn", "tail", "days", "plain")}


def pool_dir(sp: str) -> Path:
    return DATA / "pools" / sp


def clips_dir(sp: str, arm: str) -> Path:
    return DATA / "clips" / sp / arm


def labels(sp: str, arm: str) -> Path:
    return clips_dir(sp, arm) / f"labels{SPECIES[sp]['sfx']}.csv"


def model_dir(sp: str, arm: str, seed: int) -> Path:
    return DATA / "models" / f"{sp}_{arm}_seed{seed}"


_GENERIC = {"config", "train", "crnn", "model", "spec", "generate", "prepare", "build_synthetic", "run", "evaluate_dev"}


def load(path: Path, name: str):
    """Import `path` as module `name` with its folder first on sys.path. Every original folder has its own config.py
    (some a train.py / crnn.py); without swapping these out of sys.modules the second folder would silently get the
    first folder's config. `name` stays registered, so ProcessPoolExecutor workers can unpickle its functions."""
    if name in sys.modules:
        return sys.modules[name]
    clash = _GENERIC | {p.stem for p in path.parent.glob("*.py")}
    saved = {k: sys.modules.pop(k) for k in clash if k in sys.modules}
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
        return m
    except BaseException:
        sys.modules.pop(name, None)
        raise
    finally:
        sys.path.remove(str(path.parent))
        for k in clash:
            sys.modules.pop(k, None)
        sys.modules.update(saved)


def ablation():
    """ablation's run module; its stages and config hang off it as R.C, R.s1_clips, ..."""
    return load(ABLATION / "run.py", "synthaug_ablation_run")
