"""Shared settings of the ablation: the four switches that turn the baseline into new_approach, paths, aviaries.

Both systems share the estimator (one rate per individual, mean over the dev aviaries, prediction = feature / rate),
so the switches only touch what feeds it:

    crnn   clip signal   ARIA confidence sum per segment (baseline)  ->  CRNN call count per clip, median over 3 seeds
    tail   clip stat.    time-weighted mean = CWR                    ->  upper tail (TAIL[species])
    days   aggregation   whole aviary                                ->  per day, then the mean over days
    plain  extras        flamingo: x (1 + flock_index * occupancy^2), ibis: bouts (runs <= 6 s apart) instead of
                         the signal itself; quelea has none          ->  the bare signal

new_approach = flamingo {crnn, tail, plain} · ibis {crnn, tail, days, plain} · quelea {} (= baseline CWR).
"""
from __future__ import annotations
import itertools, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
APPR = HERE.parent
ROOT = APPR.parent
BASE = APPR / "baseline"
MODELS = APPR / "new_approach/models"                     # CRNN checkpoints + per-clip counts (reused, not retrained)
RUNS = HERE / "runs"                                       # one folder per configuration, stage outputs inside
SHARED = RUNS / "_shared"                                  # stage-1 tables, linked into every run that uses them
RESULTS = HERE / "results"

SWITCHES = ("crnn", "tail", "days", "plain")
SPECIES = {"flamingo": "Greater flamingo", "quelea": "Red-billed quelea", "ibis": "Hadada ibis"}
DEV = {"flamingo": {"dev_aviary_2": 107, "dev_aviary_4": 161, "dev_aviary_5": 52, "dev_aviary_6": 52},
       "quelea": {"dev_aviary_1": 153, "dev_aviary_3": 61},
       "ibis": {"dev_aviary_2": 6, "dev_aviary_4": 4}}
EVAL = {"flamingo": {"eval_aviary_4": 11, "eval_aviary_8": 195},
        "quelea": {"eval_aviary_1": 153, "eval_aviary_2": 61},
        "ibis": {"eval_aviary_6": 4, "eval_aviary_7": 4}}
TAIL = {"flamingo": "p99", "quelea": "p99", "ibis": "top1pct"}   # new_approach's dev picks; quelea: the chorus choice
SEEDS = (0, 1, 2)
BOUT_GAP_S = 6.0                                           # feature_builder DEFAULT_BOUT_GAP_SECONDS
CRNN_POSITIVE = 0.5                                        # a CRNN clip is "calling" from half a call on (bouts only)
REFERENCE = {"flamingo": ("crnn", "tail", "plain"), "quelea": (), "ibis": ("crnn", "tail", "days", "plain")}


def aviaries(sp: str) -> list[str]:
    return list(DEV[sp]) + list(EVAL[sp])


def day_mapping(aviary: str) -> dict:
    f = BASE / "repo" / ("eval_aviary_config.json" if aviary.startswith("eval") else "aviary_config.json")
    return json.loads(f.read_text())[aviary]["day_mapping"]


def name(on) -> str:
    """switch set -> run folder name, e.g. ('tail', 'crnn') -> 'crnn+tail'; none -> 'baseline'"""
    on = [s for s in SWITCHES if s in set(on)]
    return "+".join(on) if on else "baseline"


def parse(n: str) -> tuple[str, ...]:
    on = () if n == "baseline" else tuple(n.split("+"))
    bad = set(on) - set(SWITCHES)
    if bad:
        raise SystemExit(f"unknown switch {sorted(bad)}; known: {', '.join(SWITCHES)}")
    return tuple(s for s in SWITCHES if s in on)


def factorial() -> list[tuple[str, ...]]:
    return [tuple(s for s, b in zip(SWITCHES, bits) if b) for bits in itertools.product((0, 1), repeat=len(SWITCHES))]
