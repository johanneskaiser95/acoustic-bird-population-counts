#!/usr/bin/env python3
"""Per-species settings for the rank-1 pipeline applied to quelea and ibis.

The flamingo run lives in ../../r1_yang_crnn/ and stays there; this folder carries
the two species Yang et al. left on the baseline recipes. One network per
species -- their call densities differ by two orders of magnitude, so a shared
label range would waste most of its resolution on one of them.
"""
from __future__ import annotations
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = HERE.parents[1] / "baseline"
R1 = HERE.parents[1] / "r1_yang_crnn"
VENV = Path("/home/johannes/projects/birds_counting/.venv")
CORPUS = ROOT / "data/biodcase2026"
SR = 32_000

SPECIES = {
    "quelea": {
        "common": "Red-billed quelea",
        "aria": "red-billed quelea",          # as written in the detection CSVs
        "gen": "Quelea", "sp": "quelea",
        "aviaries": {"dev_aviary_1": 153, "dev_aviary_3": 61},
        "eval_aviaries": {"eval_aviary_1": 153, "eval_aviary_2": 61},
        # 153 birds in a dense colonial chatter -- the same range Yang used for
        # 161 flamingos.
        "n_max": 50,
        "per_n": {"train": 150, "val": 10},
        "data": ROOT / "data/synthetic_quelea",
        "conf_min": 0.9,
        # Quelea chatter is continuous, so the strict flamingo settings starve:
        # measured on the real windows, floor+12/peak-12 with 150 ms isolation
        # yields 201 snippets, the settings below 1 786 from the same 47
        # recordings. The confidence threshold costs nothing here (1 147 windows
        # at 0.9 against 1 236 at 0.1), so it stays at Yang's value.
        "floor_db": 6.0, "peak_db": 20.0, "isolation_s": 0.05,
    },
    "ibis": {
        "common": "Hadada ibis",
        "aria": "hadada ibis",
        "gen": "Bostrychia", "sp": "hagedash",
        "aviaries": {"dev_aviary_2": 6, "dev_aviary_4": 4},
        "eval_aviaries": {"eval_aviary_6": 4, "eval_aviary_7": 4},
        # 4 and 6 birds, 1 % of clips carry a detection: a 0..50 range would put
        # the whole training set in a region the corpus never reaches.
        "n_max": 10,
        "per_n": {"train": 700, "val": 50},
        "data": ROOT / "data/synthetic_ibis",
        "conf_min": 0.9,
        # Hadada calls are loud and well separated; the strict settings hold.
        "floor_db": 12.0, "peak_db": 12.0, "isolation_s": 0.15,
    },
}

ALL_DEV = [f"dev_aviary_{i}" for i in range(1, 7)]
N_BACKGROUND = 4000
SNIP_MIN, SNIP_MAX = 0.12, 1.50
# Defaults; each species overrides them above (Yang leaves these unspecified).
FLOOR_DB, PEAK_DB, ISOLATION_S = 12.0, 12.0, 0.15
SEED = 0


def env_key(name: str) -> str:
    for line in (ROOT / "configs/.env").read_text().splitlines():
        if line.startswith(name + "="):
            return line.split("=", 1)[1].strip().strip('"\'')
    raise SystemExit(f"{name} missing from configs/.env")
