#!/usr/bin/env python3
"""Source-disjoint synthetic sets: dev from Xeno-Canto, eval from iNaturalist,
test from Observation.org, so calibration and test never share a recording.

Species = the ARIA detector's label list ∩ species with ≥100 recordings on two
portals and ≥50 on the third (measured 2026-09-16, see the memory note
sound-source-portals). Crane, bee-eater and oriole had the recordings but are
not in the detector's 87 labels, so the baseline could never count them.
Flamingo and hadada stay for the link to the challenge (two sources only).
"""
from __future__ import annotations
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
APPR = ROOT / "approaches"
BASE = APPR / "baseline"
CORPUS = ROOT / "data/biodcase2026"
VENV = Path("/home/johannes/projects/birds_counting/.venv")
SR = 32_000
SEED = 0

SPLITS = {"dev": "xc", "eval": "inat", "test": "obs"}          # split -> source portal
DATA = {s: ROOT / f"data/synthetic_{s}" for s in SPLITS}
BACKGROUND_AVIARIES = {"dev": [f"dev_aviary_{i}" for i in range(1, 7)],
                       "eval": [f"eval_aviary_{i}" for i in range(1, 6)],
                       "test": [f"eval_aviary_{i}" for i in range(6, 11)]}
MAX_RECORDINGS = int(__import__("os").environ.get("SYN_MAX", 400))
# SYN_VARIANT=v2 keeps raw/wav32/snippets/background shared but writes clips, aviaries,
# baseline and crnn outputs to <kind>_v2; SYN_CRNN_TAG marks alternative counters
# (e.g. _ft for portal-adapted checkpoints) in the per-clip output folders.
VARIANT = __import__("os").environ.get("SYN_VARIANT", "")
SFX = f"_{VARIANT}" if VARIANT else ""
TAG = __import__("os").environ.get("SYN_CRNN_TAG", "")


def sub(split: str, kind: str) -> Path:
    return DATA[split] / f"{kind}{SFX}"   # per species and portal; the flamingo v2 set needed 303

# key: gen, sp, common (as in the ARIA label list), aria (lower-case match key used
# in the detection CSVs), regime, n_max for the clip-level dev set, populations of
# the virtual aviaries per split (chosen so calibration and test share few values;
# small integers repeat unavoidably for the sparse species).
SPECIES = {
    "house_sparrow":  dict(gen="Passer", sp="domesticus", common="House Sparrow", regime="chorus", n_max=50,
                           populations=dict(dev=[5, 10, 20, 40, 80, 120, 160], eval=[7, 15, 30, 60, 100, 140], test=[8, 25, 50, 70, 110, 180])),
    "oystercatcher":  dict(gen="Haematopus", sp="ostralegus", common="Eurasian Oystercatcher", regime="flock", n_max=50,
                           populations=dict(dev=[2, 5, 10, 20, 40, 80], eval=[3, 7, 15, 30, 60], test=[4, 8, 12, 25, 50])),
    "wigeon":         dict(gen="Mareca", sp="penelope", common="Eurasian Wigeon", regime="flock", n_max=50,
                           populations=dict(dev=[2, 5, 10, 20, 40, 80], eval=[3, 7, 15, 30, 60], test=[4, 8, 12, 25, 50])),
    "hoopoe":         dict(gen="Upupa", sp="epops", common="Eurasian Hoopoe", regime="sparse", n_max=10,
                           populations=dict(dev=[1, 2, 3, 4, 6, 8], eval=[1, 2, 3, 5, 7, 10], test=[1, 2, 4, 5, 7, 9])),
    "turtle_dove":    dict(gen="Streptopelia", sp="turtur", common="European Turtle-Dove", regime="sparse", n_max=10,
                           populations=dict(dev=[1, 2, 3, 4, 6, 8], eval=[1, 2, 3, 5, 7, 10], test=[1, 2, 4, 5, 7, 9])),
    "flamingo":       dict(gen="Phoenicopterus", sp="roseus", common="Greater Flamingo", regime="chorus", n_max=50,
                           populations=dict(dev=[5, 11, 25, 52, 107, 161, 195], eval=[8, 15, 35, 70, 130, 180], test=[6, 20, 45, 90, 150, 210])),
    "hadada":         dict(gen="Bostrychia", sp="hagedash", common="Hadada Ibis", regime="sparse", n_max=10,
                           populations=dict(dev=[1, 2, 4, 6, 8, 10], eval=[1, 2, 3, 5, 7, 9], test=[1, 3, 4, 5, 6, 8])),
}
for k, v in SPECIES.items():
    v["sci"] = f"{v['gen']} {v['sp']}"
    v["aria"] = v["common"].lower()


def env_key(name: str) -> str:
    for line in (ROOT / "configs/.env").read_text().splitlines():
        if line.startswith(name + "="):
            return line.split("=", 1)[1].strip().strip('"\'')
    raise SystemExit(f"{name} missing from configs/.env")
