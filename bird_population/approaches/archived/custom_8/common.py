"""Shared inputs for custom_8: ARIA detections, the name map and the two
inventory protocols of WP-C8-05.

    legal   the present set is one list per split: the union of the dev inventories
            for dev, eval_species_list.csv for eval (the only list public at eval time)
    oracle  the present set is the aviary's own inventory (eval: post-challenge truth)

Species are compared by ARIA label via approaches/archived/custom_3/aliases.csv, never by
raw common name (Grey/Gray, Rock dove/Pigeon, genus changes).
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / "approaches/baseline"
META = ROOT / "data/biodcase2026/metadata"
DATA = ROOT / "data/biodcase2026"
RES = HERE / "results"
DEV = [f"dev_aviary_{i}" for i in range(1, 7)]
EVAL = [f"eval_aviary_{i}" for i in (1, 2, 4, 6, 7, 8)]      # the ones with ARIA detections
TARGETS = {"Greater Flamingo", "Red-billed Quelea", "Hadada Ibis"}
CONF = 0.3


@lru_cache(None)
def aliases() -> pd.DataFrame:
    return pd.read_csv(ROOT / "approaches/archived/custom_3/aliases.csv", keep_default_na=False)


@lru_cache(None)
def inventory() -> pd.DataFrame:
    dev = pd.read_csv(META / "ground_truth.csv")
    ev = pd.read_csv(BASE / "repo/eval_ground_truth.csv")
    inv = pd.concat([dev, ev], ignore_index=True)
    return inv.merge(aliases()[["scientific_name", "aria_label"]], on="scientific_name", how="left")


def present(aviary: str, protocol: str) -> set[str]:
    """ARIA labels of the species that may call in this aviary under the protocol."""
    inv = inventory()
    if protocol == "oracle":
        labels = inv[inv.aviary_id == aviary].aria_label
    elif aviary.startswith("dev"):
        labels = inv[inv.aviary_id.str.startswith("dev")].aria_label
    else:
        lst = set(pd.read_csv(META / "eval_species_list.csv").scientific_name)
        labels = aliases()[aliases().scientific_name.isin(lst)].aria_label
    return {x for x in labels if x}


def naive_present(aviary: str) -> set[str]:
    """Inventory common names normalised like feature_builder (lowercase, '-' -> ' ')."""
    inv = inventory()
    return {c.lower().replace("-", " ") for c in inv[inv.aviary_id == aviary].common_name}


@lru_cache(None)
def detections(aviary: str) -> pd.DataFrame:
    return pd.read_csv(BASE / "detections" / f"{aviary}_detections.csv")
