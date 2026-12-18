"""Species settings for counting by voice identity (custom_1).

Pseudo-individual = one Xeno-Canto source recording. That is a label proxy, not
ground truth: flock recordings hold several birds, and one bird can appear in
several recordings. See README, "Risiken".
"""
from __future__ import annotations
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "data"
CORPUS = DATA / "biodcase2026"
RESULTS = HERE / "results"
VENV = Path("/home/johannes/projects/birds_counting/.venv")
SR = 32_000

# bands: first = core call band (measured in new_approach/bands.json), further bands
# carry harmonics / broadband structure where individual signatures may sit.
# n_range: population range the synthetic sets cover; deliberately wider than dev
# so the counter never has to extrapolate (eval_aviary_4 = 11 flamingos).
SPECIES = {
    # aria_like: labels ARIA gives the same birds; no other flamingo lives in any dev aviary (WP-104)
    "flamingo": dict(common="Greater flamingo", aria="Greater Flamingo", aria_like=("American Flamingo", "Chilean Flamingo"),
                     bands=[(400, 1500), (300, 4000)], win_s=1.5, n_range=(1, 250),
                     pool="synthetic_dev/snippets/flamingo", val_pool="synthetic_eval/snippets/flamingo",
                     dev={"dev_aviary_2": 107, "dev_aviary_4": 161, "dev_aviary_5": 52, "dev_aviary_6": 52}),
    "hadada": dict(common="Hadada ibis", aria="Hadada Ibis",
                   bands=[(4000, 10000), (500, 4000)], win_s=1.5, n_range=(1, 20),
                   pool="synthetic_dev/snippets/hadada", val_pool="synthetic_eval/snippets/hadada",
                   dev={"dev_aviary_2": 6, "dev_aviary_4": 4}),
    # 50 XC recordings (all there are) -> 39 with >= 3 calls; no second portal for a cross-portal test.
    # n_range capped at the pool (33 train pseudo-individuals, WP-101); quelea is not counted (README)
    "quelea": dict(common="Red-billed quelea", aria="Red-billed Quelea",
                   bands=[(2500, 8000), (1000, 12000)], win_s=1.0, n_range=(1, 30),
                   pool="synthetic_dev/snippets/quelea", val_pool=None,
                   dev={"dev_aviary_1": 153, "dev_aviary_3": 61}),
}

N_MELS = 64
N_FFT, HOP = 1024, 160           # 10 ms hop: call contours need finer time than the 3 s counter
EMB_DIM = 192
# WP-101 (results/pool_stats.csv): 3 is the smallest value at which a K = 4 draw still holds
# 3 distinct calls, i.e. positives are other calls and not only re-channelled copies of one;
# 5 would cost hadada a third of its pseudo-individuals (148 -> 100) and val its margin to 20.
MIN_CALLS_PER_IND = 3
# WP-103: split pseudo-individuals by recordist. By recording, 38/47 flamingo and 20/28 hadada
# val recordings had their recordist in train, 16 resp. 7 the same session (day + place).
SPLIT_BY = "recordist"
# WP-104: "checked" = no target detection, no core-band event, aviary without the target
BACKGROUNDS = "checked"
