"""WP-E-06: the comparison rule on synthetic per-call data with a known answer."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare as K   # noqa: E402


def calls(p_multi: float, p_single: float, n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = [dict(version=f"{arm}_s{s}_g2", name=f"c{i}", det=float(rng.random() < p), species="hadada")
            for arm, p in (("multi", p_multi), ("match", p_single), ("full", p_multi)) for s in (0, 1, 2) for i in range(n)]
    return pd.DataFrame(rows)


def test_better_worse_equal():
    r = K.deltas(calls(0.3, 0.6), ["species"], ["det"]).set_index("arm")
    assert r.loc["match", "verdict"] == "besser" and r.loc["full", "verdict"] == "gleich"
    assert abs(r.loc["match", "delta"] - 0.3) < 0.05
    r = K.deltas(calls(0.6, 0.3), ["species"], ["det"]).set_index("arm")
    assert r.loc["match", "verdict"] == "schlechter"


def test_direction_of_bad():
    assert K.verdict(0.01, 0.05, K.BAD["post_js"]) == "schlechter"      # higher divergence = worse
    assert K.verdict(0.01, 0.05, K.BAD["det"]) == "besser"


def test_incomplete_seeds_dropped():
    d = calls(0.3, 0.3, n=10)
    d = d[~((d.version == "match_s2_g2") & (d.name == "c0"))]
    assert K.seed_mean(d, "match", "det").index.size == 9
