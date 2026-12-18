import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from individuals import sample_individuals  # noqa: E402


def test_same_seed_same_individuals():
    a, b = sample_individuals("flamingo", 20, seed=3), sample_individuals("flamingo", 20, seed=3)
    pd.testing.assert_frame_equal(a, b)


def test_other_seed_other_individuals():
    a, b = sample_individuals("flamingo", 20, seed=3), sample_individuals("flamingo", 20, seed=4)
    assert not np.allclose(a.voice_f, b.voice_f)


def test_more_individuals_keep_the_first():
    a, b = sample_individuals("hadada", 4, seed=1), sample_individuals("hadada", 6, seed=1)
    pd.testing.assert_frame_equal(a, b.iloc[:4])


def test_spread_scales_with_cfg():
    lo = sample_individuals("flamingo", 400, {"voice_between": 0.2}, seed=0)
    hi = sample_individuals("flamingo", 400, {"voice_between": 2.0}, seed=0)
    assert np.log(lo.voice_f).std() < np.log(hi.voice_f).std() / 5


def test_repertoire_is_a_distribution():
    p = sample_individuals("quelea", 50, seed=0).filter(like="p_type").to_numpy()
    assert np.allclose(p.sum(1), 1) and (p >= 0).all()
