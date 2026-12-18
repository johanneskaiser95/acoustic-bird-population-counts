"""Clip sets: A rebuilt through the swapped-pool path is the original set, B and C differ from A only in the calls -
same number of clips, same call-count distribution, same interferers and backgrounds per clip (WP-G-10 test 2)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, pytest, soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arms as AR, build as B  # noqa: E402

BUILT = [(sp, arm) for sp in AR.SPECIES for arm in AR.ARMS if AR.labels(sp, arm).exists()]
pytestmark = pytest.mark.skipif(not BUILT, reason="build.py not run yet")


@pytest.mark.parametrize("sp,arm", BUILT)
def test_check(sp, arm):
    r = B.check(sp, arm)
    assert r["clips"] == len(pd.read_csv(AR.SPECIES[sp]["orig"] / f"labels{AR.SPECIES[sp]['sfx']}.csv"))


@pytest.mark.parametrize("sp", sorted({sp for sp, _ in BUILT}))
def test_count_distribution_equal_across_arms(sp):
    s = AR.SPECIES[sp]
    ref = pd.read_csv(s["orig"] / f"labels{s['sfx']}.csv").groupby("split")["count"].value_counts().sort_index()
    for arm in AR.ARMS:
        if AR.labels(sp, arm).exists():
            lab = pd.read_csv(AR.labels(sp, arm))
            assert lab.groupby("split")["count"].value_counts().sort_index().equals(ref), arm


@pytest.mark.parametrize("sp", sorted({sp for sp, arm in BUILT if arm == "A"}))
def test_A_is_original_audio(sp):
    s = AR.SPECIES[sp]
    lab = pd.read_csv(AR.labels(sp, "A"))
    for p in lab.path.iloc[[0, 1234, len(lab) // 2, -1]]:
        assert (AR.clips_dir(sp, "A") / p).read_bytes() == (s["orig"] / p).read_bytes(), p


@pytest.mark.parametrize("sp,arm", [(sp, arm) for sp, arm in BUILT if arm != "A"])
def test_val_identical_train_differs(sp, arm):
    lab = pd.read_csv(AR.labels(sp, arm))
    rd = lambda a, p: sf.read(AR.clips_dir(sp, a) / p)[0]
    val = lab[lab.split == "val"].path.iloc[-1]
    assert (rd(arm, val) == rd("A", val)).all()
    # B swaps a seeded half of the calls, so a single 5-call clip stays all-real with p = 1/32: judge 40 busy clips
    busy = lab[(lab.split == "train") & (lab["count"] >= 5)].path.iloc[:40]
    differ = sum(not np.array_equal(rd(arm, p), rd("A", p)) for p in busy)
    assert differ >= (len(busy) if arm == "C" else 0.8 * len(busy)), differ
