"""Arm A's evaluation path, fed the original checkpoints, is the reference: the 3-seed system and every single seed
equal what approaches/ablation computes itself (WP-G-10 test 1)."""
import sys
from pathlib import Path
import pandas as pd, pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arms as AR, evaluate as EV  # noqa: E402

REF = {"flamingo": (18.25, 18.0), "ibis": (0.0, 0.5), "quelea": (93.0, 39.0)}   # quelea: CRNN tail; its reference is CWR


def mae(p, split):
    return p[p.split == split].abs_err.mean()


@pytest.mark.parametrize("sp", list(REF))
def test_system_is_reference(sp, tmp_path):
    name = EV.C.name(AR.CONFIG[sp])
    p = EV.score(sp, EV.view("ref"), EV.SYSTEM, tmp_path)[name]
    assert (mae(p, "dev"), mae(p, "eval")) == pytest.approx(REF[sp])
    a = pd.read_csv(AR.ABLATION / "runs" / name / "predictions.csv").query("species == @sp")
    assert p.set_index("aviary").predicted_count.sort_index().equals(a.set_index("aviary").predicted_count.sort_index())


@pytest.mark.parametrize("seed", [3, 7])
def test_single_seed_is_ablation_seed(seed, tmp_path):
    f = pd.read_csv(AR.ABLATION / "results/flamingo_flock_seeds.csv").query("run == 'crnn+tail+plain' and seed == @seed")
    p = EV.score("flamingo", EV.view("ref"), (seed,), tmp_path)["crnn+tail+plain"]
    m = p.merge(f, on="aviary")
    assert len(m) == 6 and (m.predicted_count_x == m.predicted_count_y).all()


def test_ablation_config_restored(tmp_path):
    before = (EV.C.MODELS, EV.C.SEEDS, dict(EV.C.SPECIES), EV.C.RUNS, EV.C.SHARED)
    EV.score("ibis", EV.view("ref"), (0,), tmp_path)
    assert (EV.C.MODELS, EV.C.SEEDS, dict(EV.C.SPECIES), EV.C.RUNS, EV.C.SHARED) == before
