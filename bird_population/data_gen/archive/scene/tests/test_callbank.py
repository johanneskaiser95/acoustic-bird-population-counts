"""Stage-1 guarantees: same key -> same call; more individuals leave the existing calls alone. GPU required."""
import shutil, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest, soundfile as sf, torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import callbank as CB  # noqa: E402
from individuals import sample_individuals  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA_VISIBLE_DEVICES=0")


def bank(name, n, calls=6):
    shutil.rmtree(CB.C.WORK / "scenes" / name, ignore_errors=True)
    return CB.build(name, sample_individuals("flamingo", n, seed=11), calls, "cfm_g2", 11)


def wav(name, path):
    return sf.read(CB.C.WORK / "scenes" / name / "callbank" / path, dtype="float32")[0]


def test_same_key_same_call():
    a, b = bank("_t_a", 3), bank("_t_b", 3)
    for p in a.path:
        x, y = wav("_t_a", p), wav("_t_b", p)
        assert len(x) == len(y) and np.abs(x - y).max() < 1e-4, p


def test_more_individuals_keep_existing_calls():
    a, b = bank("_t_a", 3), bank("_t_c", 4)
    assert set(a.path) < set(b.path)
    pd.testing.assert_frame_equal(a.drop(columns="path").reset_index(drop=True),
                                  b[b.individual.isin(a.individual)].drop(columns="path").reset_index(drop=True))
    for p in a.path:
        x, y = wav("_t_a", p), wav("_t_c", p)
        # batch composition changes the GPU numerics a little (as for the CRNN in approaches/mix): bound the change
        assert len(x) == len(y) and np.sqrt(np.mean((x - y) ** 2)) < 0.05 * np.sqrt(np.mean(x ** 2)), p


def teardown_module():
    for n in ("_t_a", "_t_b", "_t_c"):
        shutil.rmtree(CB.C.WORK / "scenes" / n, ignore_errors=True)
