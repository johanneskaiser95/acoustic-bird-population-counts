"""WP-S-09 reference encoder: references never contain the call itself, old models still load, '_ref' individuals are
fixed by their own key. The model tests need CUDA_VISIBLE_DEVICES=0 and the trained models."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, pytest, torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "scene")]
import config as C, reference as R  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA_VISIBLE_DEVICES=0")


def table():
    rec = ["a"] * 9 + ["b"] * 3 + ["c"]
    return pd.DataFrame({"recording": rec}, index=np.arange(100, 100 + len(rec)))


def test_reference_sets_other_calls_of_the_same_recording():
    d = table()
    idx, mask, on = R.Refs(d).draw(d, np.random.default_rng(0))
    assert on.tolist() == [True] * 12 + [False]
    for b, (i, rec) in enumerate(zip(d.index, d.recording)):
        for s in range(2):
            pick = idx[s, b][mask[s, b]]
            assert i not in pick and set(d.recording[pick]) <= {rec}
            assert 1 <= len(pick) <= R.MAX_REF or not on[b]
        if rec == "a":   # 8 others: both sets fit disjointly
            assert not set(idx[0, b][mask[0, b]]) & set(idx[1, b][mask[1, b]])


def test_clone_sets_exclude_the_target():
    d = table()
    sets = R.clone_sets(d, d.index, np.random.default_rng(0))
    assert all(i not in s and len(s) == min(R.MAX_REF, (d.recording == r).sum() - 1) for i, r, s in zip(d.index, d.recording, sets))


@gpu
@pytest.mark.parametrize("kind", ["cfm", "cfm_ind", "cfm_ref"])
def test_models_load(kind):
    import generate as Gn
    if not (C.WORK / "models" / kind / "ema.pt").exists():
        pytest.skip(f"{kind} not trained")
    net, ck = Gn.load_net(kind)
    assert net.uses_ind == (kind != "cfm") and bool(net.ref_dim) == (kind == "cfm_ref")


@gpu
def test_ref_individuals_fixed_by_their_key():
    """the drawn and the cloned vector of an individual do not depend on the other individuals of the bank"""
    import callbank as CB
    from individuals import sample_individuals
    if not (C.WORK / "models/cfm_ref/ema.pt").exists():
        pytest.skip("cfm_ref not trained")
    vecs = {}
    orig = CB.M.sample
    try:   # capture the condition instead of sampling: the vector enters through net.cond
        for n in (2, 3):
            for clone in (False, True):
                ind = sample_individuals("hadada", n, seed=5)
                ind = CB.voice_clones(ind, 5) if clone else ind
                c = CB.plan(ind, 1, 5)
                if clone:
                    c = c.merge(ind[["individual", "reference"]], on="individual")
                got = []
                CB.M.sample = lambda net, kind, cc, cu, **kw: (got.append(cc.float().cpu()), torch.zeros(len(cc), *CB.SHAPE, device=cc.device))[1]
                CB.render_learned(c, "cfm_ref_g2", 5)
                vecs[n, clone] = torch.cat(got)
    finally:
        CB.M.sample = orig
    for clone in (False, True):
        assert torch.allclose(vecs[2, clone], vecs[3, clone][:2], atol=1e-3)
    assert not torch.allclose(vecs[2, False], vecs[2, True], atol=1e-3)
