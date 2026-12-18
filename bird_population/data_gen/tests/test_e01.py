"""WP-E-01: the new code reproduces the archived generator and splits the data as intended.

    $PY -m pytest data_gen/tests -q      (CPU; reads data/data_gen/snippets.parquet and the archived cfm checkpoint)
"""
from __future__ import annotations
import importlib.util, sys
from pathlib import Path
import numpy as np, pytest, torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import config as C, model as M, train as T   # noqa: E402

CKPT = C.INPUT / "models/cfm/ema.pt"


def archived_model():
    """archive/model.py with archive/config.py, loaded under private names so they don't replace ours"""
    mine = sys.modules["config"]
    spec = importlib.util.spec_from_file_location("config", HERE / "archive/config.py")
    ac = importlib.util.module_from_spec(spec); spec.loader.exec_module(ac)
    sys.modules["config"] = ac
    try:
        spec = importlib.util.spec_from_file_location("archive_model", HERE / "archive/model.py")
        am = importlib.util.module_from_spec(spec); spec.loader.exec_module(am)
    finally:
        sys.modules["config"] = mine
    return am


@pytest.fixture(scope="module")
def nets():
    am = archived_model()
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)["ema"]
    old, new = am.UNet().eval(), M.UNet(8).eval()
    old.load_state_dict(sd); new.load_state_dict(sd)
    return am, old, new


def cond(net, B=2):
    sp = torch.tensor([0, 2]); ct = sp * C.N_TYPES + torch.tensor([1, 3])
    dur, v = torch.tensor([120., 60.]), torch.tensor([[0.3, -0.2], [-1.0, 0.5]])
    return net.cond(sp, ct, dur, v, torch.tensor([False, False])), net.cond(sp, ct, dur, v, torch.tensor([True, True]))


def test_archived_checkpoint_same_output(nets):
    am, old, new = nets
    x = torch.randn(2, 1, C.F_BINS, C.T_FRAMES, generator=torch.Generator().manual_seed(0))
    t = torch.tensor([0.2, 0.7])
    with torch.no_grad():
        assert torch.equal(old(x, t, cond(old)[0]), new(x, t, cond(new)[0]))


def test_same_objective_and_sampler(nets):
    am, old, new = nets
    x1 = torch.rand(2, 1, C.F_BINS, C.T_FRAMES) * 2 - 1
    with torch.no_grad():
        torch.manual_seed(5); a = am.loss(old, "cfm", x1, cond(old)[0])
        torch.manual_seed(5); b = M.loss(new, x1, cond(new)[0])
        assert abs(a.item() - b.item()) < 1e-6
        a = am.sample(old, "cfm", *cond(old), steps=3, guidance=2.0, seed=1)
        b = M.sample(new, *cond(new), steps=3, guidance=2.0, seed=1)
        assert torch.allclose(a, b, atol=1e-5)


def test_single_species_data_and_sampling():
    d = T.table()
    one = T.Data(["hadada"], "train", d=d)
    assert set(one.d.species) == {"hadada"} and np.allclose(one.p, 1 / len(one.d))
    allsp = T.Data(list(C.SPECIES), "train", d=d)
    share = (allsp.d.assign(p=allsp.p).groupby("species").p.sum())
    r = np.sqrt(allsp.d.species.value_counts()); r = r / r.sum()
    assert np.allclose(share.sort_index(), r.sort_index())
    assert one.stats["hadada"] == pytest.approx(allsp.stats["hadada"])


def test_matched_steps_sum_to_budget():
    d = T.table()
    m = {s: T.matched_steps(s, d) for s in C.SPECIES}
    assert abs(sum(m.values()) - C.BUDGET) <= len(m)
    assert m["flamingo"] == 4852 and m["hadada"] == 1511
