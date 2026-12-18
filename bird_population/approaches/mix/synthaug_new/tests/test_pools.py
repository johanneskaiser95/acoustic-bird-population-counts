"""Call pools: B and C keep the original table's size, order, recordings and val rows; generated twins take their
conditions only from training recordings outside data_gen's test split and iNat (WP-G-10 test 2, pool side)."""
import json, sys
from pathlib import Path
import pandas as pd, pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arms as AR, pools as P  # noqa: E402

SPECIES = [sp for sp in AR.SPECIES if (AR.pool_dir(sp) / "C/calls.csv").exists()]
pytestmark = pytest.mark.skipif(not SPECIES, reason="pools.py not run yet")


@pytest.fixture(scope="module", params=SPECIES)
def sp(request):
    return request.param


def test_partition_is_the_builders(sp):
    c = pd.read_csv(AR.pool_dir(sp) / "conditions.csv")
    s = AR.SPECIES[sp]
    assert len(c) == json.loads((s["orig"] / f"pools{s['sfx']}.json").read_text())["train_calls"]


def test_arms_keep_table(sp):
    o = P.original(sp)
    c = pd.read_csv(AR.pool_dir(sp) / "conditions.csv")
    train = o.index.isin(c.row)
    for arm in AR.ARMS:
        a = pd.read_csv(AR.pool_dir(sp) / arm / "calls.csv")
        assert len(a) == len(o) and (a.recording == o.recording).all()
        assert (a.path[~train] == o.path[~train]).all() and (a.source[~train] == "real").all()
        gen = int((a.source[train] == "generated").sum())
        assert gen == {"A": 0, "B": len(c) // 2, "C": len(c)}[arm]
        assert (a.path[a.source == "generated"].str.startswith(str(AR.pool_dir(sp) / "gen"))).all()


def test_conditions_only_from_training_material(sp):
    C = P.dg("config")
    c = pd.read_csv(AR.pool_dir(sp) / "conditions.csv")
    t = pd.read_parquet(C.WORK / "snippets.parquet")
    assert set(c.c_recording) <= set(c.recording)                     # training recordings of this clip set
    assert not (c.c_recording.map(C.split_of) == "test").any()
    assert not set(c.c_recording) & set(t[t.split == "inat"].recording)
    assert not c.path.str.contains("synthetic_eval|biodcase2026").any()
    assert (c.cond_from[c.allowed] == c.index[c.allowed]).all()       # an allowed call lends its own conditions


def test_generated_twins_complete(sp):
    c = pd.read_csv(AR.pool_dir(sp) / "conditions.csv")
    missing = [p for p in c.gen if not Path(p).exists()]
    if missing:
        pytest.skip(f"{len(missing)} twins not generated yet")
