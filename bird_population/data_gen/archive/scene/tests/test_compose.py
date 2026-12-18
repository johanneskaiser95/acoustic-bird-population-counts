"""Stage-2 guarantees on a one-hour scene: same config -> same scene; another synchrony -> same call bank, other scene;
labels consistent with the calls. GPU needed for the call bank."""
import hashlib, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest, torch, yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compose as CP  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA_VISIBLE_DEVICES=0")
BASE = dict(seed=3, generator="cfm_g2", schedule=dict(aviary="dev_aviary_5", species="flamingo", days=["d1"], hours=[7, 8]),
            species=dict(flamingo=dict(n=8, lam_per_h=3.0, bout_scale=2.0, calls_per_individual=10,
                                       synchrony=dict(chorus_per_h=10, fraction=0.5, jitter_s=1.0))))


def run(tmp_path, name, **change):
    cfg = yaml.safe_load(yaml.safe_dump(BASE)); cfg["name"] = name
    for k, v in change.items():
        cfg["species"]["flamingo"][k] = v
    p = tmp_path / f"{name}.yaml"; p.write_text(yaml.safe_dump(cfg))
    shutil.rmtree(CP.C.WORK / "scenes" / name, ignore_errors=True)
    return CP.compose(p)


def digest(root):
    files = sorted((root / "aviaries").rglob("*.wav"))[::50]
    return [hashlib.sha256(f.read_bytes()).hexdigest() for f in files]


@pytest.fixture(scope="module")
def scenes(tmp_path_factory):
    t = tmp_path_factory.mktemp("cfg")
    out = {"a": run(t, "_t_sa"), "b": run(t, "_t_sb"),
           "c": run(t, "_t_sc", synchrony=dict(chorus_per_h=40, fraction=0.9, jitter_s=0.2))}
    yield out
    for n in ("_t_sa", "_t_sb", "_t_sc"):
        shutil.rmtree(CP.C.WORK / "scenes" / n, ignore_errors=True)


def test_same_config_same_scene(scenes):
    pd.testing.assert_frame_equal(pd.read_parquet(scenes["a"] / "calls.parquet"), pd.read_parquet(scenes["b"] / "calls.parquet"))
    assert digest(scenes["a"]) == digest(scenes["b"])


def test_synchrony_changes_scene_not_bank(scenes):
    ba, bc = (pd.read_parquet(scenes[k] / "callbank/callbank.parquet") for k in ("a", "c"))
    pd.testing.assert_frame_equal(ba, bc)
    assert len(pd.read_parquet(scenes["c"] / "calls.parquet")) > len(pd.read_parquet(scenes["a"] / "calls.parquet"))


def test_labels_consistent(scenes):
    c, k = pd.read_parquet(scenes["a"] / "calls.parquet"), pd.read_parquet(scenes["a"] / "clips.parquet")
    assert np.allclose(k.calls, k.filter(like="calls_").sum(1))
    assert (k.individuals <= BASE["species"]["flamingo"]["n"]).all() and (k.calls >= 0).all()
    assert len(list((scenes["a"] / "aviaries").rglob("*.wav"))) == len(k)
    # every call onset inside a clip is counted by that clip
    assert k.onsets.sum() <= len(c)
