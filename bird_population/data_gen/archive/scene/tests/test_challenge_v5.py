"""WP-A-02: old tags keep their configs; the v5 rule makes texture presence rise with N, activity crossed with N. CPU only."""
import importlib, json, os, sys
from pathlib import Path
import numpy as np, yaml

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent)]


def load(tag):
    os.environ["CHALLENGE_TAG"] = tag
    sys.modules.pop("challenge", None)
    return importlib.import_module("challenge")


def test_v4_config_unchanged():
    Ch = load("v4")
    S = Ch.v3_sources()
    a = yaml.safe_load((HERE / "configs/challenge_v4/dev_flamingo_N011.yaml").read_text())["species"]["flamingo"]
    src = __import__("pandas").read_csv(Ch.SET / "aviaries.csv").set_index("aviary").source["dev_flamingo_N011"]
    b, _ = Ch.v3_flamingo(11, src, S)
    assert b == {k: a[k] for k in b}


def test_rule_rises_with_n_and_scales_with_activity():
    Ch = load("v5")
    S, rule = Ch.v3_sources(), json.loads((HERE / "configs/occupancy_rule.json").read_text())
    presence = [Ch.texture_presence(n, rule) for n in (5, 11, 52, 161)]
    assert presence == sorted(presence) and presence[0] < 0.5 < presence[-1]
    src = next(iter(S["sources"]))
    mean = lambda p: float(np.mean(1 - np.exp(-p["texture"]["kappa"] * p["n"] * np.array(p["texture"]["profile"]))))
    full = {**Ch.v5_flamingo(52, 1.0, src, S, rule), "n": 52}
    quarter = {**Ch.v5_flamingo(52, 0.25, src, S, rule), "n": 52}
    assert abs(mean(full) - Ch.texture_presence(52, rule)) < 1e-3
    assert mean(quarter) < mean(full)
    assert np.isclose(full["lam_per_h"] / quarter["lam_per_h"], 4, atol=1e-2)


def test_grid_is_the_preregistered_one():
    Ch = load("v5")
    g = json.loads(Ch.PREREG.read_text())["scene_set"]["grid"]
    for sp, (pops, reps) in Ch.V5_GRID["v5"].items():
        assert g[sp]["n"] == pops and g[sp]["repetitions"] == len(reps) and tuple(g[sp]["activity"]) == Ch.ACTIVITY
