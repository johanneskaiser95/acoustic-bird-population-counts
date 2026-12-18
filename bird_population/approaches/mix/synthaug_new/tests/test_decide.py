"""The frozen decision rule: lower mean dev AND strictly better on a majority of paired seeds; quelea also needs its
3-seed system below the CWR reference."""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate as EV  # noqa: E402

REC = {"decision": {"quelea_reference_dev": 0.50}}


def table(dev):
    """dev: {(species, arm): [per-seed MAE ...] + [system MAE]}"""
    return pd.DataFrame([dict(species=sp, arm=arm, seed=s if i < len(v) - 1 else "system", dev_mae=x)
                         for (sp, arm), v in dev.items() for i, (s, x) in enumerate(zip(list(range(len(v) - 1)) + [None], v))])


def base(**kw):
    d = {(sp, arm): [5.0, 5.0, 5.0, 5.0] for sp in ("flamingo", "quelea", "ibis") for arm in "ABC"}
    d.update(kw.get("set", {}))
    return table(d)


def test_ties_keep_A():
    assert all(v["chosen"] == "A" for v in EV.decide(base(), REC).values())


def test_mean_better_but_minority_of_seeds_fails():
    d = EV.decide(base(set={("flamingo", "B"): [0.0, 6.0, 6.0, 1.0]}), REC)["flamingo"]
    assert d["arms"]["B"]["passes"] is False and d["chosen"] == "A"


def test_majority_and_mean_pass_and_best_mean_wins():
    d = EV.decide(base(set={("flamingo", "B"): [4.0, 4.0, 6.0, 4.0], ("flamingo", "C"): [3.5, 3.5, 7.5, 3.0]}), REC)["flamingo"]
    assert d["arms"]["B"]["passes"] and d["arms"]["C"]["passes"] and d["chosen"] == "B" and d["replaces_reference"]


def test_quelea_needs_system_below_cwr():
    d = EV.decide(base(set={("quelea", "C"): [1.0, 1.0, 1.0, 0.75]}), REC)["quelea"]
    assert d["chosen"] == "C" and not d["replaces_reference"]
    d = EV.decide(base(set={("quelea", "C"): [1.0, 1.0, 1.0, 0.0]}), REC)["quelea"]
    assert d["replaces_reference"]
