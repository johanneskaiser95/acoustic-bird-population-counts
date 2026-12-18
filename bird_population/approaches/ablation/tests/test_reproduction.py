"""The two ends and the known middle of the factorial reproduce what the original code computes:
all switches off = baseline features and eval predictions, the reference runs = new_approach, and every CRNN run
with `plain` = the matching candidate of new_approach/select.py."""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import config as C, run as R, s1_clips as S1, s2_aviary as S2  # noqa: E402

FEAT = {"flamingo": "flock_corrected_cwr", "quelea": "confidence_weighted_rate", "ibis": "bout_rate_per_hour"}


@pytest.fixture(scope="module")
def runs():
    for on in C.factorial():
        R.run(on)
    return {C.name(on): pd.read_csv(C.RUNS / C.name(on) / "predictions.csv") for on in C.factorial()}


@pytest.fixture(scope="module")
def select():
    spec = importlib.util.spec_from_file_location("na_select", C.APPR / "new_approach/select.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_stage1_aria_is_feature_builder():
    f = S2.baseline_features()
    for sp, full in C.SPECIES.items():
        for av in C.aviaries(sp):
            d, b = S1.load("aria", sp, av), f.loc[(av, full)]
            h = d.dur_s.sum() / 3600
            assert d.value.sum() / h == pytest.approx(b.confidence_weighted_rate, rel=1e-12)
            assert d.bout_start.sum() == b.bout_count and d.positive.sum() > 0
            assert d.dur_s[d.positive].sum() / d.dur_s.sum() == pytest.approx(b.positive_audio_fraction, rel=1e-12)


def test_baseline_run_is_baseline(runs):
    f = S2.baseline_features()
    for sp, full in C.SPECIES.items():
        a = pd.read_csv(C.RUNS / "baseline/02_aviary" / f"{sp}.csv")
        for r in a.itertuples():
            assert r.feature == pytest.approx(f.loc[(r.aviary, full), FEAT[sp]], rel=1e-9), (sp, r.aviary)
    ev = pd.read_csv(C.BASE / "results/eval_predictions.csv")
    p = runs["baseline"].query("split == 'eval'").merge(ev, left_on="aviary", right_on="aviary_id")
    assert len(p) == 6 and (p.predicted_count_x == p.predicted_count_y).all()


def test_reference_runs_are_new_approach(runs):
    s = json.loads((C.APPR / "new_approach/summary.json").read_text())["chosen"]
    for sp, full in C.SPECIES.items():
        p = runs[C.name(C.REFERENCE[sp])].query("species == @sp")
        assert dict(zip(*p.query("split == 'eval'")[["aviary", "predicted_count"]].T.values)) == s[full]["pred"]
        assert p.query("split == 'dev'").abs_err.mean() == pytest.approx(s[full]["dev"])


def test_crnn_plain_runs_are_select_candidates(runs, select):
    names = {(False, False): "crnn mean + aviary", (False, True): "crnn mean + mean"}
    for sp, full in C.SPECIES.items():
        cand = {c["name"]: c for c in select.candidates(full)}
        for tail in (False, True):
            for days in (False, True):
                key = names.get((tail, days)) or f"crnn {C.TAIL[sp]} + {'mean' if days else 'aviary'}"
                on = ("crnn", "plain") + (("tail",) if tail else ()) + (("days",) if days else ())
                p = runs[C.name(on)].query("species == @sp")
                assert p.query("split == 'dev'").abs_err.mean() == pytest.approx(cand[key]["dev"]), (sp, key)
                assert dict(zip(*p.query("split == 'eval'")[["aviary", "predicted_count"]].T.values)) == cand[key]["pred"]
        assert cand[f"baseline ({FEAT[sp]})"]["eval"] == pytest.approx(runs["baseline"].query(
            "species == @sp and split == 'eval'").abs_err.mean())


def test_plain_is_noop_for_quelea(runs):
    for on in C.factorial():
        if "plain" in on:
            a = runs[C.name(on)].query("species == 'quelea'").predicted_count.values
            b = runs[C.name(tuple(s for s in on if s != "plain"))].query("species == 'quelea'").predicted_count.values
            assert np.array_equal(a, b)
