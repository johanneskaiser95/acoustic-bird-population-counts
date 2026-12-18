"""WP-S-10: the day profile thins bouts by clock hour, a shared bank's individuals match the scene's, the v3 profile
transfer keeps the source's shape."""
import sys
from pathlib import Path
import numpy as np, pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "scene")]
import sequence as Q  # noqa: E402
from individuals import sample_individuals  # noqa: E402

P = dict(bout_len_pmf=[1.0], interval_q=[0.5] * 101, transitions=[[1 / 6] * 6] * 6)


def test_profile_keeps_bouts_only_in_active_hours():
    prof = np.zeros(24); prof[3] = 1.0
    keep = lambda t: prof[(np.asarray(t) // 3600).astype(int) % 24]
    e = Q.events({}, 0, 24 * 3600, P, np.random.default_rng(0), lam_per_h=50, keep=keep)
    assert len(e) > 20 and set((e.onset_s // 3600).astype(int)) == {3}


def test_no_profile_leaves_events_unchanged():
    a = Q.events({}, 0, 3600, P, np.random.default_rng(1), lam_per_h=20)
    b = Q.events({}, 0, 3600, P, np.random.default_rng(1), lam_per_h=20, keep=None)
    assert a.equals(b)


def test_small_population_is_a_prefix_of_the_shared_bank():
    """the joint bank holds 161 individuals; a 52-bird scene must get the same voices whatever its level range"""
    big = sample_individuals("flamingo", 161, dict(voice_between=0.5, a=[0.5, 1.0]), seed=5)
    small = sample_individuals("flamingo", 52, dict(voice_between=0.5, a=[0.5, 1.0], level_db=[-30, -12]), seed=5)
    cols = ["individual", "voice_f", "voice_bw", "duration_factor"] + [f"p_type{k}" for k in range(6)]
    assert big[cols].head(52).equals(small[cols])


def test_v3_profile_transfer():
    import challenge as CH
    prof = np.exp(np.sin(np.arange(24) / 24 * 2 * np.pi))
    S = dict(beta=-0.5, shared=dict(lam_per_h=10, bout_scale=1, chorus_per_h=10, f0=0.1, gamma=0, level_hi=-6, kappa=0.02, tex_db=-3),
             sources={"dev_aviary_4": dict(n=161, profile=prof, site=1.0)})
    sp, act = CH.v3_flamingo(40, "dev_aviary_4", S)
    assert max(sp["profile"]) == pytest.approx(1.0) and np.argmax(sp["profile"]) == np.argmax(prof)
    assert act == pytest.approx(np.exp(np.log(prof).mean()) * (40 / 161) ** -0.5, rel=1e-6)
    assert sp["synchrony"]["fraction"] == pytest.approx(0.1)          # gamma = 0: chorus share constant, size grows with N


def test_v4_texture_keeps_its_own_profile():
    import challenge as CH
    prof, tex = np.ones(24), np.r_[np.full(12, 0.5), np.full(12, 2.0)]
    S = dict(beta=-0.5, shared=dict(lam_per_h=10, bout_scale=1, chorus_per_h=10, f0=0.1, gamma=0, level_hi=-6, kappa=0.02, tex_db=-3),
             sources={"dev_aviary_4": dict(n=161, profile=prof, site=1.0, tex=tex)})
    sp, _ = CH.v3_flamingo(40, "dev_aviary_4", S)
    assert sp["texture"]["profile"][:12] == [0.25] * 12 and sp["texture"]["kappa"] == pytest.approx(0.02 * 52 / 40 * 2.0, abs=1e-6)
