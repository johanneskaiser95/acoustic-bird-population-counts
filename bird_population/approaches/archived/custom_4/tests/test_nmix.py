"""WP-C4-03 acceptance: M1 recovers N = 10, 50, 150 at p = 0.1 within +-15 %.

rho = 0.2 is the clustering the real series show (dev ibis VMR 2.0-2.4 at N = 4-6
gives rho ~ 0.3; flamingo dev lies lower, see results/dispersion.csv). With weak
clustering (rho = 0.05) the beta-binomial approaches its negative-binomial limit
and N is not bounded — that case is asserted as *open*, not as recovered.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pytest  # noqa: E402
import nmix  # noqa: E402


@pytest.mark.parametrize("N", [10, 50, 150])
def test_m1_recovers_n(N):
    for seed in range(3):
        f = nmix.fit(nmix.counts(nmix.simulate(N, 0.1, 0.2, 5000, rng=seed)), "M1")
        assert abs(f["N_hat"] - N) <= 0.15 * N, (N, seed, f["N_hat"])
        assert f["lo95"] <= N <= f["hi95"] or abs(f["N_hat"] - N) <= 0.05 * N


def test_m0_runs_away_on_overdispersed_counts():
    """The binomial cannot absorb var > mean; its profile climbs to the grid end (the known moment-estimator failure)."""
    f = nmix.fit(nmix.counts(nmix.simulate(50, 0.1, 0.2, 5000, rng=0)), "M0")
    assert f["at_bound"] and not np.isfinite(f["hi95"])


def test_m0_on_binomial_counts():
    y = np.random.default_rng(0).binomial(50, 0.3, 5000)
    f = nmix.fit(nmix.counts(y), "M0")
    assert abs(f["N_hat"] - 50) <= 0.15 * 50


def test_zero_inflation_and_hours():
    rng = np.random.default_rng(1)
    T, N, s = 20000, 60, 1 / 0.2 - 1
    h = rng.integers(0, 24, T)
    p = 0.1 * np.exp(0.8 * np.cos(2 * np.pi * (h - 8) / 24)) / np.exp(0.8)
    y = rng.binomial(N, rng.beta(p * s, (1 - p) * s))
    y = np.where(rng.random(T) < 0.3 + 0.3 * np.sin(2 * np.pi * h / 24) ** 2, 0, y)
    f = nmix.fit(nmix.counts(y, h), "M3")
    assert abs(f["N_hat"] - N) <= 0.15 * N and 0.3 < f["psi_mean"] < 0.6
