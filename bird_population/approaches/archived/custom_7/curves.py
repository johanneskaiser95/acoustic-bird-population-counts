#!/usr/bin/env python3
"""Feature -> N as a small monotone curve family, frozen before any dev evaluation (WP-C7-01).

Why: every submission fits feature -> N on 2-4 dev points (52-161 flamingos) and then
extrapolates to 11 and 195. The *shape* of that map needs many known N, and only the
synthetic v3 aviaries (N 1-210, exact) have them; dev supplies a single *scale*.

One scale principle for every curve: the dev parameter is a gain s on the feature axis,
    f_real = s * h(N; theta)         N_hat = h^-1(f / s; theta),
theta (<= 1 parameter) comes from simulation. Why a gain: the known synthetic domain shift
(same counter, other portal) is multiplicative (per-clip correlation > 0.9, ~half the
count), and the real flamingo counter's ceiling (n_max 50) is half the synthetic one
(n_max 100) -- a gain carries a ceiling along, a population scale would not.

    lin0   h = N                   theta: -          (the reference recipe's form)
    affine h = N + N0              theta: N0 [birds]  offset of the feature at N = 0
    power  h = N ** b              theta: b
    sat    h = N / (K + N)         theta: K [birds]  half-saturation; s is the ceiling
    loglin h = ln(N / N0)          theta: N0 [birds]  ln N linear in f ("log-linear")

Fits minimise the squared log error (populations span two decades). The curve per
species x feature is chosen on synthetic data only (choose()); dev never picks a curve.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr

N_MIN, CAP_FACTOR = 1, 4           # target species present -> N >= 1; cap = 4 x largest synthetic N of the donor
GATE_RHO, MARGIN = 0.8, 0.9        # shape used only if Spearman(f, N) >= 0.8 on the XC split and it beats lin0 by >= 10 %
SEEDS = (0, 1, 2)                  # median over counter seeds, as the reference does
FIT_SPLIT, STABILITY_SPLITS = "dev", ("eval", "test")   # XC fits the shape; iNat / Obs.org test its stability

# target species -> synthetic shape donor, main feature (= the reference's), secondary features
SPECIES = {"Greater flamingo": dict(key="flamingo", donor="flamingo", main="p99_aviary", other=["p90_aviary", "fcwr"]),
           "Hadada ibis": dict(key="ibis", donor="hadada", main="top1pct_daymean", other=["p90_daymean", "bout_rate"]),
           # no synthetic quelea: house sparrow is the chorus-regime passerine chatter closest to it
           "Red-billed quelea": dict(key="quelea", donor="house_sparrow", main="cwr", other=["p90_aviary"])}


def _grid(name: str, n: np.ndarray) -> np.ndarray:
    lo, hi = float(n.min()), float(n.max())
    return {"lin0": np.array([np.nan]),
            "affine": np.linspace(-0.95 * lo, 3 * hi, 600),
            "power": np.geomspace(0.05, 5, 400),
            "sat": np.geomspace(0.05 * lo, 50 * hi, 400),
            "loglin": np.geomspace(1e-3 * lo, hi, 400)}[name]


def inverse(name: str, u, theta: float, cap: float) -> np.ndarray:
    """N from the gain-normalised feature u = f / s, clipped to [N_MIN, cap]."""
    u = np.asarray(u, float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if name == "lin0":
            n = u
        elif name == "affine":
            n = u - theta
        elif name == "power":
            n = np.where(u > 0, np.abs(u) ** (1 / theta), 0.0)
        elif name == "sat":
            n = np.where(u < 1, theta * u / (1 - u), np.inf)
        elif name == "loglin":
            n = theta * np.exp(u)
        else:
            raise KeyError(name)
    return np.clip(np.nan_to_num(n, nan=N_MIN, posinf=cap), N_MIN, cap)


CURVES = ("lin0", "affine", "power", "sat", "loglin")


def _loss(name, f, n, theta, logs, cap):
    """Squared log error for a vector of log-gains (vectorised over logs)."""
    u = f[None, :] / np.exp(logs)[:, None]
    return ((np.log(inverse(name, u, theta, cap)) - np.log(n)[None, :]) ** 2).sum(1)


def fit_scale(name: str, f, n, theta: float, cap: float) -> tuple[float, float]:
    """One gain s for fixed shape -> (s, summed squared log error). Grid, then bounded refine."""
    f, n = np.asarray(f, float), np.asarray(n, float)
    pos = f[f > 0]
    if not len(pos):
        return np.nan, np.inf
    logs = np.linspace(np.log(pos.min()) - 12, np.log(pos.max()) + 12, 2401)
    L = _loss(name, f, n, theta, logs, cap)
    i = int(np.argmin(L)); step = logs[1] - logs[0]
    r = minimize_scalar(lambda x: _loss(name, f, n, theta, np.array([x]), cap)[0],
                        bounds=(logs[i] - step, logs[i] + step), method="bounded")
    return (float(np.exp(r.x)), float(r.fun)) if r.fun <= L[i] else (float(np.exp(logs[i])), float(L[i]))


def fit_shape(name: str, f, n, cap: float) -> tuple[float, float, float]:
    """theta and s jointly on synthetic aviaries -> (theta, s, rmsle)."""
    f, n = np.asarray(f, float), np.asarray(n, float)
    best = (np.nan, np.nan, np.inf)
    for th in _grid(name, n):
        s, L = fit_scale(name, f, n, th, cap)
        if L < best[2]:
            best = (float(th), s, L)
    return best[0], best[1], float(np.sqrt(best[2] / len(n)))


def predict(name: str, f, theta: float, s: float, cap: float) -> np.ndarray:
    return inverse(name, np.asarray(f, float) / s, theta, cap)


def informative(f, n) -> float:
    return float(spearmanr(f, n).statistic)


def choose(crit: dict[str, float], rho: float) -> str:
    """Frozen rule: the synthetic shape is used only for a feature that tracks N on the XC split
    (rho >= GATE_RHO) and only if its cross-portal shape error beats lin0 by at least 10 %."""
    if not np.isfinite(rho) or rho < GATE_RHO:
        return "lin0"
    cand = {c: v for c, v in crit.items() if c != "lin0" and np.isfinite(v)}
    if not cand:
        return "lin0"
    best = min(cand, key=cand.get)
    return best if cand[best] <= MARGIN * crit["lin0"] else "lin0"
