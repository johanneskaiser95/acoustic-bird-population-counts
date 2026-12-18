#!/usr/bin/env python3
"""N-mixture model for one site with a constant population N (WP-C4-03).

Every clip is a repeated count of the same N birds, so N and the detection
probability can be estimated jointly, without any dev calibration:
    M0  y ~ Binomial(N, p)
    M1  y ~ BetaBinomial(N, p, rho)               clustered calling, rho = intra-clip correlation
    M2  M1 with logit p_h = Fourier(hour, 2 harmonics)   diurnal cycle
    M3  M2 + zero-inflation psi_h (same basis)            inactive phases
Observation stage (WP-C4-05, caller="poisson"): the counter counts calls, not
callers; each caller gives 1 + Poisson(lam) calls, so y = Z + Poisson(lam Z) with
Z ~ M0..M3. This also removes the hard bound N >= max(y). caller="presence": y is 0/1 and
P(y = 1) = 1 - P(Z = 0) (Royle-Nichols); with one site and free p this cannot
identify N (any N matches the detection rate), kept to show exactly that.

N is profiled on an integer grid, everything else is maximised per N. Clips carry
weight 1/L (L = thinning step, WP-C4-02): the same effective sample size as
keeping every L-th clip, without throwing clips away. The 95 % interval is
{N : profile >= max - chi2_1(0.95)/2}; if it reaches the grid end the data do not
bound N and hi95 = inf. Why N can be identified at all: the beta-binomial
tends to a negative binomial as N -> inf, so only the *bounded* upper tail of y/N
distinguishes finite N — the model reads N from the same tail the reference
system uses, with an explicit likelihood instead of a calibration.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, expit, gammaln
from scipy.stats import chi2

NMAX = 500
MODELS = ("M0", "M1", "M2", "M3")
THR = chi2.ppf(0.95, 1) / 2
BIG = 1e12


@dataclass
class Counts:
    H: np.ndarray        # (G, Y+1) weighted histogram of y per hour group
    X: np.ndarray        # (G, P) Fourier design of those hours
    ymax: int
    n_eff: float


def fourier(h, K: int) -> np.ndarray:
    a = 2 * np.pi * np.asarray(h, float) / 24
    return np.column_stack([np.ones_like(a)] + [f(k * a) for k in range(1, K + 1) for f in (np.cos, np.sin)])


def counts(y, hour=None, w=1.0, K: int = 2) -> Counts:
    y = np.asarray(y, int)
    hour = np.zeros_like(y) if hour is None else np.asarray(hour, int)
    hs, g = np.unique(hour, return_inverse=True)
    H = np.zeros((len(hs), y.max() + 1))
    np.add.at(H, (g, y), np.broadcast_to(np.asarray(w, float), y.shape))
    return Counts(H, fourier(hs, min(K, (len(hs) - 1) // 2)), int(y.max()), float(H.sum()))


def layout(model: str, P: int, caller: str) -> dict:
    n_p = 1 if model in ("M0", "M1") else P
    sl, i = {}, 0
    for k, n in (("p", n_p), ("s", int(model != "M0")), ("psi", P if model == "M3" else 0), ("lam", int(caller == "poisson"))):
        sl[k] = slice(i, i + n); i += n
    sl["n"] = i
    return sl


def log_pz(N: int, p: np.ndarray, s, zs: np.ndarray) -> np.ndarray:
    """(G, len(zs)) log P(Z = z) under Binomial (s None) or BetaBinomial(N, p, concentration s)."""
    lc = gammaln(N + 1) - gammaln(zs + 1) - gammaln(N - zs + 1)
    if s is None:
        return lc + zs * np.log(p) + (N - zs) * np.log1p(-p)
    a, b = p * s, (1 - p) * s
    return lc + betaln(zs + a, N - zs + b) - betaln(a, b)


def log_py(theta, N: int, c: Counts, model: str, caller: str) -> np.ndarray:
    sl = layout(model, c.X.shape[1], caller)
    tp = theta[sl["p"]]
    p = np.clip(expit(c.X[:, :len(tp)] @ tp), 1e-12, 1 - 1e-12)[:, None]
    s = np.exp(theta[sl["s"]][0]) if model != "M0" else None
    zmax = min(N, c.ymax)
    zs = np.arange(zmax + 1)
    lz = log_pz(N, p, s, zs)
    if model == "M3":
        psi = expit(c.X @ theta[sl["psi"]])[:, None]
        lz = np.log1p(-psi + 1e-15) + lz
        lz[:, :1] = np.logaddexp(np.log(psi + 1e-300), lz[:, :1])
    if caller == "plain":
        return lz
    if caller == "presence":                                      # y = 1{Z >= 1}: Royle-Nichols occupancy
        return np.column_stack([lz[:, 0], np.log(np.maximum(-np.expm1(lz[:, 0]), 1e-300))])
    lam = np.exp(theta[sl["lam"]][0])
    ys = np.arange(c.ymax + 1)[:, None]
    k = ys - zs[None, :]
    mu = lam * zs[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        lM = np.where(k >= 0, k * np.log(np.where(mu > 0, mu, 1)) - mu - gammaln(np.maximum(k, 0) + 1), -np.inf)
    lM[:, 0] = np.where(ys[:, 0] == 0, 0.0, -np.inf)
    m = lz.max(1, keepdims=True)                                  # sum over z in probability space, rescaled
    return np.log(np.maximum(np.exp(lz - m) @ np.exp(lM).T, 1e-300)) + m


def negll(theta, N, c, model, caller) -> float:
    ly = log_py(theta, N, c, model, caller)
    m = c.H > 0
    if not np.isfinite(ly[m]).all():
        return BIG
    return -float((c.H[m] * ly[m]).sum())


def start(c: Counts, N: int, model: str, caller: str) -> np.ndarray:
    sl = layout(model, c.X.shape[1], caller)
    th = np.zeros(sl["n"])
    ybar = (c.H * np.arange(c.ymax + 1)).sum() / c.n_eff
    zero = c.H[:, 0].sum() / c.n_eff
    psi0 = min(max(zero - 0.05, 0.05), 0.9) if model == "M3" else 0.0
    lam0 = 0.3 if caller == "poisson" else 0.0
    th[sl["p"].start] = np.log(q := np.clip(ybar / (1 + lam0) / (1 - psi0) / N, 1e-6, 0.9)) - np.log1p(-q)
    if model != "M0":
        th[sl["s"]] = np.log(5.0)
    if model == "M3":
        th[sl["psi"].start] = np.log(psi0 / (1 - psi0))
    if caller == "poisson":
        th[sl["lam"]] = np.log(lam0)
    return th


def bounds(model: str, P: int, caller: str):
    sl = layout(model, P, caller)
    b = [(-25, 25)] * sl["n"]
    for i in range(sl["s"].start, sl["s"].stop):
        b[i] = (-6, 12)                        # concentration 0.0025 .. 1.6e5 (-> binomial)
    for i in range(sl["lam"].start, sl["lam"].stop):
        b[i] = (-7, 3)
    return b


def grid(lo: int, hi: int = NMAX) -> np.ndarray:
    g = set(range(lo, min(hi, 60) + 1)) | set(np.round(np.geomspace(max(lo, 60), hi, 100)).astype(int).tolist())
    return np.array(sorted(x for x in g if lo <= x <= hi))


def _opt(th, N, c, model, caller, B):
    r = minimize(negll, th, args=(N, c, model, caller), method="L-BFGS-B", bounds=B)
    return -r.fun, r.x


def profile(c: Counts, model: str, caller: str = "plain", nmax: int = NMAX):
    """-> (N array, profile log-lik array, theta per N). Ascending pass (warm and fresh start per N,
    the better wins -- a warm start alone got stuck at N = 1, lam = 20 in the poisson stage), then a
    descending warm pass; max of all."""
    lo = max(c.ymax, 1) if caller == "plain" else 1
    Ns = grid(lo, nmax)
    B = bounds(model, c.X.shape[1], caller)
    ll, th = np.full(len(Ns), -np.inf), [None] * len(Ns)
    x = start(c, Ns[0], model, caller)
    for i, N in enumerate(Ns):
        f, x = max(_opt(x, N, c, model, caller, B), _opt(start(c, N, model, caller), N, c, model, caller, B),
                   key=lambda r: r[0])
        ll[i], th[i] = f, x
    for i in range(len(Ns) - 2, -1, -1):
        f, x = _opt(th[i + 1], Ns[i], c, model, caller, B)
        if f > ll[i] + 1e-9:
            ll[i], th[i] = f, x
    k = int(np.argmax(ll))                                        # refine to every integer around the maximum
    a, b = Ns[max(k - 1, 0)], Ns[min(k + 1, len(Ns) - 1)]
    extra = [N for N in range(a + 1, b) if N not in set(Ns.tolist())]
    for N in extra:
        f, x = _opt(th[k], N, c, model, caller, B)
        Ns, ll, th = np.append(Ns, N), np.append(ll, f), th + [x]
    o = np.argsort(Ns)
    return Ns[o], ll[o], [th[i] for i in o]


def interval(Ns, ll, thr: float = THR):
    """Profile-likelihood interval, linearly interpolated between grid points; hi = inf if open at the top."""
    k = int(np.argmax(ll)); cut = ll[k] - thr
    i = k
    while i > 0 and ll[i - 1] >= cut:
        i -= 1
    lo = float(Ns[i]) if i == 0 else float(np.interp(cut, [ll[i - 1], ll[i]], [Ns[i - 1], Ns[i]]))
    j = k
    while j < len(Ns) - 1 and ll[j + 1] >= cut:
        j += 1
    hi = np.inf if j == len(Ns) - 1 else float(np.interp(cut, [ll[j + 1], ll[j]], [Ns[j + 1], Ns[j]]))
    return lo, hi


def pooled(c: Counts) -> Counts:
    """M0/M1 have no hour term: one histogram row gives the same likelihood, G times faster."""
    return Counts(c.H.sum(0, keepdims=True), c.X[:1, :1], c.ymax, c.n_eff)


def fit(c: Counts, model: str, caller: str = "plain", nmax: int = NMAX) -> dict:
    if model in ("M0", "M1"):
        c = pooled(c)
    Ns, ll, th = profile(c, model, caller, nmax)
    k = int(np.argmax(ll))
    lo, hi = interval(Ns, ll)
    N = int(Ns[k])
    sl = layout(model, c.X.shape[1], caller)
    t = th[k]
    out = dict(model=model, caller=caller, N_hat=N, lo95=lo, hi95=hi, ll=float(ll[k]), n_par=sl["n"] + 1,
               at_bound=bool(k == len(Ns) - 1), n_eff=c.n_eff, ymax=c.ymax,
               p_mean=float(expit(c.X[:, :len(t[sl["p"]])] @ t[sl["p"]]).mean()),
               rho=float(1 / (1 + np.exp(t[sl["s"]][0]))) if model != "M0" else 0.0,
               psi_mean=float(expit(c.X @ t[sl["psi"]]).mean()) if model == "M3" else 0.0,
               lam=float(np.exp(t[sl["lam"]][0])) if caller == "poisson" else 0.0)
    out["identifiable"] = bool(np.isfinite(hi) and not out["at_bound"] and hi <= 1.5 * N and lo >= 0.5 * N)
    out["profile"] = (Ns, ll)
    return out


def simulate(N: int, p: float, rho: float, T: int, psi: float = 0.0, rng=None) -> np.ndarray:
    rng = np.random.default_rng(rng)
    s = 1 / rho - 1
    y = rng.binomial(N, rng.beta(p * s, (1 - p) * s, T))
    return np.where(rng.random(T) < psi, 0, y)
