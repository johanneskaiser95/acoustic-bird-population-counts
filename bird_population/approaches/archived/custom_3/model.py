#!/usr/bin/env python3
"""Cross-species calibration with partially pooled species intercepts (WP-C3-04).

    ./model.py                -> results/params_dev.csv (every variant fitted on all 44 dev pairs)
    ./model.py --simulate     -> results/simulation.csv, simulation_recovery.csv (known parameters)
    import model; m = model.fit(train, "C", "b", "G"); model.predict(m, test)

Two directions, because the WP formula regresses the exact quantity on the noisy one:
  R  log N = mu + beta*log f + u_s + eps          (WP text; attenuated: dev_5/dev_6 twins have
                                                   the same N but log CWR differs by SD 1.6)
  C  log f = mu + b*log N + u_s + e               (calibration; the baseline is b = 1), inverted:
     N = exp((log f - mu - u_s) / b), b floored at B_MIN
Three stages: a  u_s = 0 (full pooling, OLS), b  u_s ~ N(0, tau^2) by REML + BLUP, c  u_s free
(species dummies). Grouping G: mu, beta per `group` (chorus/sparse); X: mu0 + mu1*s, beta0 + beta1*s
with s = XC flock share. No statsmodels/pymc in the venv: REML profiles sigma^2 out and searches
lambda = tau^2/sigma^2 in one dimension; boundary lambda = 0 is checked explicitly.
Unseen species: (a)/(b) u_s = 0, (c) mean species intercept of its group.
"""
from __future__ import annotations
import argparse, os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # 50x slower on a loaded box otherwise
    os.environ.setdefault(_v, "1")
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
import features as F

B_MIN, N_MIN, N_MAX = 0.1, 1, 1000
FEAT = "cwr"


def reml(y: np.ndarray, X: np.ndarray, Z: np.ndarray) -> dict:
    """Random-intercept LMM y = X beta + Z u + e, u ~ N(0, tau2), e ~ N(0, s2); REML."""
    n, p = X.shape
    ZZ = Z @ Z.T

    def parts(lam):
        Hi = np.linalg.inv(np.eye(n) + lam * ZZ)
        A = X.T @ Hi @ X
        beta = np.linalg.solve(A, X.T @ Hi @ y)
        r = y - X @ beta
        s2 = float(r @ Hi @ r) / (n - p)
        nll = 0.5 * ((n - p) * np.log(s2) - np.linalg.slogdet(Hi)[1] + np.linalg.slogdet(A)[1])
        return nll, beta, r, s2, Hi

    opt = minimize_scalar(lambda e: parts(np.exp(e))[0], bounds=(-12, 8), method="bounded")
    lam = float(np.exp(opt.x)) if opt.fun < parts(0.0)[0] else 0.0
    nll, beta, r, s2, Hi = parts(lam)
    return dict(beta=beta, s2=s2, tau2=lam * s2, u=lam * Z.T @ Hi @ r, nll=nll)


def fixed(d: pd.DataFrame, x: np.ndarray, grouping: str) -> tuple[np.ndarray, np.ndarray]:
    """-> (intercept columns, slope columns); slope columns are x times the modifiers."""
    if grouping == "G":
        m = np.column_stack([(d.group == "chorus").to_numpy(float), (d.group == "sparse").to_numpy(float)])
    else:
        m = np.column_stack([np.ones(len(d)), d.xc_flock_share.to_numpy(float)])
    return m, m * x[:, None]


def yx(d: pd.DataFrame, direction: str) -> tuple[np.ndarray, np.ndarray]:
    lf, ln = F.logf(d, FEAT), np.log(d["count"].to_numpy(float))
    return (ln, lf) if direction == "R" else (lf, ln)


def fit(train: pd.DataFrame, direction: str, stage: str, grouping: str) -> dict:
    y, x = yx(train, direction)
    I, S = fixed(train, x, grouping)
    sp = sorted(train.species.unique())
    Z = np.column_stack([(train.species == s).to_numpy(float) for s in sp])
    m = dict(direction=direction, stage=stage, grouping=grouping, species=sp, u=np.zeros(len(sp)))
    if stage == "a":
        coef, *_ = np.linalg.lstsq(np.hstack([I, S]), y, rcond=None)
        m.update(mu=coef[:2], beta=coef[2:], s2=float(np.var(y - np.hstack([I, S]) @ coef, ddof=4)), tau2=0.0)
    elif stage == "b":
        r = reml(y, np.hstack([I, S]), Z)
        m.update(mu=r["beta"][:2], beta=r["beta"][2:], u=r["u"], s2=r["s2"], tau2=r["tau2"],
                 n_s=train.species.value_counts().reindex(sp).to_numpy())
    else:
        X = np.hstack([Z, S])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        a = pd.Series(coef[:len(sp)], index=sp)
        grp = train.drop_duplicates("species").set_index("species").group
        m.update(a=a, a_group=a.groupby(grp.reindex(a.index)).mean().to_dict(), beta=coef[len(sp):],
                 identified=bool(np.linalg.matrix_rank(X) == X.shape[1]), tau2=np.inf)
    return m


def predict(m: dict, d: pd.DataFrame) -> pd.DataFrame:
    """-> DataFrame(pred (float, clipped), lo95, hi95, b_floored) aligned with d. The interval (stage b
    only) adds the residual and the posterior variance of u_s; it ignores the fixed-effect uncertainty."""
    lf = F.logf(d, FEAT)
    ones = np.ones(len(d))
    I, S = fixed(d, ones, m["grouping"])
    slope = S @ m["beta"]
    if m["stage"] == "c":
        icpt = np.array([m["a"].get(s, m["a_group"].get(g, np.nan)) for s, g in zip(d.species, d.group)])
    else:
        u = dict(zip(m["species"], m["u"]))
        icpt = I @ m["mu"] + np.array([u.get(s, 0.0) for s in d.species])
    sd = np.full(len(d), np.nan)
    if m["stage"] == "b":
        v = {s: 1 / (1 / max(m["tau2"], 1e-12) + n / m["s2"]) for s, n in zip(m["species"], m["n_s"])}
        sd = np.sqrt(m["s2"] + np.array([v.get(s, m["tau2"]) for s in d.species]))
    floored = np.zeros(len(d), bool)
    if m["direction"] == "R":
        ln, lo, hi = icpt + slope * lf, icpt + slope * lf - 1.96 * sd, icpt + slope * lf + 1.96 * sd
    else:
        floored, b = slope < B_MIN, np.maximum(slope, B_MIN)
        ln, lo, hi = (lf - icpt) / b, (lf - icpt - 1.96 * sd) / b, (lf - icpt + 1.96 * sd) / b
    c = lambda z: np.clip(np.exp(z), N_MIN, N_MAX)
    return pd.DataFrame(dict(pred=c(ln), lo95=c(lo), hi95=c(hi), b_floored=floored), index=d.index)


def baseline_logic(train: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    """c0: rate = mean(CWR / N) over the species' training aviaries, N = CWR / rate (estimator.py L425-456)."""
    rate = (train[FEAT] / train["count"]).groupby(train.species).mean()
    pred = d[FEAT] / d.species.map(rate)                                     # unseen species -> NaN
    return pd.DataFrame(dict(pred=pred.where(pred.isna() | (pred > 0), N_MIN).clip(N_MIN, N_MAX), lo95=np.nan,
                             hi95=np.nan, b_floored=False), index=d.index)


def null_logic(train: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    """No feature at all: geometric mean N of the species in training, else of its group (reference only)."""
    ln = np.log(train["count"])
    sp, gr = ln.groupby(train.species).mean(), ln.groupby(train.group).mean()
    z = d.species.map(sp).fillna(d.group.map(gr))
    return pd.DataFrame(dict(pred=np.exp(z), lo95=np.nan, hi95=np.nan, b_floored=False), index=d.index)


# ---- validation on simulated data --------------------------------------------------------------------
def simulate(reps: int = 300, seed: int = 0) -> pd.DataFrame:
    """Design A: 40 species, 1-4 sites each, known mu, beta, tau, sigma -> recovery of all three stages.
    Design B: the real dev layout (species, groups, log N as x, direction C) at the EDA noise level ->
    how well our 44 pairs can pin b at all."""
    rng = np.random.default_rng(seed)
    true = dict(mu_chorus=2.0, mu_sparse=-1.0, beta_chorus=0.9, beta_sparse=0.6, tau=1.0, sigma=0.3)
    rows = []
    for k in range(reps):
        ns = rng.integers(1, 5, 40)
        sp = np.repeat(np.arange(40), ns)
        grp = np.where(sp < 20, "chorus", "sparse")
        u = rng.normal(0, true["tau"], 40)
        x = rng.normal(0, 1.5, 40)[sp] + rng.normal(0, 1.0, len(sp))
        mu = np.where(grp == "chorus", true["mu_chorus"], true["mu_sparse"])
        be = np.where(grp == "chorus", true["beta_chorus"], true["beta_sparse"])
        y = mu + be * x + u[sp] + rng.normal(0, true["sigma"], len(sp))
        # encode as a features table so fit() runs unchanged (direction R: y = log N, x = log f)
        d = pd.DataFrame(dict(species=[f"s{i:02d}" for i in sp], group=grp, xc_flock_share=0.0,
                              count=np.exp(y), audio_hours=1e9, n_clips=1e9))
        d[FEAT] = np.exp(x) - 0.5 / d.audio_hours
        alpha = mu[np.unique(sp, return_index=True)[1]] + u
        for stage in "abc":
            m = fit(d, "R", stage, "G")
            r = dict(design="A", rep=k, stage=stage, beta_chorus=m["beta"][0], beta_sparse=m["beta"][1])
            if stage == "c":
                a_hat = m["a"].to_numpy()
            else:
                a_hat = np.array([m["mu"][0] if s < 20 else m["mu"][1] for s in range(40)]) + m["u"]
                r.update(mu_chorus=m["mu"][0], mu_sparse=m["mu"][1])
                if stage == "b":
                    r.update(tau=np.sqrt(m["tau2"]), sigma=np.sqrt(m["s2"]))
            r["alpha_rmse"] = float(np.sqrt(np.mean((a_hat - alpha) ** 2)))
            rows.append(r)
    real = pd.read_csv(F.HERE / "features_all_species.csv").query("level == 'aviary'").reset_index(drop=True)
    ln = np.log(real["count"].to_numpy(float))
    spi = real.species.astype("category").cat.codes.to_numpy()
    for k in range(reps):
        u = rng.normal(0, 2.0, spi.max() + 1)
        d = real.copy()
        d[FEAT] = np.exp(-1.0 + 0.9 * ln + u[spi] + rng.normal(0, 1.07, len(d))) - 0.5 / d.audio_hours
        m = fit(d, "C", "b", "G")
        rows.append(dict(design="B", rep=k, stage="b", beta_chorus=m["beta"][0], beta_sparse=m["beta"][1],
                         mu_chorus=m["mu"][0], mu_sparse=m["mu"][1], tau=np.sqrt(m["tau2"]), sigma=np.sqrt(m["s2"])))
    return pd.DataFrame(rows), true


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--reps", type=int, default=300)
    a = ap.parse_args()
    if a.simulate:
        s, true = simulate(a.reps)
        s.to_csv(F.HERE / "results/simulation.csv", index=False)
        A = s[s.design == "A"].groupby("stage").mean(numeric_only=True).drop(columns="rep")
        out = []
        for stage, r in A.iterrows():
            for k, v in true.items():
                if k in r and np.isfinite(r[k]):
                    out.append(dict(stage=stage, param=k, true=v, mean_est=r[k], rel_bias=r[k] / v - 1,
                                    share_within_10pct=float((np.abs(s[(s.design == "A") & (s.stage == stage)][k] / v - 1)
                                                              <= 0.1).mean())))
        out = pd.DataFrame(out)
        print(out.round(3).to_string(index=False))
        print("alpha RMSE (A):", A.alpha_rmse.round(3).to_dict())
        B = s[s.design == "B"]
        print(f"design B (real dev layout, b = 0.9, sigma 1.07, tau 2): b_chorus mean {B.beta_chorus.mean():.3f} "
              f"SD {B.beta_chorus.std():.3f}; b_sparse mean {B.beta_sparse.mean():.3f} SD {B.beta_sparse.std():.3f}; "
              f"tau {B.tau.mean():.2f}, sigma {B.sigma.mean():.2f}")
        out.to_csv(F.HERE / "results/simulation_recovery.csv", index=False)
        rng = np.random.default_rng(1)                  # balanced one-way design: REML = ANOVA estimator
        sp = np.repeat(np.arange(15), 4); y = rng.normal(0, 1.3, 15)[sp] + rng.normal(0, 0.7, 60)
        r, g = reml(y, np.ones((60, 1)), np.eye(15)[sp]), y.reshape(15, 4)
        msb, msw = 4 * g.mean(1).var(ddof=1), g.var(axis=1, ddof=1).mean()
        print(f"balanced check: REML tau2 {r['tau2']:.6f} s2 {r['s2']:.6f} | ANOVA {(msb - msw) / 4:.6f} {msw:.6f}")
    else:
        d = pd.read_csv(F.HERE / "features_all_species.csv").query("level == 'aviary'").reset_index(drop=True)
        rows = []
        for direction in "RC":
            for stage in "abc":
                for grouping in "GX":
                    m = fit(d, direction, stage, grouping)
                    rows.append(dict(variant=f"{direction}-{stage}-{grouping}", mu0=m.get("mu", [np.nan] * 2)[0],
                                     mu1=m.get("mu", [np.nan] * 2)[1], beta0=m["beta"][0], beta1=m["beta"][1],
                                     sigma=np.sqrt(m["s2"]) if "s2" in m else np.nan, tau=np.sqrt(m["tau2"])))
        rows = pd.DataFrame(rows)
        rows.to_csv(F.HERE / "results/params_dev.csv", index=False)
        print("fit on all 44 dev pairs (G: mu/beta = chorus, sparse; X: intercept, xc-share term)")
        print(rows.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
