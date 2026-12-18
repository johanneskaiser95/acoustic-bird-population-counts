#!/usr/bin/env python3
"""When does the upper tail beat the mean? A Monte-Carlo on the count process alone.

No audio, no network: clips are drawn straight from the calling model, so the only
thing measured is the estimator, not the counter. Sweeps the two site-level
nuisance parameters against each other:

    activity contrast   sites differ in how often they call at all (a)
    rate contrast       sites differ in calls per active clip (q)

For each cell: per-bird rate CV of the mean and of p99 over 6 sites of different
population, and the leave-one-out MAE of a one-parameter rate. The real corpus sits
at activity contrast ≈ 2.7 and rate contrast ≈ 1.2 (ibis: 8.3 vs 3.1 bouts/h at
equal population, 1.25-1.31 vs 1.36-1.57 calls per active clip).

    ./when_tail_wins.py > when_tail_wins.txt
"""
from __future__ import annotations
import numpy as np

POPS = [4, 8, 16, 32, 64, 128]
DAYS, N_CLIPS, KAPPA, Q0, A0 = 3, 1000, 12.0, 0.25, 0.5
SEEDS = 40


def sites(rng, a_contrast, q_contrast, cap=None):
    """One draw of 6 sites; a and q are *site* properties spread over the contrast."""
    out = []
    for i, P in enumerate(POPS):
        f = np.exp(rng.uniform(-1, 1) * np.log(a_contrast) / 2)
        g = np.exp(rng.uniform(-1, 1) * np.log(q_contrast) / 2)
        a, q = np.clip(A0 * f, 0.01, 1.0), np.clip(Q0 * g, 0.005, 0.95)
        c = []
        for _ in range(DAYS):
            act = rng.random(N_CLIPS) < a
            p = rng.beta(q * KAPPA, (1 - q) * KAPPA, N_CLIPS)
            k = rng.binomial(P, p) * act
            c.append(np.minimum(k, cap) if cap else k)
        out.append((P, np.concatenate(c)))
    return out


def loo_mae(vals, pops):
    r = np.array(vals) / np.array(pops)
    return float(np.mean([abs(round(vals[i] / np.mean(np.delete(r, i))) - pops[i]) for i in range(len(pops))]))


def run(a_contrast, q_contrast, cap=None):
    res = {k: [] for k in ("mean", "p99", "top1")}
    cv = {k: [] for k in res}
    for s in range(SEEDS):
        rng = np.random.default_rng(s)
        st = sites(rng, a_contrast, q_contrast, cap)
        pops = [P for P, _ in st]
        v = {"mean": [c.mean() for _, c in st], "p99": [np.percentile(c, 99) for _, c in st],
             "top1": [np.sort(c)[-len(c) // 100:].mean() for _, c in st]}
        for k in res:
            res[k].append(loo_mae(v[k], pops))
            r = np.array(v[k]) / np.array(pops); cv[k].append(r.std() / r.mean())
    return {k: (float(np.mean(res[k])), float(np.mean(cv[k]))) for k in res}


if __name__ == "__main__":
    print("Leave-one-out-MAE über 6 Volieren (4…128 Vögel), Mittel über 40 Ziehungen.")
    print("In Klammern: CV der Rate je Vogel — das ist, was die Kalibrierung trägt.\n")
    print(f"{'a-Kontrast':>10s} {'q-Kontrast':>10s} | {'Mittelwert':>18s} {'p99':>18s} {'obere 1 %':>18s}   Gewinner")
    for a_c in (1.0, 2.0, 3.0, 5.0):
        for q_c in (1.0, 1.5, 2.5, 4.0):
            r = run(a_c, q_c)
            best = min(r, key=lambda k: r[k][0])
            name = {"mean": "Mittelwert", "p99": "p99", "top1": "obere 1 %"}[best]
            mark = "" if best == "mean" else "  <-- Rand gewinnt"
            print(f"{a_c:10.1f} {q_c:10.1f} | " + " ".join(f"{r[k][0]:8.2f} ({r[k][1]:.3f})" for k in ("mean", "p99", "top1"))
                  + f"   {name}{mark}")
    print("\nMit Zähler-Deckel bei 50 Rufen je Clip (v1-Situation):")
    for a_c, q_c in ((2.7, 1.2), (5.0, 1.0)):
        r = run(a_c, q_c, cap=50)
        print(f"{a_c:10.1f} {q_c:10.1f} | " + " ".join(f"{r[k][0]:8.2f} ({r[k][1]:.3f})" for k in ("mean", "p99", "top1")))
    print("\nDer reale Korpus (Ibis): a-Kontrast 2.7, q-Kontrast 1.2")
    r = run(2.7, 1.2)
    print(f"{2.7:10.1f} {1.2:10.1f} | " + " ".join(f"{r[k][0]:8.2f} ({r[k][1]:.3f})" for k in ("mean", "p99", "top1")))
