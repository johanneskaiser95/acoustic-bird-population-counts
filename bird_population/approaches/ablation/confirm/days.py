#!/usr/bin/env python3
"""WP-P-02: paired test per day, flamingo. Per aviary and day the p99 (median over seeds 0-2) and the day's occupancy, the flock index
aviary-wide, the rate leave-one-aviary-out at aviary level as in stage 3. Error per day with and without the factor, as the ibis day test.

    $PY confirm/days.py prereg      -> confirm/days_prereg.json
    $PY confirm/days.py evaluate    -> results/confirm_days.csv, confirm_days.json
Limit: the days of one aviary share N; this measures stability, not generalisation.
"""
from __future__ import annotations
import argparse, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from common import C, RES, SP, S2, flock_table, freeze, frozen

RULE = dict(comparison="|day prediction - N| with factor 1 + FI * occ_day^2 vs without, on the CRNN p99 of the day",
            rate="mean over the calibration aviaries of (aviary feature / N); dev days: the other dev aviaries, eval days: all dev aviaries",
            test="Wilcoxon signed rank over days, two-sided, separately on dev (11 days) and eval (16 days)",
            criterion="factor better: median difference < 0 and p < 0.05, on dev and on eval")


def day_tables(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in t.itertuples():
        c = S2.S1.load("crnn", SP, r.aviary)
        a = S2.S1.load("aria", SP, r.aviary)
        whole = float(np.median([np.percentile(g.value, 99) for _, g in c.groupby("seed")]))
        occ_day = a.groupby("day").apply(lambda g: float((g.dur_s * g.positive).sum() / g.dur_s.sum()), include_groups=False)
        for day, g in c.groupby("day"):
            rows.append(dict(aviary=r.aviary, split=r.split, n=r.true_count, day=day, whole=whole, occ_whole=r.occ, fi=r.fi, occ_day=float(occ_day[day]),
                             p99=float(np.median([np.percentile(s.value, 99) for _, s in g.groupby("seed")]))))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["prereg", "evaluate"])
    if ap.parse_args().step == "prereg":
        return freeze(__file__, RULE)
    frozen(__file__)
    d = day_tables(flock_table())
    av = d.drop_duplicates("aviary").set_index("aviary")
    for name, fac_whole, fac_day in (("plain", 1.0, 1.0), ("flock", 1 + av.fi * av.occ_whole ** 2, 1 + d.fi * d.occ_day ** 2)):
        rate = (av.whole * fac_whole / av.n)[av.split == "dev"]
        k = d.apply(lambda r: rate.drop(r.aviary).mean() if r.split == "dev" else rate.mean(), axis=1)
        d[f"pred_{name}"] = (d.p99 * fac_day / k).round().clip(lower=0)
        d[f"err_{name}"] = (d[f"pred_{name}"] - d.n).abs()
    d["delta"] = d.err_flock - d.err_plain
    d.round(3).to_csv(RES / "confirm_days.csv", index=False)
    out = {}
    for split, g in d.groupby("split"):
        out[split] = dict(days=len(g), mae_plain=float(g.err_plain.mean()), mae_flock=float(g.err_flock.mean()), median_delta=float(g.delta.median()),
                          better=int((g.delta < 0).sum()), worse=int((g.delta > 0).sum()), wilcoxon_p=float(wilcoxon(g.delta).pvalue) if (g.delta != 0).any() else None)
    out["passed"] = all(out[s]["median_delta"] < 0 and (out[s]["wilcoxon_p"] or 1) < 0.05 for s in ("dev", "eval"))
    (RES / "confirm_days.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
