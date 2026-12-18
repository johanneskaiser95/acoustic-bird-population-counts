#!/usr/bin/env python3
"""Eval run (WP-C4-07): the dev test repeated once on the six eval target rows.

Nothing is chosen here: the main model (M3 + poisson, WP-C4-06) and every
variant reported on dev are computed with the frozen code. The scaled variants
use the rate N_hat / N of all eight dev rows (on dev it was LOO over seven).
Refuses to run unless results/eval/preregistration.json matches the code and
the inputs; eval truth is not read (scoring: approaches/compare_all.py).

    ./evaltest.py   -> results/eval.csv, eval rows appended to predictions.csv
"""
from __future__ import annotations
import importlib.util, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import nmix
from callers import RES, run
from devtest import COLS, INPUT, MAIN
from series import APPR, HERE, SPECIES, load, rows

spec = importlib.util.spec_from_file_location("freeze", APPR / "archived/custom_1/freeze.py")
freeze = importlib.util.module_from_spec(spec); spec.loader.exec_module(freeze)


def fits(jobs, workers=8) -> pd.DataFrame:
    with ProcessPoolExecutor(min(workers, os.cpu_count())) as ex:
        out = [r for r, _ in ex.map(run, jobs)]
    for r in out:
        print(f"{r['aviary']:13s} {r['species']:9s} day {r['day']} {r['model']} N_hat {r['N_hat']:3d} "
              f"[{r['lo95']:.0f}, {r['hi95']:.0f}] rho {r['rho']:.3f} lam {r['lam']:.3f}", flush=True)
    return pd.DataFrame(out)


def main():
    freeze.check(HERE, "eval", current=["*.py"], log=True)
    dev = pd.read_csv(RES / "calls_to_callers.csv")
    dev = dev[dev.variant == INPUT]
    rate = (dev.N_hat / dev.N).groupby(dev.model).mean()                               # all 8 dev rows
    av = fits([(a, sp, None, INPUT, m, None) for a, sp, _ in rows("eval") for m in nmix.MODELS])
    dd = fits([(a, sp, None, INPUT, MAIN, int(d)) for a, sp, _ in rows("eval") for d in sorted(load(a, sp).day.unique())])
    av["rate_dev"] = av.model.map(rate)
    dd["rate_dev"] = rate[MAIN]
    pd.concat([av.assign(level="aviary"), dd.assign(level="day")]).drop(columns=["caller"]).to_csv(RES / "eval.csv", index=False)

    meth = "N-mixture {m} + poisson calls/caller, "
    p = []
    for x in av.itertuples():
        sp = SPECIES[x.species]["common"]
        p.append(dict(aviary_id=x.aviary, species=sp, split="eval", level="aviary", day=None, predicted_count=int(x.N_hat),
                      lo95=x.lo95, hi95=x.hi95, seed=None, variant=x.model, method=meth.format(m=x.model) + "no calibration"))
        p.append(dict(aviary_id=x.aviary, species=sp, split="eval", level="aviary", day=None,
                      predicted_count=max(int(round(x.N_hat / x.rate_dev)), 0), lo95=x.lo95 / x.rate_dev,
                      hi95=x.hi95 / x.rate_dev, seed=None, variant=f"{x.model}-scaled",
                      method=meth.format(m=x.model) + "global rate of all dev rows"))
    p += [dict(aviary_id=x.aviary, species=SPECIES[x.species]["common"], split="eval", level="day", day=f"d{int(x.day)}",
               predicted_count=int(x.N_hat), lo95=x.lo95, hi95=x.hi95, seed=None, variant=MAIN,
               method=meth.format(m=MAIN) + "no calibration") for x in dd.itertuples()]
    old = pd.read_csv(HERE / "predictions.csv", dtype={"day": str, "variant": str})
    pd.concat([old[old.split != "eval"], pd.DataFrame(p, columns=COLS)]).to_csv(HERE / "predictions.csv", index=False)
    print(f"{len(p)} eval rows -> predictions.csv; open intervals (hi95 = inf): "
          f"{int(np.isinf(av[av.model == MAIN].hi95).sum())}/6 aviaries, {int(np.isinf(dd.hi95).sum())}/{len(dd)} days")


if __name__ == "__main__":
    main()
