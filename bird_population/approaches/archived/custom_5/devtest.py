#!/usr/bin/env python3
"""Dev-LOO of the spatial features on top of the reference (WP-C5-05).

Candidates fixed in the WP file before this ran:
  lowerbound  N = max(reference, ceil(p99 of distinguishable directions per target clip))   all species
  coherence   flamingo only: feature v / MSC (reference feature over the median target-band coherence,
              exponent 1 from MSC ~ 1/K for K incoherent sources), one-parameter rate from the other
              stereo flamingo row; quelea/ibis have one stereo dev row each -> not identifiable
Mono and dead-channel rows (flamingo dev_2, dev_5; quelea dev_1; ibis dev_2) keep the reference
dev-LOO value (approaches/new_approach/predictions.csv, variant select) and are marked as fallback.

    ./devtest.py      -> results/dev.csv, results/dev_sensitivity.csv, predictions.csv (split=dev),
                         results/params.json (parameters fitted on all of dev, for the freeze in WP-C5-06)
"""
from __future__ import annotations
import json, sys
import numpy as np, pandas as pd

from directions import HERE, ROOT, RES

sys.path.insert(0, str(ROOT / "approaches/scripts_tmp_results"))
from summary_schema import COLS  # noqa: E402

SP = {"flamingo": "Greater flamingo", "quelea": "Red-billed quelea", "hadada": "Hadada ibis"}
DEV = {"flamingo": {"dev_aviary_2": 107, "dev_aviary_4": 161, "dev_aviary_5": 52, "dev_aviary_6": 52},
       "quelea": {"dev_aviary_1": 153, "dev_aviary_3": 61}, "hadada": {"dev_aviary_2": 6, "dev_aviary_4": 4}}
STEREO = {("flamingo", "dev_aviary_4"), ("flamingo", "dev_aviary_6"), ("quelea", "dev_aviary_3"), ("hadada", "dev_aviary_4")}
CRNN = ROOT / "approaches/new_approach/models"


def reference() -> pd.DataFrame:
    p = pd.read_csv(ROOT / "approaches/new_approach/predictions.csv")
    return p[(p.variant == "select") & (p.split == "dev") & (p.level == "aviary")]


def p99_flamingo(a: str) -> float:
    """reference feature 'crnn p99 + aviary' = median over the three seeds (new_approach/select.clip_vals)."""
    return float(np.median([np.percentile(pd.read_csv(CRNN / f"flamingo_seed{s}/clips_{a}.csv")["count"], 99) for s in (0, 1, 2)]))


def main():
    ref = reference()
    dirs = pd.read_csv(RES / "directions.csv")
    dirs = dirs[(dirs.set == "target") & (dirs.day == "all")].set_index(["species", "aviary"])
    coh = pd.read_csv(RES / "coherence.csv")
    coh = coh[coh.day == "all"].set_index(["species", "aviary"])
    v = {a: p99_flamingo(a) for a in DEV["flamingo"]}
    n = DEV["flamingo"]
    for h in n:                                                              # reproduce the reference LOO exactly
        r = np.mean([v[a] / n[a] for a in n if a != h])
        got = int(ref[(ref.aviary_id == h) & (ref.species == SP["flamingo"])].predicted_count.iloc[0])
        assert max(int(round(v[h] / r)), 0) == got, (h, v[h] / r, got)
    rows = []
    for sp, dev in DEV.items():
        for a, N in dev.items():
            rp = int(ref[(ref.aviary_id == a) & (ref.species == SP[sp])].predicted_count.iloc[0])
            st = (sp, a) in STEREO
            bound = int(np.ceil(dirs.loc[(sp, a), "dirs_p99"])) if st else np.nan
            rows.append(dict(species=sp, aviary=a, variant="lowerbound", stereo=st, fallback=not st, true=N, ref=rp,
                             bound=bound, pred=max(rp, bound) if st else rp))
            if sp == "flamingo" and st:
                other = next(s for s in dev if (sp, s) in STEREO and s != a)
                vp = {x: v[x] / coh.loc[(sp, x), "coh_med"] for x in (a, other)}
                rate = vp[other] / dev[other]
                rows.append(dict(species=sp, aviary=a, variant="coherence", stereo=True, fallback=False, true=N, ref=rp,
                                 v=v[a], msc=coh.loc[(sp, a), "coh_med"], rate=rate, pred=max(int(round(vp[a] / rate)), 0)))
            else:
                rows.append(dict(species=sp, aviary=a, variant="coherence", stereo=st, fallback=True, true=N, ref=rp, pred=rp))
    d = pd.DataFrame(rows)
    d["abs_err"], d["ref_err"] = (d.pred - d.true).abs(), (d.ref - d.true).abs()
    mae = d.groupby("variant").abs_err.mean()
    main_var = "coherence" if mae["coherence"] < mae["lowerbound"] else "lowerbound"         # tie -> parameter-free A
    d.to_csv(RES / "dev.csv", index=False, float_format="%.4g")
    meth = {"lowerbound": "max(reference, ceil p99 directions/clip)", "coherence": "CRNN p99 / MSC 400-1500 Hz, rate from other stereo row"}
    out = []
    for r in d.itertuples():
        m = f"fallback reference ({'mono/defect' if not r.stereo else 'not identifiable, one stereo dev row'})" if r.fallback else meth[r.variant]
        for var in [r.variant] + (["main"] if r.variant == main_var else []):
            out.append(dict(aviary_id=r.aviary, species=SP[r.species], split="dev", level="aviary", day=None, predicted_count=int(r.pred),
                            lo95=None, hi95=None, seed=None, variant=var, method=f"{m} (LOO)"))
    pd.DataFrame(out, columns=COLS).to_csv(HERE / "predictions.csv", index=False)
    pd.set_option("display.width", 250)
    print(d.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print("\nMAE per species (reference in brackets):")
    for (var, sp), g in d.groupby(["variant", "species"]):
        print(f"  {var:11s} {sp:9s} {g.abs_err.mean():6.2f}  ({g.ref_err.mean():.2f})")
    print("  all 8 rows:", mae.round(3).to_dict(), f"reference {d[d.variant == 'lowerbound'].ref_err.mean():.3f}", "-> main:", main_var)
    fl = [a for a in DEV["flamingo"] if ("flamingo", a) in STEREO]
    params = dict(main=main_var, lowerbound=dict(quantile=99, rounding="ceil", clips="target, conf >= 0.3 incl. aliases"),
                  coherence=dict(species="flamingo", feature="median over seeds of CRNN p99 per aviary / coh_med 400-1500 Hz",
                                 rate=float(np.mean([v[a] / coh.loc[("flamingo", a), "coh_med"] / DEV["flamingo"][a] for a in fl])),
                                 rate_rows=fl),
                  resolution=pd.read_csv(RES / "resolution.csv").set_index("species")[["delta_tdoa_samples", "delta_ild_db"]].to_dict("index"),
                  fallback="reference new_approach select for mono/defect rows and for species without a coherence rate")
    (RES / "params.json").write_text(json.dumps(params, indent=1))
    sens = []                                                                # other ways to read the room out of MSC; not candidates
    c = coh.loc["flamingo"]
    for name, m in {"none (v only, same one-row rate)": c.coh_med * 0 + 1, "coh_med (candidate)": c.coh_med, "coh_p10": c.coh_p10,
                    "diffuse-corrected coh_med": (c.coh_med - c.diffuse_theory) / (1 - c.diffuse_theory),
                    "delta_med (minus background)": c.delta_med}.items():
        for h, s in (("dev_aviary_4", "dev_aviary_6"), ("dev_aviary_6", "dev_aviary_4")):
            p = max(int(round(v[h] / m[h] / (v[s] / m[s] / n[s]))), 0)
            sens.append(dict(msc=name, aviary=h, true=n[h], pred=p, abs_err=abs(p - n[h])))
    sens = pd.DataFrame(sens)
    sens.to_csv(RES / "dev_sensitivity.csv", index=False)
    print("\nsensitivity (flamingo stereo rows, MAE over dev_4/dev_6; reference 26.50):")
    print(sens.groupby("msc", sort=False).agg(pred=("pred", list), mae=("abs_err", "mean")).to_string())
    for var, g in d[d.species == "flamingo"].groupby("variant"):
        p = g.set_index("aviary").pred
        print(f"control dev_5 (mono, fallback) vs dev_6 (stereo), both 52: {var}: {p['dev_aviary_5']} vs {p['dev_aviary_6']} "
              f"-> |diff| {abs(p['dev_aviary_5'] - p['dev_aviary_6'])}")


if __name__ == "__main__":
    main()
