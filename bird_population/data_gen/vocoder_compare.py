#!/usr/bin/env python3
"""WP-V-04/05: what the vocoder changes, and whether the paper's statements survive it (rules in workpackages, WP-V-05).

    $PY vocoder_compare.py      (after detect.py score, metrics.py)  -> results/vocoder_effect.csv, results/vocoder_compare.csv
    $PY vocoder_compare.py --dir results/wp_f/WP-F-01 --vocoders vocos vocos2 bigvganft     the same on that folder's tables

vocoder_effect.csv: per vocoder, version group (copy = real calls; multi/full x g) and detector, the detection-rate change against
Griffin-Lim 64 on the same spectrograms (per call averaged over seeds, paired bootstrap over calls), plus FD / JS / diversity.
vocoder_compare.csv: full - multi under each vocoder at g = 2 and g = 1, as compare.py does for Griffin-Lim.
gl64 = the original versions (re-rendering their spectrograms reproduces them exactly, WP-V-01).
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import config as C
import compare as K

VOC = ("gl256", "bigvgan0", "vocos", "bigvganft")


def as_vocoder(d: pd.DataFrame, voc: str) -> pd.DataFrame:
    """rows of one vocoder with the plain version names ('multi_s0_g2', 'copy_gl'); gl64 = the original rows"""
    if voc == "gl64":
        return d[~d.version.str.contains("+", regex=False)]
    x = d[d.version.str.endswith("+" + voc)].copy()
    x["version"] = x.version.str.replace("+" + voc, "", regex=False).replace({"copy": "copy_gl"})
    return x


def effect(det: pd.DataFrame, met: pd.DataFrame, vocoders=VOC) -> pd.DataFrame:
    rng, rows = np.random.default_rng(0), []
    groups = {"copy": r"^copy_gl$"} | {f"{a}_{g}": rf"^{a}_s\d_{g}$" for a in ("multi", "full") for g in ("g2", "g1")}
    base_d = as_vocoder(det, "gl64")
    for voc in vocoders:
        vd = as_vocoder(det, voc)
        for grp, pat in groups.items():
            for (dt, cond), b in base_d[base_d.version.str.match(pat)].groupby(["detector", "cond"]):
                v = vd[vd.version.str.match(pat) & (vd.detector == dt) & (vd.cond == cond)]
                if v.empty:
                    continue
                keep = sorted(set(v.version))                                  # the seeds this vocoder rendered
                bm = b[b.version.isin(keep)].groupby("name").det.mean(); vm = v.groupby("name").det.mean()
                both = bm.index.intersection(vm.index)
                m, lo, hi = K.boot((vm[both] - bm[both]).to_numpy(float), rng)
                rows.append(dict(vocoder=voc, group=grp, detector=dt, cond=cond, seeds=len(keep), n=len(both),
                                 gl64=float(bm[both].mean()), vocoder_rate=float(vm[both].mean()), delta=m, lo=lo, hi=hi,
                                 verdict=K.verdict(lo, hi, -1)))
    r = pd.DataFrame(rows)
    # FD, JS, diversity from metrics.csv (XC), per group: mean over seeds
    mm = met[met.source == "xc"].copy()
    mm["voc"] = np.where(mm.version.str.contains("+", regex=False), mm.version.str.split("+").str[1], "gl64")
    mm["base"] = mm.version.str.split("+").str[0].replace({"copy": "copy_gl"})
    mm["group"] = mm.base.str.replace(r"_s\d_", "_", regex=True).replace({"copy_gl": "copy"})
    q = mm.groupby(["voc", "group"])[["fd", "diversity", "post_js"]].mean().reset_index()
    return r, q


def robustness(det: pd.DataFrame, vocoders=VOC) -> pd.DataFrame:
    out = []
    for voc in ("gl64", *vocoders):
        d = as_vocoder(det, voc)
        for g in ("g2", "g1"):
            r = K.deltas(d[d.cond == "aviary"], ["detector", "source", "species"], ["det"], g)
            if not r.empty:
                out.append(r[r.arm == "full"].assign(vocoder=voc, g=g))
    return pd.concat(out, ignore_index=True)


def main(d: Path = C.RESULTS, vocoders=VOC) -> None:
    det = pd.read_csv(d / "detector_clips.csv.gz")
    met = pd.read_csv(d / "metrics.csv")
    eff, qual = effect(det, met, vocoders)
    eff.round(4).to_csv(d / "vocoder_effect.csv", index=False)
    qual.round(4).to_csv(d / "vocoder_quality.csv", index=False)
    rob = robustness(det, vocoders)
    rob.round(4).to_csv(d / "vocoder_compare.csv", index=False)
    a = eff.query("cond == 'aviary'").pivot_table(index=["vocoder", "group"], columns="detector", values="delta").round(3)
    print("detection change vs gl64 (aviary):\n", a.to_string())
    s = rob.query("source == 'xc'").groupby(["vocoder", "g", "detector"]).delta.mean().unstack().round(3)
    print("full - multi, mean over species (XC, aviary):\n", s.to_string())
    print(rob.query("source == 'xc'").groupby(["vocoder", "g"]).verdict.value_counts().unstack().fillna(0).astype(int).to_string())
    print(qual.pivot_table(index="group", columns="voc", values="fd").round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=C.RESULTS)
    ap.add_argument("--vocoders", nargs="+", default=list(VOC))
    a = ap.parse_args()
    main(a.dir, tuple(a.vocoders))
