#!/usr/bin/env python3
"""WP-A-02 step 1: how ARIA's occupancy falls with the population, and the scene rule that follows from it.

Fit on the four real dev flamingo aviaries only, -ln(1 - occupancy) = tau0 * (N / 52)^beta. eval_aviary_4 stays out of the fit: it is
the case the rule is meant to reproduce. What the texture has to deliver comes from v4: a clip with texture is ARIA-positive with
probability h, a clip without one with probability c(N), so texture presence = (occupancy - c) / (h - c).

    $PY synthetic/occupancy.py     -> synthetic/results/occupancy_n.csv, data_gen/archive/scene/configs/occupancy_rule.json
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import config as C, s2_aviary as S2  # noqa: E402

RULE = C.ROOT / "data_gen/archive/scene/configs/occupancy_rule.json"
V4 = C.ROOT / "data/data_gen/challenge_v4/dev"
V4_SCENES = C.ROOT / "data/data_gen/scenes"


def real() -> pd.DataFrame:
    f, rows = S2.baseline_features(), []
    for av, n in (C.DEV["flamingo"] | C.EVAL["flamingo"]).items():
        b = f.loc[(av, C.SPECIES["flamingo"])]
        cr = pd.concat([pd.read_csv(C.MODELS / f"flamingo_seed{s}" / f"clips_{av}.csv").set_index("file")["count"] for s in C.SEEDS], axis=1).median(axis=1)
        pos = pd.read_parquet(C.SHARED / "clips_aria" / "flamingo" / f"{av}.parquet").set_index("file").positive.groupby(level=0).any()
        pos = pos.reindex(cr.index).fillna(False).astype(bool)
        rows.append(dict(aviary=av, split=av.split("_")[0], n=n, occupancy=float(b.positive_audio_fraction), flock_index=float(b.flock_index),
                         share_positive_empty=float((pos & (cr < 0.3)).mean()), share_positive_calls=float((pos & (cr >= 0.3)).mean())))
    return pd.DataFrame(rows)


def v4_hit_rates() -> pd.DataFrame:
    rows = []
    for det in sorted(V4.glob("detections/*_detections.csv")):
        av = det.name.replace("_detections.csv", "")
        d = pd.read_csv(det)
        c = pd.read_parquet(V4_SCENES / f"challenge_v4_{av}" / "clips.parquet")
        pos, tex = c.file.isin(set(d[d.Species == "Greater Flamingo"].File)), c.texture > 0
        rows.append(dict(n=int(av.split("_N")[1]), h=float(pos[tex].mean()), c=float(pos[~tex].mean())))
    return pd.DataFrame(rows).sort_values("n")


def main() -> None:
    t = real()
    dev = t[t.split == "dev"]
    beta, log_tau = np.polyfit(np.log(dev.n / 52), np.log(-np.log(1 - dev.occupancy)), 1)
    t["fit"] = 1 - np.exp(-np.exp(log_tau) * (t.n / 52) ** beta)
    hit = v4_hit_rates()
    (HERE / "results").mkdir(exist_ok=True)
    t.round(4).to_csv(HERE / "results/occupancy_n.csv", index=False)
    RULE.write_text(json.dumps(dict(
        why="WP-A-02: texture presence so that ARIA's occupancy at activity 1 follows the real dev aviaries; written by approaches/ablation/synthetic/occupancy.py",
        tau0=round(float(np.exp(log_tau)), 4), beta=round(float(beta), 4), h=round(float(hit.h.mean()), 4),
        c_n=hit.n.tolist(), c=hit.c.round(4).tolist()), indent=1))
    print(t.round(3).to_string(index=False)); print(RULE.read_text())


if __name__ == "__main__":
    main()
