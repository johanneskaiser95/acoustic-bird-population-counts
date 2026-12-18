#!/usr/bin/env python3
"""Scene against the real aviary whose clip schedule it uses: where does the composed corpus differ from the real one?

Same clips (file names), same detector and counter on both sides, so a difference is the scene's:
    detector   share of clips with ARIA flamingo confidence >= 0.3; gaps between ARIA bouts (6 s rule), KS vs real
    counter    reference flamingo CRNN (seeds 0-2, median) per clip: mean, p50, p90, p99 -- p99 is new_approach's feature
    truth      scene only: true calls per clip (mean, p99) and the counter's ratio to them
Run a scene made with real calls (generator: real) next to the generated one: scene-vs-real differences shared by both
come from the composition (bouts, synchrony), the rest from the generator.

    CUDA_VISIBLE_DEVICES=0 $PY scene/check.py demo demo_real     (ARIA first: aria-inference on <scene>/aviaries/<aviary>
                                                                  -> <scene>/aria_detections.csv)
    -> data_gen/archive/results/scene_check.csv
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, torch, yaml
from scipy.stats import ks_2samp

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[2] / "approaches/new_approach")]
import config as C                                                  # noqa: E402
import sequence as Q                                                # noqa: E402
from crnn import CRNN                                               # noqa: E402

THR = 0.3
MODELS = C.APPR / "new_approach/models"


def aria_positive(det: pd.DataFrame, files: pd.Series, name="Greater Flamingo") -> np.ndarray:
    col = "File name" if "File name" in det else "File"
    f = det[col].astype(str).str.split("/").str[-1]
    hit = set(f[(det.Species == name) & (det.Confidence >= THR)])
    return files.isin(hit).to_numpy()


def stats(label: str, t: np.ndarray, pos: np.ndarray, crnn: np.ndarray, real_gaps=None, truth=None) -> dict:
    gaps = Q.bout_gaps(t, pos)
    r = dict(source=label, clips=len(t), aria_positive_share=pos.mean(), bouts=len(gaps) + int(pos.any()),
             gap_median_s=float(np.median(gaps)) if len(gaps) else np.nan,
             crnn_mean=crnn.mean(), crnn_p50=np.percentile(crnn, 50), crnn_p90=np.percentile(crnn, 90), crnn_p99=np.percentile(crnn, 99))
    if real_gaps is not None and len(gaps) > 1:
        r["gap_ks_vs_real"] = ks_2samp(gaps, real_gaps).statistic
    if truth is not None:
        r.update(true_mean=truth.mean(), true_p99=np.percentile(truth, 99), crnn_to_true=crnn.sum() / max(truth.sum(), 1e-9))
    return r


def crnn_counts(x: torch.Tensor) -> np.ndarray:
    out = []
    for s in (0, 1, 2):
        m = CRNN().cuda(); m.load_state_dict(torch.load(MODELS / f"flamingo_seed{s}/best.pt", map_location="cuda")); m.eval()
        with torch.no_grad():
            out.append(torch.cat([m(x[i:i + 256].cuda()).cpu() for i in range(0, len(x), 256)]).numpy())
    return np.median(out, 0)


def main(scenes: list[str]) -> None:
    rows, real_done = [], False
    for name in scenes:
        root = C.WORK / "scenes" / name
        cfg = yaml.safe_load((root / "config.yaml").read_text())
        k = pd.read_parquet(root / "clips.parquet")
        av = cfg.get("aviary", f"{name}_aviary")
        if not real_done:                                           # the real aviary on exactly these clips
            ra = cfg["schedule"]["aviary"]
            det = pd.read_csv(C.BASE / "detections" / f"{ra}_detections.csv")
            c = pd.concat([pd.read_csv(MODELS / f"flamingo_seed{s}" / f"clips_{ra}.csv").set_index("file")["count"] for s in (0, 1, 2)], axis=1)
            crnn = c.median(1).reindex(k.file).to_numpy()
            pos = aria_positive(det, k.file)
            real_gaps = Q.bout_gaps(k.start_s.to_numpy(), pos)
            rows.append(stats(f"real {ra}", k.start_s.to_numpy(), pos, crnn))
            real_done = True
        x = torch.from_numpy(np.stack([sf.read(root / "aviaries" / av / d / f, dtype="float32")[0] for f, d in zip(k.file, k.day)]))
        det = pd.read_csv(root / "aria_detections.csv")
        rows.append(stats(f"scene {name} ({cfg.get('generator')})", k.start_s.to_numpy(), aria_positive(det, k.file),
                          crnn_counts(x), real_gaps, k.calls_flamingo.to_numpy()))
    r = pd.DataFrame(rows).round(3)
    r.to_csv(C.RESULTS / "scene_check.csv", index=False)
    print(r.T.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    main(ap.parse_args().scenes)
