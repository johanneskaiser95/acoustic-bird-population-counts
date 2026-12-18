#!/usr/bin/env python3
"""Apply both stages to real aviaries: no calibration on dev, dev is a pure test.

    ./count.py --species hadada [--run DIR] [--boot 200] -> DIR/counts_dev.csv (dev aviaries, WP-501)
    ./count.py --species hadada --per-day             -> counts_day.csv (days with < 20 calls excluded, WP-502)
    ./count.py --species hadada --sensitivity         -> sensitivity.csv (min_conf x k x max_calls, WP-504)
    ./count.py --species hadada --split eval          -> results/hadada/counts_eval.csv, only after
                                                         ./freeze.py --species hadada --method <m> (WP-003)
    ./count.py --species hadada --dry-run 0.1 0.3 0.5 -> results/yield.csv (isolated calls only, WP-204)

Clips with an ARIA detection of the target or an alias (conf >= --min-conf) -> call
segmentation (band energy > median + k*MAD, 0.08 s..win_s; band, k, gap per species in SEG)
-> only *isolated* calls (no other event within +-pad_s), because a window
with two voices has no single identity -> up to --max-calls, spread evenly over
days -> encoder -> every counter in cluster.json + the set counters (sets.py, train.py).
The encoder saw uncut windows in training; these are cut (pad_s), like the synthetic
sets its counters were calibrated on (README, Risiken).
"""
from __future__ import annotations
import argparse, json, re, zlib
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd, soundfile as sf
from scipy.signal import resample_poly
import config as C
import freeze

APPR = C.HERE.parents[1]
EVAL = {"flamingo": ["eval_aviary_4", "eval_aviary_8"], "hadada": ["eval_aviary_6", "eval_aviary_7"],
        "quelea": ["eval_aviary_1", "eval_aviary_2"]}                               # hosts only, never the counts
# WP-202 (results/segmenter_grid.csv): synthetic labels (labels.py), clean + hard backgrounds pooled,
# because the clean list was itself picked by this segmenter (no event at k = 3). Rule: max F1 at
# precision >= 0.8, hit = IoU >= 0.3 with any label. flamingo: core band, k 2, gap 50 ms (P 0.84,
# R 0.59; old k 3: P 0.86, R 0.48). hadada: nothing reaches P 0.8 pooled -> most precise setting
# (within 0.01, then F1): band 2 (0.5-4 kHz), k 3, gap 200 ms (P 0.75, R 0.16; old core band: P 0.65,
# R 0.15); XC hadada calls put 91 % of their energy below 4 kHz, 5 % in the 4-10 kHz core band.
# quelea: no labels, unchanged. gap = off frames (5 ms hop) bridged inside one event.
# WP-203 (results/isolation_purity.csv): purity (event on one target call, nothing else in the
# window) of the 1.5 s windows 0.32 flamingo / 0.19 hadada, mostly because the event itself sits on
# two overlapping calls (38-42 % of windows) or on a non-target (15-29 %); a window cannot fix that.
# It can fix the neighbour inside the window (32-35 % of windows on a target call) -> pad_s: window
# = event +- 0.1 s, zero-padded to win_s, isolation judged on that span (purity 0.52 / 0.26, 2.3x /
# 1.4x the windows). Encoder inputs need the same cut: synth.trim (WP-205).
SEG = {"flamingo": dict(band=0, k=2.0, gap_ms=50, pad_s=0.1), "hadada": dict(band=1, k=3.0, gap_ms=200, pad_s=0.1),
       "quelea": dict(band=0, k=3.0, gap_ms=50, pad_s=None)}


def detections(aviary: str) -> pd.DataFrame:
    for d in ("detections", "detections_eval"):
        p = APPR / "baseline" / d / f"{aviary}_detections.csv"
        if p.exists():
            return pd.read_csv(p)
    raise FileNotFoundError(aviary)


def band_energy(x: np.ndarray, band: tuple[int, int]) -> np.ndarray:
    """Smoothed band energy in dB per HOP frame (5 ms)."""
    f = np.fft.rfftfreq(C.N_FFT, 1 / C.SR)
    sel = (f >= band[0]) & (f <= band[1])
    fr = np.lib.stride_tricks.sliding_window_view(x, C.N_FFT)[::C.HOP] * np.hanning(C.N_FFT)
    e = 10 * np.log10((np.abs(np.fft.rfft(fr, axis=1))[:, sel] ** 2).sum(1) + 1e-12)
    return np.convolve(np.pad(e, 2, mode="edge"), np.ones(5) / 5, "valid")          # zero-pad in dB: level-dependent edge events


def events(x: np.ndarray, band: tuple[int, int], k: float, gap_ms: float = 50) -> list[tuple[int, int]]:
    e = band_energy(x, band)
    on = e > np.median(e) + k * np.median(np.abs(e - np.median(e))) * 1.4826
    edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    ev = []
    for s, t in zip(edges[::2], edges[1::2]):                                        # merge < gap_ms of off frames:
        if ev and (s - ev[-1][1]) * C.HOP < gap_ms * C.SR / 1000:                    # one call, fragmented
            ev[-1][1] = t
        else:
            ev.append([s, t])
    return [(s * C.HOP, t * C.HOP + C.N_FFT) for s, t in ev]


def read_clip(path) -> np.ndarray | None:
    try:
        x, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception:                                                                 # eval_4 has one unreadable file
        return None
    x = x[:int(2.75 * sr)].mean(1)                                                    # physical length is 2.75 s
    return x if sr == C.SR else resample_poly(x, C.SR, sr).astype(np.float32)


def isolated(x: np.ndarray, band, win: int, k: float, gap_ms: float = 50,
             pad_s: float | None = None) -> list[tuple[int, int, int, int]]:
    """(a, b, s, t): event (s, t) and the span [a, b) no other event may touch -- win samples
    around the event (pad_s None) or the event +- pad_s (WP-203)."""
    ev = [(s, t) for s, t in events(x, band, k, gap_ms) if 0.08 * C.SR <= t - s <= win]
    out = []
    for i, (s, t) in enumerate(ev):
        if pad_s is None:
            a = int(np.clip((s + t) // 2 - win // 2, 0, len(x) - win))              # shift, don't drop, at edges
            b = a + win
        else:
            a, b = max(0, s - int(pad_s * C.SR)), min(len(x), t + int(pad_s * C.SR))
        if not any(u < b and v > a for j, (u, v) in enumerate(ev) if j != i):
            out.append((a, b, s, t))
    return out


def cut(x: np.ndarray, a: int, b: int, win: int) -> np.ndarray:
    """Span -> win samples: centred and zero-padded, or centre-cropped."""
    y = x[a:b]
    if len(y) >= win:
        return y[(len(y) - win) // 2:][:win]
    out = np.zeros(win, np.float32)
    o = (win - len(y)) // 2
    out[o:o + len(y)] = y
    return out


def isolated_calls(path, band, win: int, k: float, rng, gap_ms: float = 50, pad_s: float | None = None) -> list[np.ndarray]:
    x = read_clip(path)
    return [] if x is None else [cut(x, a, b, win) for a, b, _, _ in isolated(x, band, win, k, gap_ms, pad_s)]


def seg_args(species: str, k: float | None = None) -> tuple[tuple[int, int], float, float, float | None]:
    s = SEG[species]
    return C.SPECIES[species]["bands"][s["band"]], s["k"] if k is None else k, s["gap_ms"], s["pad_s"]


def target_files(aviary: str, sp: dict, min_conf: float) -> pd.DataFrame:
    """File -> max confidence over the target label and its aria_like aliases (WP-104)."""
    det = detections(aviary)
    det = det[det.Species.isin([sp["aria"], *sp.get("aria_like", ())]) & (det.Confidence >= min_conf)]
    return det.groupby("File").Confidence.max().reset_index()


def collect(aviary: str, sp: dict, a, rng, per_day: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Isolated calls of one aviary, spread evenly over days (max_calls // days each, or per_day) -> (calls, day)."""
    band, k, gap, pad = seg_args(a.species, a.k)
    by_day = defaultdict(list)
    for f in target_files(aviary, sp, a.min_conf).File:
        by_day[re.match(r"rec_(d\d+)_", f).group(1)].append(f)
    paths = {p.name: p for p in (C.CORPUS / aviary).glob("chunk_*/*.wav")}
    win, per_day = int(sp["win_s"] * C.SR), per_day or a.max_calls // max(1, len(by_day))
    calls, days = [], []
    for day, files in sorted(by_day.items()):
        got = []
        for f in rng.permutation(files):
            if f in paths:
                got += isolated_calls(paths[f], band, win, k, rng, gap, pad)
            if len(got) >= per_day:
                break
        calls += got[:per_day]
        days += [day] * len(got[:per_day])
        print(f"  {aviary} {day}: {len(files)} detected clips -> {len(got[:per_day])} isolated calls", flush=True)
    return (np.stack(calls) if calls else np.zeros((0, win), np.float32)), np.array(days)


def _n_isolated(job) -> int:
    path, band, win, k, gap, pad = job
    x = read_clip(path)
    return -1 if x is None else len(isolated(x, band, win, k, gap, pad))


def dry_run(a) -> pd.DataFrame:
    """WP-204: collect() without cap and encoder -> isolated calls per aviary x day x min_conf.
    Counting calls on eval is data preparation; nothing here estimates a population."""
    from concurrent.futures import ProcessPoolExecutor
    sp, confs = C.SPECIES[a.species], sorted(a.dry_run or [a.min_conf])
    band, k, gap, pad = seg_args(a.species, a.k)
    win, rows = int(sp["win_s"] * C.SR), []
    for av in a.aviaries or [*sp["dev"], *EVAL[a.species]]:
        det = target_files(av, sp, confs[0])
        full = detections(av)
        det["exact"] = det.File.map(full[full.Species == sp["aria"]].groupby("File").Confidence.max()).fillna(0)
        paths = {p.name: p for p in (C.CORPUS / av).glob("chunk_*/*.wav")}
        det = det[det.File.isin(paths)].copy()
        with ProcessPoolExecutor(16) as ex:
            det["n"] = list(ex.map(_n_isolated, [(paths[f], band, win, k, gap, pad) for f in det.File], chunksize=32))
        det["day"] = det.File.str.extract(r"rec_(d\d+)_")[0]
        for c in confs:
            d = det[det.Confidence >= c]
            for day, g in d.groupby("day"):
                rows.append(dict(species=a.species, aviary=av, split=av.split("_")[0], day=day, min_conf=c,
                                 detected_clips=len(g), detected_exact=int((g.exact >= c).sum()), unreadable=int((g.n < 0).sum()),
                                 isolated_calls=int(g.n.clip(lower=0).sum())))
        print(av, {c: int(det[det.Confidence >= c].n.clip(lower=0).sum()) for c in confs}, flush=True)
    t = pd.DataFrame(rows)
    t["calls_per_clip"] = (t.isolated_calls / t.detected_clips).round(3)
    t["band"], t["k"], t["gap_ms"], t["pad_s"] = str(band), k, gap, pad
    out = C.RESULTS / "yield.csv"
    if out.exists():
        old = pd.read_csv(out)
        t = pd.concat([old[~((old.species == a.species) & old.aviary.isin(t.aviary))], t])
    t.to_csv(out, index=False)
    return t


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", required=True, choices=list(C.SPECIES))
    ap.add_argument("--split", choices=["dev", "eval"], default="dev", help="eval needs a valid freeze.py record")
    ap.add_argument("--aviaries", nargs="*", help="subset; any eval_* aviary also needs the freeze")
    ap.add_argument("--min-conf", type=float, default=0.3)
    ap.add_argument("--k", type=float, help="event threshold in robust SDs above the clip median (default SEG)")
    ap.add_argument("--max-calls", type=int, default=512, help="same cap as in the synthetic sets")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", nargs="*", type=float, metavar="MIN_CONF",
                    help="only collect(), uncapped, dev + eval, per min_conf -> results/yield.csv (no freeze needed)")
    ap.add_argument("--run", help="dev only: folder with encoder.pt, cluster.json, counter*.pt (default results/<species>)")
    ap.add_argument("--boot", type=int, default=0, help="bootstrap resamples over calls -> lo95/hi95 (WP-501)")
    ap.add_argument("--per-day", action="store_true", help="dev only: one count per aviary x day (WP-502)")
    ap.add_argument("--min-day-calls", type=int, default=20, help="per-day: fewer calls -> day excluded (WP-502)")
    ap.add_argument("--sensitivity", action="store_true",
                    help="dev only: grid min_conf x k x max_calls -> <run>/sensitivity.csv (WP-504)")
    return ap


def methods(run: Path) -> dict:
    """cluster.json entries (fn + fitted param, sets.py calibrate) and the set counters of the run."""
    import cluster, sets
    fitted = json.load(open(run / "cluster.json"))
    est = {k: (lambda f, p: lambda e: float(f(e, p)))(cluster.METHODS[v.get("fn", k)][0], v["param"]) for k, v in fitted.items()}
    return {**est, **sets.counters(run)}


def count_rows(e: np.ndarray, est: dict, rng, boot: int, base: dict) -> list[dict]:
    rows = []
    for name, f in est.items():
        v = f(e)
        r = dict(base, n_calls=len(e), method=name, estimate=round(v, 2), lo95=np.nan, hi95=np.nan)
        if boot and len(e) > 1:
            b = [f(e[rng.integers(0, len(e), len(e))]) for _ in range(boot)]            # duplicates = co-located points
            r.update(lo95=round(float(np.percentile(b, 2.5)), 2), hi95=round(float(np.percentile(b, 97.5)), 2),
                     boot_median=round(float(np.median(b)), 2))
        rows.append(r)
    return rows


def sensitivity(a, sp, run, est, enc):
    """WP-504: dev only; the eval parameters stay the count.py defaults whatever this shows."""
    from train import embed
    rows = []
    for mc in (0.1, 0.3, 0.5):
        for k in (2.0, 3.0, 4.0):
            for cap in (128, 512):
                b = argparse.Namespace(**{**vars(a), "min_conf": mc, "k": k, "max_calls": cap})
                for av in sp["dev"]:
                    x, _ = collect(av, sp, b, np.random.default_rng(a.seed))
                    e = embed(enc, x)
                    rows += count_rows(e, est, None, 0, dict(aviary=av, truth=sp["dev"][av], min_conf=mc, k=k, max_calls=cap))
    t = pd.DataFrame(rows).assign(label=LABEL)
    t.to_csv(run / "sensitivity.csv", index=False)
    return t


LABEL = "explorativ (Tor 1 grenzwertig)"


def main():
    a = parser().parse_args()
    if a.dry_run is not None:
        with pd.option_context("display.width", 200, "display.max_rows", 500):
            return print(dry_run(a))
    sp = C.SPECIES[a.species]
    split = "eval" if a.split == "eval" or any(v.startswith("eval_") for v in a.aviaries or []) else "dev"
    method = None
    if split == "eval":                                                               # before anything eval is read
        if a.run or a.per_day or a.sensitivity:
            raise SystemExit("--split eval refused: --run/--per-day/--sensitivity are dev-only")
        try:
            rec = freeze.check_species(a.species, {k: getattr(a, k) for k in freeze.COUNT_ARGS}, C.HERE, log=True)
            method = rec["meta"]["method"]
        except freeze.Unfrozen as e:
            raise SystemExit(f"--split eval refused: {e}")
    run = Path(a.run) if a.run else C.RESULTS / a.species
    truth = dict(sp["dev"])
    if split == "eval":
        ev = pd.read_csv(APPR / "baseline/repo/eval_ground_truth.csv")
        ev = ev[ev.common_name.str.lower() == sp["common"].lower()].set_index("aviary_id")["count"].to_dict()
        truth.update(ev)
    aviaries = a.aviaries or list(EVAL[a.species] if split == "eval" else sp["dev"])
    from train import embed, load_encoder                                             # dry-run needs neither
    enc, est = load_encoder(a.species, run / "encoder.pt"), methods(run)
    if method:                                                                        # eval: the pre-registered
        est = {method: est[method]}                                                   # counter only, no post-hoc pick
    if a.sensitivity:
        with pd.option_context("display.width", 200, "display.max_rows", 500):
            return print(sensitivity(a, sp, run, est, enc))
    rng, rows = np.random.default_rng(a.seed), []
    for av in aviaries:
        x, day = collect(av, sp, a, rng, a.max_calls if a.per_day else None)
        e = embed(enc, x)
        np.savez(run / f"real_emb_{av}{'_perday' if a.per_day else ''}.npz", emb=e, day=day)
        base = dict(aviary=av, truth=truth.get(av, np.nan), label=LABEL)
        if a.per_day:
            for d in sorted(set(day)):
                sel = day == d
                if sel.sum() < a.min_day_calls:
                    rows.append(dict(base, day=d, n_calls=int(sel.sum()), method="excluded", estimate=np.nan))
                    continue
                rows += count_rows(e[sel], est, np.random.default_rng([a.seed, zlib.crc32(f"{av}{d}".encode())]), a.boot,
                                   dict(base, day=d))
        else:
            rows += count_rows(e, est, np.random.default_rng([a.seed, zlib.crc32(av.encode())]), a.boot, base)
        print(av, truth.get(av), {r["method"]: r["estimate"] for r in rows if r["aviary"] == av and "day" not in r}, flush=True)
    name = "counts_eval.csv" if split == "eval" else "counts_day.csv" if a.per_day else "counts_dev.csv"
    pd.DataFrame(rows).to_csv(run / name, index=False)
    print(f"-> {run / name}")


if __name__ == "__main__":
    main()
