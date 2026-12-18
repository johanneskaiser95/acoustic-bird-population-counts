#!/usr/bin/env python3
"""Paired clip bootstrap of custom_8 target_legal against the baseline (WP-K-106).

custom_8 has no randomness (fixed ARIA detections, rule cleaning, deterministic
estimator), so its "seeds" are bootstrap resamples of the recordings: clips drawn
with replacement within aviary x day, one draw shared by both detection sets, and
the per-individual rate k refitted on the resampled dev aviaries every time.

feature_builder.py deduplicates clips by key (l.1949), so it cannot see a
with-replacement sample. Its formulas are applied here with clip weights
w = multiplicity (line numbers in approaches/baseline/repo/feature_builder.py):
    hours     sum w*dur / 3600                         compute_audio_hours, l.523
    CWR       sum w*conf / hours                       l.1741 (and cwr, l.1725)
    occupancy sum_pos w*dur / sum w*dur                l.1656
    bouts     build_bouts over the clip multiset       l.563, l.1745 (copies share a timestamp)
    flock     _compute_adaptive_band_features + _compute_flock_features (l.1531, l.1441) on
              fixed  the identity MAAD samples (l.1239-1240, l.1257), row i repeated w_i times (primary)
              fresh  the builder's 1500-sample redrawn on the clip multiset (secondary: the sample
                     is a hidden seed, baseline and custom_8 samples barely overlap)
    fCWR      CWR * (1 + FI * occupancy^2)             l.1511
MAAD runs once per clip on CPU; only its rows are resampled.
Estimator = devtest.FIXED via predict_eval.fit_rates/predict, the route evaltest.py
checked against the dev LOO. Eval rows are a post-hoc robustness check of the frozen method;
`seeds` checks its own freeze (tag resample). evaltest.py's eval freeze (current=*.py) now lists
this file as not frozen: it changes no frozen file, and that record is not redone after eval.

    ./resample.py segments       -> results/resample_maad.csv.gz       (MAAD per sampled flamingo clip)
    ./resample.py segments_rest  -> results/resample_maad_rest.csv.gz  (all other flamingo-aviary clips, `fresh`)
    ./resample.py identity       -> results/resample_identity.csv      (w = 1 against the stored tables)
    ./resample.py seeds          -> results/resample_seeds.csv, results/resample_predictions.csv
    ./resample.py report         -> results/resample_summary.csv
"""
from __future__ import annotations
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""              # builder falls back to the CPU STFT; the GPU is someone else's
import importlib.util, re, sys, time, zlib
from functools import lru_cache
from multiprocessing import get_context
import numpy as np, pandas as pd
from scipy.stats import binomtest

import common as C
from evaltest import PE, RECIPE, freeze


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


FB = load("feature_builder", C.BASE / "repo/feature_builder.py")
DETS = {"baseline": C.BASE / "detections", "custom_8": C.HERE / "detections_target_legal"}
FLAMINGO, NMAX, SEEDS, WORKERS = "greater flamingo", 1500, range(10), 16
MAAD, MAAD_REST = C.RES / "resample_maad.csv.gz", C.RES / "resample_maad_rest.csv.gz"
USED = ["recording_hours", "confidence_weighted_rate", "positive_audio_fraction", "bout_rate_per_hour",
        "flock_index", "flock_corrected_cwr"]


@lru_cache(None)
def gt(split):
    return FB.parse_aviary_csv(str(C.BASE / "repo" / ("ground_truth.csv" if split == "dev" else "eval_ground_truth.csv")))


@lru_cache(None)
def day_mapping(split):
    return FB.load_aviary_day_mappings(str(C.BASE / "repo" / ("aviary_config.json" if split == "dev"
                                                             else "eval_aviary_config.json")))


def order(s):
    return (s["file"], float(s["start"]), s["segment"])


class Aviary:
    """One detection CSV parsed by the builder, reduced to arrays over its clips."""

    def __init__(self, av: str, variant: str):
        split = av.split("_")[0]
        segs, dets = FB.parse_aria_inference_csv(str(DETS[variant] / f"{av}_detections.csv"),
                                                 day_mapping=day_mapping(split).get(av, {}))
        self.name, self.variant = av, variant
        self.segs = list({s["key"]: s for s in segs}.values())
        self.index = {s["key"]: i for i, s in enumerate(self.segs)}
        self.dur = np.array([s["duration"] for s in self.segs])
        segmap = {s["key"]: s for s in self.segs}
        by_sp = {}
        for d in dets:
            by_sp.setdefault(d["species_normalized"], []).append(d)
        self.rows = []
        for sp, pop in gt(split)[av].species.items():
            if sp not in FB.TARGET_SPECIES:
                continue
            m = by_sp.get(sp) or by_sp.get(FB.SPECIES_ALIASES.get(sp), [])
            if not m:
                continue
            pos = FB.build_species_positive_segments(m, segmap)
            r = dict(sp=sp, display=gt(split)[av].original_names[sp], count=pop, pos=pos,
                     pos_idx=np.array([self.index[s["key"]] for s in pos]),
                     det_idx=np.array([self.index[d["segment_key"]] for d in m]),
                     conf=np.array([d["confidence"] for d in m], dtype=np.float64))
            if sp == FLAMINGO:                       # identity samples, _build_acoustic_feature_block l.1227-1240
                r["base"] = FB._stable_u32_seed(av, sp)
                ps = sorted(pos, key=order)
                keys = {s["key"] for s in ps}
                bg = [s for s in sorted(self.segs, key=order) if s["key"] not in keys]
                r["ps_idx"] = np.array([self.index[s["key"]] for s in ps])
                r["bg_idx"] = np.array([self.index[s["key"]] for s in bg])
                r["pos_sample"] = FB._deterministic_sample([s["key"] for s in ps], NMAX, r["base"] + 2)
                r["bg_sample"] = FB._deterministic_sample([s["key"] for s in bg], NMAX, r["base"] + 3)
            self.rows.append(r)

    def weights(self, draw: dict | None) -> np.ndarray:
        if draw is None:
            return np.ones(len(self.segs), dtype=np.int64)
        return np.array([draw[s["key"]] for s in self.segs], dtype=np.int64)

    def features(self, w: np.ndarray, maad: dict, fresh: bool = False) -> list[dict]:
        total = float((w * self.dur).sum())
        hours = max(total / 3600.0, 1e-8)
        out = []
        for r in self.rows:
            assert w[r["pos_idx"]].sum() > 0, (self.name, r["sp"])   # the builder would drop the row
            cwr = float((w[r["det_idx"]] * r["conf"]).sum()) / hours
            occ = float((w[r["pos_idx"]] * self.dur[r["pos_idx"]]).sum()) / max(total, 1e-8)
            multi = [s for s, k in zip(r["pos"], w[r["pos_idx"]]) for _ in range(k)]
            f = dict(aviary=self.name, species=r["display"], ground_truth_count=r["count"], recording_hours=hours,
                     confidence_weighted_rate=cwr, positive_audio_fraction=occ,
                     bout_rate_per_hour=len(FB.build_bouts(multi, FB.DEFAULT_BOUT_GAP_SECONDS)) / hours,
                     flock_index=np.nan, flock_corrected_cwr=np.nan)
            if r["sp"] == FLAMINGO:
                f.update(self.flock(r, w, cwr, occ, maad[self.name], fresh))
            out.append(f)
        return out

    def flock(self, r, w, cwr, occ, fmap, fresh):
        """fixed: the identity samples, row i repeated w_i times. fresh: the builder's sample
        rule redrawn on the clip multiset (copies are separate entries, same seeds as l.1239-1240)."""
        if fresh:
            pick = lambda idx, s: [fmap[self.segs[i]["key"]] for i in FB._deterministic_sample(
                np.repeat(idx, w[idx]).tolist(), NMAX, r["base"] + s) if self.segs[i]["key"] in fmap]
            pos_rows, bg_rows = pick(r["ps_idx"], 2), pick(r["bg_idx"], 3)
        else:
            rep = lambda keys: [fmap[k] for k in keys if k in fmap for _ in range(w[self.index[k]])]
            pos_rows, bg_rows = rep(r["pos_sample"]), rep(r["bg_sample"])
        ad = FB._compute_adaptive_band_features(pos_rows=pos_rows, bg_rows=bg_rows, species_norm=r["sp"],
                                                wide_bands=FB.DEFAULT_SPECIES_BANDS, narrow_bands=FB.NARROW_SPECIES_BANDS)
        band = (float(ad["adaptive_band_fmin_hz"]), float(ad["adaptive_band_fmax_hz"]))
        if not np.isfinite(band[0]) or not np.isfinite(band[1]):          # l.1273
            band = FB.DEFAULT_SPECIES_BANDS[r["sp"]]
        fl = FB._compute_flock_features(pos_rows=pos_rows, bg_rows=bg_rows, selected_band=band, cwr=cwr, occupancy=occ)
        return dict(flock_index=fl["flock_index"], flock_corrected_cwr=fl["flock_corrected_cwr"])


@lru_cache(None)
def aviaries() -> dict:
    return {(av, v): Aviary(av, v) for av in C.DEV + C.EVAL for v in DETS}


def draw(av: str, seed: int) -> dict:
    """Clip multiplicities: n draws with replacement from the n clips of each day (pre-registered)."""
    a = aviaries()[(av, "baseline")]
    assert set(a.index) == set(aviaries()[(av, "custom_8")].index), av
    by_day = {}
    for s in a.segs:
        by_day.setdefault(re.search(r"rec_(d\d+)_", s["file"]).group(1), []).append(s["key"])
    out = {}
    for day, keys in sorted(by_day.items()):
        keys = sorted(keys, key=lambda k: (k[0], float(k[2]), k[1]))
        rng = np.random.default_rng([seed, zlib.crc32(f"{av}|{day}".encode())])
        out.update(zip(keys, np.bincount(rng.integers(0, len(keys), len(keys)), minlength=len(keys)).tolist()))
    return out


# ---------------------------------------------------------------- MAAD per clip (once)
EX = None


def _maad(task):
    av, seg = task
    return av, seg["key"], EX._compute_segment_features(seg, aviary_hint=av)


def segments(rest: bool = False):
    """MAAD for the identity samples; `rest` adds every other clip of the flamingo aviaries (fresh)."""
    global EX
    need, out = {}, (MAAD_REST if rest else MAAD)
    for (av, v), a in aviaries().items():
        for r in a.rows:
            if r["sp"] == FLAMINGO:
                for k in (a.index if rest else r["pos_sample"] + r["bg_sample"]):
                    need[(av, k)] = a.segs[a.index[k]]
    if rest:
        done = pd.read_csv(MAAD, dtype={"segment": str}, usecols=["aviary", "file", "segment", "start", "end"])
        for x in done.itertuples(index=False):
            need.pop((x.aviary, (x.file, x.segment, float(x.start), float(x.end))), None)
    print(f"{len(need)} clips to compute on CPU with {WORKERS} processes", flush=True)
    EX = FB.AcousticIndexExtractor(audio_roots=[str(C.DATA)], species_bands=FB.DEFAULT_SPECIES_BANDS,
                                   narrow_bands=FB.NARROW_SPECIES_BANDS, device="cpu", max_workers=1)
    tasks = [(av, {k: s[k] for k in ("file", "segment", "start", "end", "key")}) for (av, _), s in need.items()]
    rows, t0 = [], time.time()
    with get_context("fork").Pool(WORKERS) as pool:
        for i, (av, key, f) in enumerate(pool.imap_unordered(_maad, tasks, chunksize=32)):
            rows.append(dict(aviary=av, file=key[0], segment=key[1], start=key[2], end=key[3], ok=f is not None, **(f or {})))
            if i % 2000 == 0:
                print(f"  {i}/{len(tasks)}  {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).sort_values(["aviary", "file"]).to_csv(out, index=False)
    print(f"-> {out.name}: {len(rows)} rows, {sum(not r['ok'] for r in rows)} unreadable", flush=True)


@lru_cache(None)
def maad() -> dict:
    d = pd.concat([pd.read_csv(f, float_precision="round_trip", dtype={"segment": str})
                   for f in (MAAD, MAAD_REST) if f.exists()], ignore_index=True)
    feat = [c for c in d.columns if c.startswith(("maad_", "band_"))]
    out = {}
    for r in d[d.ok.astype(bool)].itertuples(index=False):
        out.setdefault(r.aviary, {})[(r.file, r.segment, float(r.start), float(r.end))] = \
            {c: float(getattr(r, c)) for c in feat}
    return out


# ---------------------------------------------------------------- estimation
def run(seed, fresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Features and predictions of one seed (None = identity, w = 1) for both variants."""
    feats, preds = [], []
    draws = {av: (None if seed is None else draw(av, seed)) for av in C.DEV + C.EVAL}
    for v in DETS:
        f = pd.DataFrame([x for av in C.DEV + C.EVAL
                          for x in aviaries()[(av, v)].features(aviaries()[(av, v)].weights(draws[av]), maad(), fresh)])
        feats.append(f.assign(variant=v))
        dev, ev = f[f.aviary.str.startswith("dev")], f[f.aviary.str.startswith("eval")]
        for a in dev.aviary.unique():                                           # evaltest.py route
            p = PE.predict(dev[dev.aviary == a], PE.fit_rates(dev[dev.aviary != a], RECIPE), RECIPE)
            preds.append(p.assign(split="dev", variant=v))
        p = PE.predict(ev.drop(columns="ground_truth_count"), PE.fit_rates(dev, RECIPE), RECIPE)
        preds.append(p.assign(split="eval", variant=v))
    truth = feats[0].set_index(["aviary", "species"]).ground_truth_count
    p = pd.concat(preds, ignore_index=True)
    p["true"] = [truth.loc[(a, s)] for a, s in zip(p.aviary_id, p.species)]
    p["abs_err"] = (p.predicted_count - p.true).abs()
    return (pd.concat(feats, ignore_index=True),
            p.assign(seed=-1 if seed is None else seed, flock_sample="fresh" if fresh else "fixed"))


def mae(p: pd.DataFrame) -> pd.DataFrame:
    keys = [k for k in ("flock_sample", "seed", "variant", "split") if k in p]
    g = lambda by: p.groupby(by).abs_err.agg(mae="mean", n_rows="size").reset_index()
    return pd.concat([g(keys + ["species"]), g(keys).assign(species="all")], ignore_index=True)


def identity():
    f, p = run(None)
    stored = {("baseline", "dev", "gpu"): C.BASE / "features/stage2_features_aria.csv",
              ("custom_8", "dev", "gpu"): C.RES / "features_target_legal.csv",
              ("baseline", "eval", "gpu"): C.BASE / "features/stage2_features_eval.csv",
              ("baseline", "eval", "cpu"): C.RES / "features_filter_legal_eval.csv",
              ("custom_8", "eval", "cpu"): C.RES / "features_target_legal_eval.csv"}
    rows = []
    for (v, split, dev_), path in stored.items():
        s = pd.read_csv(path).set_index(["aviary", "species"])
        mine = f[(f.variant == v) & f.aviary.str.startswith(split)].set_index(["aviary", "species"])
        assert set(mine.index) == set(s.index), (v, split)
        for (av, sp), r in mine.iterrows():
            for c in USED:
                if np.isnan(r[c]):
                    continue
                rows.append(dict(variant=v, split=split, stored=f"{path.name} ({dev_})", aviary=av, species=sp, column=c,
                                 mine=r[c], stored_value=s.loc[(av, sp), c], rel_dev=abs(r[c] / s.loc[(av, sp), c] - 1)))
    d = pd.DataFrame(rows)
    d.to_csv(C.RES / "resample_identity.csv", index=False)
    print("max relative deviation, identity (w = 1) vs stored feature tables\n"
          + d.pivot_table(index=["variant", "split", "stored"], columns="column", values="rel_dev", aggfunc="max")
          .to_string(float_format=lambda x: f"{x:.1e}"))

    dv, ev = pd.read_csv(C.RES / "dev.csv"), pd.read_csv(C.RES / "eval.csv")
    ref = {"baseline": dv[(dv.variant == "original") & dv.fixed], "custom_8": dv[(dv.variant == "target") & (dv.protocol == "legal") & dv.fixed]}
    refe = {"baseline": ev[(ev.variant == "filter") & (ev.protocol == "legal")], "custom_8": ev[(ev.variant == "target") & (ev.protocol == "legal")]}
    gpu = pd.read_csv(C.BASE / "results/eval_predictions.csv")
    print("\nidentity predictions vs stored (dev: results/dev.csv, eval: results/eval.csv CPU; baseline eval GPU in brackets)")
    for v in DETS:
        m = p[p.variant == v]
        a = m[m.split == "dev"].merge(ref[v], left_on=["aviary_id", "species"], right_on=["aviary", "species"])
        b = m[m.split == "eval"].merge(refe[v], on=["aviary_id", "species"], suffixes=("", "_stored"))
        g = m[m.split == "eval"].merge(gpu, on=["aviary_id", "species"], suffixes=("", "_gpu"))
        print(f"  {v:9s} dev LOO {len(a)} rows, differing {(a.predicted_count != a.pred).sum()}"
              f" | eval {len(b)} rows, differing {(b.predicted_count != b.predicted_count_stored).sum()}"
              + (f" [GPU baseline differing {(g.predicted_count != g.predicted_count_gpu).sum()}]" if v == "baseline" else ""))
        for r in a[a.predicted_count != a.pred].itertuples():
            print(f"      dev {r.aviary_id} {r.species}: {r.predicted_count} vs stored {int(r.pred)}")
    print("\nidentity MAE\n" + mae(p).pivot_table(index=["split", "species"], columns="variant", values="mae").to_string())


def seeds():
    freeze.check(C.HERE, "resample", current=["*.py"], log=True)
    modes = [False] + [True] * MAAD_REST.exists()
    out = []
    for s in [None, *SEEDS]:
        for fresh in modes[: 1 if s is None else 2]:              # identity is the same in both modes
            t0 = time.time()
            out.append(run(s, fresh)[1])
            print(f"seed {'identity' if s is None else s} {'fresh' if fresh else 'fixed'}: {time.time() - t0:.0f}s", flush=True)
    p = pd.concat(out, ignore_index=True)
    p = pd.concat([p, p[p.seed == -1].assign(flock_sample="fresh")] if len(modes) == 2 else [p], ignore_index=True)
    p.to_csv(C.RES / "resample_predictions.csv", index=False)
    mae(p).to_csv(C.RES / "resample_seeds.csv", index=False)
    (C.RES / "DONE_resample_seeds").write_text("ok\n")
    print("-> resample_seeds.csv, resample_predictions.csv")


def summary(p: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = mae(p)
    ident, m = m[m.seed == -1], m[m.seed >= 0]
    w = m.pivot_table(index=["split", "species", "seed"], columns="variant", values="mae").reset_index()
    w["delta"] = w.custom_8 - w.baseline
    rows = []
    for (split, sp), g in w.groupby(["split", "species"], sort=False):
        better, worse = int((g.delta < 0).sum()), int((g.delta > 0).sum())
        i = ident[(ident.split == split) & (ident.species == sp)].set_index("variant").mae
        rows.append(dict(split=split, species=sp, n_seeds=len(g),
                         baseline_mean=g.baseline.mean(), baseline_sd=g.baseline.std(),
                         custom_8_mean=g.custom_8.mean(), custom_8_sd=g.custom_8.std(),
                         delta_mean=g.delta.mean(), delta_sd=g.delta.std(), delta_min=g.delta.min(), delta_max=g.delta.max(),
                         better=better, tie=len(g) - better - worse, worse=worse,
                         sign_p=binomtest(better, better + worse, 0.5).pvalue if better + worse else np.nan,
                         identity_baseline=i.get("baseline"), identity_custom_8=i.get("custom_8")))
    s = pd.DataFrame(rows)
    ens = (p[p.seed >= 0].groupby(["variant", "split", "aviary_id", "species"])
           .agg(predicted_count=("predicted_count", "median"), true=("true", "first")).reset_index())
    ens["abs_err"] = (ens.predicted_count - ens.true).abs()
    e = mae(ens).pivot_table(index=["split", "species"], columns="variant", values="mae")
    return s.merge(e.rename(columns=lambda c: f"ensemble_{c}").reset_index(), on=["split", "species"]), w


def report():
    pd.set_option("display.width", 250)
    P = pd.read_csv(C.RES / "resample_predictions.csv")
    out = []
    for mode, p in P.groupby("flock_sample", sort=False):
        s, w = summary(p)
        out.append(s.assign(flock_sample=mode))
        print(f"\n==== flock sample: {mode} — paired clip bootstrap, 10 seeds (delta = custom_8 - baseline, negative = better)\n"
              + s.round(3).to_string(index=False))
        print("\nper seed MAE delta\n" + w.pivot_table(index="seed", columns=["split", "species"], values="delta").round(2).to_string())
        print("\nper seed flamingo MAE\n" + w[w.species == "Greater flamingo"]
              .pivot_table(index="seed", columns=["split"], values=["baseline", "custom_8"]).to_string())
        x = p[(p.seed >= 0) & (p.species != "Greater flamingo")].pivot_table(
            index=["seed", "split", "aviary_id", "species"], columns="variant", values="predicted_count")
        print(f"\nquelea/ibis predictions identical between variants: {(x.baseline == x.custom_8).all()} ({len(x)} rows)")
        pr = p[p.species == "Greater flamingo"].pivot_table(index=["split", "aviary_id", "variant"], columns="seed",
                                                            values="predicted_count")
        print("\nflamingo predictions per seed (-1 = identity)\n" + pr.astype(int).to_string())
        rt = p[(p.seed >= 0) & (p.split == "eval")].groupby(["seed", "variant", "species"]) \
            .rate_per_individual.first().unstack(["species", "variant"])
        print("\nk (full-dev rate) per seed\n" + rt.round(3).to_string())
    pd.concat(out).to_csv(C.RES / "resample_summary.csv", index=False)


if __name__ == "__main__":
    step = sys.argv[1]
    segments(rest=True) if step == "segments_rest" else \
        {"segments": segments, "identity": identity, "seeds": seeds, "report": report}[step]()
