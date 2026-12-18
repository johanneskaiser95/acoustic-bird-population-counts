"""Call pools and synthetic aviary sets with known individuals.

Two channel regimes, and the difference between them is the point:
- encoder training: a fresh random channel per *call*, so that "same recording"
  can no longer be read off the microphone/room colour;
- counter training: one channel per *set* for all individuals, like one
  recorder in one aviary. Otherwise synthetic individuals would be separable
  by their source recording alone, and the real aviary (one microphone) not.
Calls per individual are drawn independently of N: the number of calls must
not tell the counter how many birds there are (the activity confound of the
mean-based estimators, memory note when-the-tail-beats-the-mean).

Train/val split by recordist (WP-103): one bird recorded twice by the same
person on the same day would otherwise sit on both sides and flatter the val
EER, the go/no-go number. Backgrounds (WP-104) only from aviaries without the
target: ARIA non-detection alone let flamingos through (alias labels, CRNN).

    $PY synth.py stats | split | background   -> results/{pool_stats,split_recordist,background_check}.csv
"""
from __future__ import annotations
import re, sys, unicodedata, zlib
from functools import lru_cache
from dataclasses import dataclass
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
from scipy.signal import fftconvolve
import config as C


@lru_cache(maxsize=None)                                                             # pools fit in RAM (flamingo ~1 GB)
def load(path) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    assert sr == C.SR, (path, sr)
    return x.mean(1)


def fit(x: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    if len(x) >= n:
        o = rng.integers(0, len(x) - n + 1)
        return x[o:o + n]
    out = np.zeros(n, np.float32)
    o = rng.integers(0, n - len(x) + 1)
    out[o:o + len(x)] = x
    return out


def random_channel(rng: np.random.Generator) -> dict:
    return dict(tilt_db=rng.uniform(-12, 12), notch=rng.uniform(0, 1) < 0.3, notch_hz=rng.uniform(300, 8000),
                rt60=rng.uniform(0.0, 0.6), snr_db=rng.uniform(0, 25))


def apply_channel(x: np.ndarray, ch: dict, bg: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / C.SR)
    g = 10 ** (ch["tilt_db"] * np.log2(np.maximum(f, 100) / 1000) / 6 / 20)          # dB per octave around 1 kHz
    if ch["notch"]:
        g = g * (1 - 0.9 * np.exp(-0.5 * ((f - ch["notch_hz"]) / 150) ** 2))
    y = np.fft.irfft(X * g, len(x)).astype(np.float32)
    if ch["rt60"] > 0.02:
        n = int(ch["rt60"] * C.SR)
        ir = rng.standard_normal(n).astype(np.float32) * np.exp(-6.9 * np.arange(n) / n).astype(np.float32)
        ir[0] = 1.0
        y = fftconvolve(y, ir / np.abs(ir).sum() * 4)[:len(x)].astype(np.float32)
    ps, pb = np.mean(y ** 2) + 1e-12, np.mean(bg ** 2) + 1e-12
    y = y + bg * np.sqrt(ps / pb / 10 ** (ch["snr_db"] / 10))
    return (y / (np.abs(y).max() + 1e-6) * 0.5).astype(np.float32)


def _norm(s) -> str:                                                                 # "Clément" == "Clement"
    s = unicodedata.normalize("NFKD", str(s))
    return re.sub(r"\s+", " ", "".join(c for c in s if not unicodedata.combining(c))).strip().casefold()


def recordings(pool: str) -> pd.DataFrame:
    """recording -> recordist, session (recordist|date|place) from raw/<species>/metadata.csv."""
    d = C.DATA / pool
    p = d.parents[1] / "raw" / d.name / "metadata.csv"
    if not p.exists():
        return pd.DataFrame(columns=["recordist", "session"], dtype=str)
    m = pd.read_csv(p)
    m.index = m.file.map(lambda f: Path(f).stem)                                     # = snippets.csv recording
    who = m.recordist.map(_norm)
    return pd.DataFrame({"recordist": who, "session": who + "|" + m.date.astype(str) + "|" + m.place.map(_norm)})


def val_recordists(n: pd.Series, val_frac: float) -> set:
    """n: pseudo-individuals per recordist. Recordists in crc32 order, first fit up to val_frac of
    them. A plain hash left hadada val at 15; anyone above a quarter of the quota stays in train,
    so that no single microphone makes up the val EER (hadada: 13 val recordists instead of 6)."""
    quota, val, tot = round(val_frac * n.sum()), set(), 0
    for r in sorted(n.index, key=lambda r: (zlib.crc32(r.encode()), r)):
        if n[r] <= max(1, quota / 4) and tot + n[r] <= quota:
            val.add(r); tot += n[r]
    return val


def is_val(n: pd.Series, who: pd.Series, val_frac: float, split_by: str) -> np.ndarray:
    """n: calls per recording, who: its recordist. Never split by snippet."""
    if split_by == "recording":                                                       # stable hash
        return np.array([zlib.crc32(r.encode()) % 1000 < val_frac * 1000 for r in n.index])
    assert split_by == "recordist", split_by
    return who.isin(val_recordists(who.value_counts(), val_frac)).to_numpy()


BG_CHECK = C.RESULTS / "background_check.csv"


@dataclass
class Pool:
    calls: dict[str, list[str]]           # pseudo-individual -> snippet paths
    backgrounds: list[str]

    @classmethod
    def build(cls, species: str, split: str = "train", val_frac: float = 0.15, split_by: str | None = None,
              merge_sessions: bool = False, backgrounds: str | None = None) -> "Pool":
        """split_by 'recordist' | 'recording' (default C.SPLIT_BY). merge_sessions: one pseudo-individual
        per recordist, day and place -- meant for train; val stays per recording so EERs stay comparable.
        backgrounds 'checked' | 'legacy' (ARIA species_present only; default C.BACKGROUNDS)."""
        sp = C.SPECIES[species]
        root = C.DATA / sp["pool"].split("/")[0]
        df = pd.read_csv(C.DATA / sp["pool"] / "snippets.csv")
        df["path"] = [str(root / p) for p in df.path]
        n = df.groupby("recording").size()
        n = n[n >= C.MIN_CALLS_PER_IND]
        own = pd.Series(n.index, index=n.index)
        meta = recordings(sp["pool"]).reindex(n.index)
        v = is_val(n, meta.recordist.fillna(own), val_frac, split_by or C.SPLIT_BY)   # no metadata: own recordist
        ind = own[v if split == "val" else ~v]
        if merge_sessions:
            ses = meta.session.reindex(ind.index).fillna(ind)
            ind = ses.map(ind.groupby(ses).min())                                     # -> first recording of session
        df = df[df.recording.isin(ind.index)]
        calls = df.groupby(df.recording.map(ind)).path.apply(list).to_dict()
        bg = pd.read_csv(C.DATA / "synthetic_dev/background/background.csv")
        bg = bg[~bg.species_present.fillna("").str.contains(sp["common"].lower())]  # no target in background
        if (backgrounds or C.BACKGROUNDS) == "checked":
            chk = pd.read_csv(BG_CHECK) if BG_CHECK.exists() else pd.DataFrame(columns=["species", "path", "keep"])
            chk = chk[chk.species == species].set_index("path").keep
            unknown = ~bg.path.isin(chk.index)
            if unknown.any():
                print(f"warning: {unknown.sum()} backgrounds not in {BG_CHECK.name}, only species_present "
                      f"filters them (run ./synth.py background)", flush=True)
            bg = bg[unknown | bg.path.isin(chk.index[chk.to_numpy(bool)])]
        return cls(calls, [str(C.DATA / "synthetic_dev" / p) for p in bg.path])

    def background(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return fit(load(self.backgrounds[rng.integers(len(self.backgrounds))]), n, rng)


def trim(y: np.ndarray, dry: np.ndarray, pad_s: float | None) -> np.ndarray:
    """WP-205: real windows are the event +-pad_s and zero elsewhere (count.SEG). Without the same
    cut the background around the call tells synthetic from real (hadada duration 0.93 vs 0.44 s,
    descriptor AUC 0.96). Off by default: an encoder trained without it must see what it saw."""
    nz = np.flatnonzero(dry)
    if pad_s is None or not len(nz):
        return y
    p, out = int(pad_s * C.SR), np.zeros_like(y)
    a, b = max(0, nz[0] - p), nz[-1] + 1 + p
    out[a:b] = y[a:b]
    return out


def encoder_batch(pool: Pool, ids: list[str], P: int, K: int, n: int, rng: np.random.Generator,
                  trim_s: float | None = None):
    """P pseudo-individuals x K calls, independent random channel per call."""
    who = rng.choice(len(ids), P, replace=False)
    wav, y = [], []
    for i in who:
        paths = pool.calls[ids[i]]
        for p in rng.choice(paths, K, replace=len(paths) < K):
            dry = fit(load(p), n, rng)
            wav.append(trim(apply_channel(dry, random_channel(rng), pool.background(n, rng), rng), dry, trim_s))
            y.append(int(i))
    return np.stack(wav), np.array(y)


def draw_calls(pool: Pool, n_ind: int, rng: np.random.Generator, med: float | None = None) -> list[tuple[str, str]]:
    """(individual, snippet) pairs: n_ind individuals, calls ~ lognormal around a per-set median drawn
    independently of n_ind, capped by the snippets the individual has, drawn WITHOUT replacement
    (WP-401: with replacement, individuals with 3-5 snippets got exact duplicates, which cluster
    trivially and flatter every counter; real isolated calls are all distinct)."""
    ids = list(pool.calls)
    who = rng.choice(len(ids), min(n_ind, len(ids)), replace=False)
    med = rng.uniform(1, 20) if med is None else med
    k = np.maximum(1, rng.lognormal(np.log(med), 0.8, len(who)).round().astype(int))
    return [(ids[i], p) for i, ki in zip(who, k)
            for p in rng.choice(pool.calls[ids[i]], min(ki, len(pool.calls[ids[i]])), replace=False)]


def aviary_set(pool: Pool, n_ind: int, n: int, rng: np.random.Generator, max_calls: int = 512,
               trim_s: float | None = None):
    """One synthetic aviary: n_ind individuals, one shared channel, activity decoupled from n_ind.

    Calls per individual: draw_calls. The set is then cut to max_calls uniformly over
    calls, which, as in a real aviary, can leave rarely calling individuals unheard.
    """
    items = draw_calls(pool, n_ind, rng)
    if len(items) > max_calls:
        items = [items[j] for j in rng.choice(len(items), max_calls, replace=False)]
    ch = random_channel(rng)
    def one(p):                                                                       # rng order as before
        d = fit(load(p), n, rng)
        return trim(apply_channel(d, ch, pool.background(n, rng), rng), d, trim_s)
    wav = np.stack([one(p) for _, p in items])
    lab = np.array([r for r, _ in items])
    return wav, lab, len(set(lab))                                                   # heard individuals


# ---- impure windows (WP-406, WP-203) ------------------------------------------------------------
# Real hadada "isolated calls" are one-voice windows only 26 % of the time (isolation_purity.csv,
# trim_iso): 36 % sit on two overlapping calls, 3 % have a neighbour in the span, 35 % sit on another
# species or noise. As a perturbation of a clean set: turn P_OVERLAP of its calls into two-voice
# windows and add NONTARGET_PER_CALL non-target windows per call -> 26 / 39 / 35 %.
P_OVERLAP = 0.39 / 0.65
NONTARGET_PER_CALL = 0.35 / 0.65


def _extent(x: np.ndarray) -> tuple[int, int]:
    nz = np.flatnonzero(x)
    return (int(nz[0]), int(nz[-1]) + 1) if len(nz) else (0, len(x))


def overlap_dry(da: np.ndarray, db: np.ndarray, gain_db: float, rng: np.random.Generator) -> np.ndarray:
    """Second voice db moved so that its start falls inside da's call, at gain_db relative RMS."""
    a0, a1 = _extent(da)
    b0, b1 = _extent(db)
    s = int(rng.integers(max(0, a0 - (b1 - b0) // 2), max(a0, a1 - (b1 - b0) // 2) + 1))
    s = min(s, len(da) - (b1 - b0))
    sh = np.zeros_like(da)
    sh[s:s + b1 - b0] = db[b0:b1]
    rms = lambda x: np.sqrt(np.mean(x[x != 0] ** 2)) + 1e-9
    return (da + sh * rms(da) / rms(sh) * 10 ** (gain_db / 20)).astype(np.float32)


def nontarget_dry(bg: np.ndarray, dur_s: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """A call-length stretch of a target-free aviary clip (other species, noise), zero elsewhere --
    what the energy segmenter hands over when its event is not the target."""
    x = fit(bg, n, rng)
    L = min(n, max(int(0.08 * C.SR), int(dur_s * C.SR)))
    o = int(rng.integers(0, n - L + 1))
    out = np.zeros(n, np.float32)
    out[o:o + L] = x[o:o + L]
    return out


def render_item(it: dict, ch: dict, n: int, rng: np.random.Generator, trim_s: float | None) -> np.ndarray:
    """One window of a set composition (see sets.py): kind call | overlap | nontarget; the set's channel
    ch, the item's own background clip. Paths are relative to C.DATA."""
    d = C.DATA
    if it["kind"] == "nontarget":
        dry = nontarget_dry(load(str(d / it["src"])), it["dur_s"], n, rng)
    else:
        dry = fit(load(str(d / it["path"])), n, rng)
        if it["kind"] == "overlap":
            dry = overlap_dry(dry, fit(load(str(d / it["partner"])), n, rng), it["gain_db"], rng)
    return trim(apply_channel(dry, ch, fit(load(str(d / it["bg"])), n, rng), rng), dry, trim_s)


# ---- reports (WP-101/103/104) ------------------------------------------------------------------
POOLS = {("flamingo", "xc"): "synthetic_dev/snippets/flamingo", ("flamingo", "inat"): "synthetic_eval/snippets/flamingo",
         ("flamingo", "obs"): "synthetic_test/snippets/flamingo", ("flamingo", "xc_v2"): "synthetic_flamingo",
         ("hadada", "xc"): "synthetic_dev/snippets/hadada", ("hadada", "inat"): "synthetic_eval/snippets/hadada",
         ("hadada", "obs"): "synthetic_test/snippets/hadada", ("quelea", "xc"): "synthetic_dev/snippets/quelea"}


def _inventory(key) -> tuple[pd.DataFrame, pd.Series]:
    d = C.DATA / POOLS[key]
    if key[1] == "xc_v2":                                                            # rank-1 reproduction set
        import json
        who = pd.Series({f"XC{r['id']}": _norm(r["rec"]) for r in json.load(open(d / "xeno_canto/recordings.json"))})
        return pd.read_csv(d / "snippets_flamingo_v2.csv"), who
    return pd.read_csv(d / "snippets.csv"), recordings(POOLS[key]).recordist


def pool_stats() -> pd.DataFrame:
    rows = []
    for key in POOLS:
        df, who = _inventory(key)
        per = df.groupby("recording").size()
        for m in (1, 2, 3, 5, 10):
            n = per[per >= m]
            w = who.reindex(n.index).fillna(pd.Series(n.index, index=n.index))
            r = dict(species=key[0], portal=key[1], min_calls=m, recordings=len(n), recordists=w.nunique(),
                     snippets=int(n.sum()))
            if len(n):
                d = df[df.recording.isin(n.index)].duration
                r.update(calls_min=n.min(), calls_median=n.median(), calls_p90=n.quantile(0.9), calls_max=n.max(),
                         dur_p10=d.quantile(0.1), dur_median=d.median(), dur_p90=d.quantile(0.9))
                for s in ("recording", "recordist"):
                    v = is_val(n, w, 0.15, s)
                    r[f"train_by_{s}"], r[f"val_by_{s}"] = int((~v).sum()), int(v.sum())
            rows.append(r)
    t = pd.DataFrame(rows).round(3)
    t.to_csv(C.RESULTS / "pool_stats.csv", index=False)
    return t


def split_report() -> pd.DataFrame:
    """Leakage and sizes of both splits; merge_sessions on train only."""
    rows = []
    rec = lambda p: sorted({Path(x).name.rsplit("_", 2)[0] for v in p.calls.values() for x in v})
    for s, sp in C.SPECIES.items():
        meta = recordings(sp["pool"])
        for split_by in ("recording", "recordist"):
            va = Pool.build(s, "val", split_by=split_by, backgrounds="legacy")
            rv = meta.reindex(rec(va))
            for merge in (False, True):
                tr = Pool.build(s, "train", split_by=split_by, merge_sessions=merge, backgrounds="legacy")
                rt = meta.reindex(rec(tr))
                rows.append(dict(species=s, split_by=split_by, merge_sessions=merge,
                                 train=len(tr.calls), val=len(va.calls), train_recordings=len(rt), val_recordings=len(rv),
                                 train_snippets=sum(map(len, tr.calls.values())), val_snippets=sum(map(len, va.calls.values())),
                                 train_recordists=rt.recordist.nunique(), val_recordists=rv.recordist.nunique(),
                                 shared_recordists=len(set(rt.recordist) & set(rv.recordist)),
                                 val_recordings_recordist_in_train=int(rv.recordist.isin(rt.recordist).sum()),
                                 val_recordings_session_in_train=int(rv.session.isin(rt.session).sum())))
    t = pd.DataFrame(rows)
    t.to_csv(C.RESULTS / "split_recordist.csv", index=False)
    return t


def _core_events(path: str) -> list[int]:
    from count import events                                                           # the real-aviary segmenter
    x = load(path)[:int(2.75 * C.SR)]                                                  # rest repeats the start (tiled)
    return [len(events(x, sp["bands"][0], 3.0)) for sp in C.SPECIES.values()]


def check_backgrounds(crnn: bool = True) -> pd.DataFrame:
    """Per background and species: max ARIA confidence of the target and its aria_like labels
    (baseline detections, run at >= 0.05, i.e. what species_present was built from), core-band
    events (k = 3), target in the aviary (dev truth); crnn = mean count of the three
    new_approach CRNNs, only as an independent check, never as a filter."""
    from concurrent.futures import ProcessPoolExecutor
    bg = pd.read_csv(C.DATA / "synthetic_dev/background/background.csv")
    paths = [str(C.DATA / "synthetic_dev" / p) for p in bg.path]
    det = pd.concat([pd.read_csv(p).assign(aviary=p.name[:-len("_detections.csv")])
                     for p in sorted((C.HERE.parents[1] / "baseline/detections").glob("dev_aviary_*_detections.csv"))])
    det["label"] = det.Species.astype(str).str.split("_").str[-1].str.strip()
    with ProcessPoolExecutor(16) as ex:
        ev = np.array(list(ex.map(_core_events, paths, chunksize=50)))
    cr = {}
    if crnn:
        import importlib.util, torch
        spec = importlib.util.spec_from_file_location("na_crnn", C.HERE.parents[1] / "new_approach/crnn.py")
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        X = torch.from_numpy(np.stack([load(p)[:int(2.75 * C.SR)] for p in paths]))
        for s, name in {"flamingo": "flamingo", "hadada": "ibis", "quelea": "quelea"}.items():
            out = []
            for seed in range(3):
                net = m.CRNN().to(dev).eval()
                net.load_state_dict(torch.load(C.HERE.parents[1] / f"new_approach/models/{name}_seed{seed}/best.pt", map_location=dev))
                with torch.no_grad():
                    out.append(torch.cat([net(X[i:i + 256].to(dev)).cpu() for i in range(0, len(X), 256)]).numpy())
            cr[s] = np.mean(out, 0)
    rows = []
    for j, (s, sp) in enumerate(C.SPECIES.items()):
        conf = det[det.label.isin([sp["aria"], *sp.get("aria_like", ())])].groupby(["aviary", "File"]).Confidence.max()
        t = pd.DataFrame(dict(species=s, path=bg.path, aviary=bg.aviary, target_aviary=bg.aviary.isin(sp["dev"]),
                              aria=[conf.get((a, f), 0.0) for a, f in zip(bg.aviary, bg.file)], events=ev[:, j],
                              crnn=cr.get(s, np.nan)))
        t["keep_legacy"] = ~bg.species_present.fillna("").str.contains(sp["common"].lower())
        t["keep"] = t.keep_legacy & (t.aria < 0.1) & (t.events == 0) & ~t.target_aviary
        rows.append(t)
    t = pd.concat(rows).round(4)
    t.to_csv(BG_CHECK, index=False)
    return t


if __name__ == "__main__":
    steps = {"stats": pool_stats, "split": split_report, "background": check_backgrounds}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        sys.exit(__doc__)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 100):
        print(steps[sys.argv[1]]())
