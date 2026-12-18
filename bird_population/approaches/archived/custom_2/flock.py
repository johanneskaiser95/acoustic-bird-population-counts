#!/usr/bin/env python3
"""Flock vs. single-bird split of the Xeno-Canto pools (WP-102, WP-801). Run in this order
(the first step rewrites xc_details.csv from scratch):

    ./flock.py                    -> data/synthetic_dev/raw/<species>/xc_details.csv (text flag)
    ./flock.py acoustic [--rerun] -> results/xc_windows.csv, flock_flags.csv, flock_kappa.csv (WP-102)
    ./flock.py regime             -> xc_details.csv columns stated_n, text_class, acoustic_class, regime (WP-801)
    ./flock.py spectrograms <dir> -> anonymised PNGs + results/regime_check/key.csv (WP-801 step 3)
    ./flock.py confusion          -> results/regime_confusion.csv (needs results/regime_check/labels.csv)

No API call: raw/<species>/recordings.json already holds the full XC v3 records
(type, rmk, also, animal-seen, ...). The text flag is rough on purpose.

Acoustic flag (WP-102 step 3, as the WP fixed it): 3-s windows (hop 1.5 s, the ARIA grid)
of the whole recording, custom_1's real-aviary segmenter with count.SEG; a window counts
when >= 2 of its events are not isolated in count's sense (another event within +-0.1 s).
Score = share of such windows, flag at >= p75 over the pool recordings and > 0. An energy
segmenter cannot see two voices inside one event: it measures crowding of separate calls,
and in a dense chorus it finds almost none. Measured: kappa against the text <= 0, and on
the spectrogram check flocks come out "single" -- the criterion is inverted, not noisy.
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "archived/custom_1"))
import config as C, count  # noqa: E402  (custom_1, unchanged)

DEV = C.DATA / "synthetic_dev"
RES = HERE / "results"
SPECIES = ("flamingo", "hadada", "quelea")
# "chorus" left out: "dawn chorus" is a time of day, not a flock. "pair"/"duet"/" birds" = more than one voice.
FLOCK_WORDS = ("flock", "group", "colony", "roost", "pair", "duet", " birds", "family",
               "schwarm", "kolonie", "colonie", "bandada", "groupe")
WIN_S, HOP_S = 3.0, 1.5
PAD_S = 0.1                                            # quelea has pad_s None in SEG; same span as the others


def xc_details():
    for sp in SPECIES:
        recs = json.load(open(DEV / "raw" / sp / "recordings.json"))
        rows = [dict(recording=f"XC{r['id']}", type=r.get("type", ""), rmk=r.get("rmk", "").replace("\n", " "),
                     also=";".join(r.get("also", [])), animal_seen=r.get("animal-seen", ""), method=r.get("method", ""),
                     sex=r.get("sex", ""), stage=r.get("stage", ""), grp=r.get("grp", ""), q=r.get("q", ""),
                     length=r.get("length", ""), rec=r.get("rec", ""), date=r.get("date", ""), loc=r.get("loc", ""))
                for r in recs]
        df = pd.DataFrame(rows)
        text = (df.type + " " + df.rmk).str.lower()
        df["flock_text"] = text.map(lambda t: any(w in t for w in FLOCK_WORDS))
        df.to_csv(DEV / "raw" / sp / "xc_details.csv", index=False)
        print(f"{sp:9s} {len(df)} recordings · flock by text {df.flock_text.sum()} "
              f"({df.flock_text.mean():.0%}) · with 'also' {(df.also != '').sum()}", flush=True)


def pool_recordings(sp: str) -> set:
    return set(pd.read_csv(C.DATA / C.SPECIES[sp]["pool"] / "snippets.csv").recording)


def crowding(x: np.ndarray, sp: str) -> tuple[int, int, int, float]:
    """(events, events with a neighbour within +-PAD_S, events with a neighbour inside the win_s span
    centred on them -- count.isolated with pad_s None --, longest event in s) of one window."""
    band, k, gap, _ = count.seg_args(sp)
    ev = [(s, t) for s, t in count.events(x, band, k, gap) if t - s >= 0.08 * C.SR]
    p, h = int(PAD_S * C.SR), int(C.SPECIES[sp]["win_s"] * C.SR) // 2
    near = lambda a, b, i: any(u < b and v > a for j, (u, v) in enumerate(ev) if j != i)
    return (len(ev), sum(near(s - p, t + p, i) for i, (s, t) in enumerate(ev)),
            sum(near((s + t) // 2 - h, (s + t) // 2 + h, i) for i, (s, t) in enumerate(ev)),
            max((t - s for s, t in ev), default=0) / C.SR)


def _windows(job) -> list[tuple]:
    sp, path = job
    x, sr = sf.read(path, dtype="float32")
    assert sr == C.SR, path
    x = x.mean(1) if x.ndim == 2 else x
    n, h = int(WIN_S * C.SR), int(HOP_S * C.SR)
    starts = range(0, len(x) - n + 1, h) if len(x) >= n else ([0] if len(x) >= C.N_FFT * 4 else [])
    return [(sp, Path(path).stem, a / C.SR, *crowding(x[a:a + n], sp)) for a in starts]


def windows(workers: int = 12) -> pd.DataFrame:
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(sp, str(p)) for sp in SPECIES for p in sorted((DEV / "wav32" / sp).glob("XC*.wav"))]
    with ProcessPoolExecutor(workers) as ex:
        w = pd.DataFrame([r for rs in ex.map(_windows, jobs, chunksize=2) for r in rs],
                         columns=["species", "recording", "start", "n_events", "n_crowded", "n_crowded_win", "max_event_s"])
    w["overlap"], w["overlap_win"] = w.n_crowded >= 2, w.n_crowded_win >= 2
    RES.mkdir(exist_ok=True)
    w.to_csv(RES / "xc_windows.csv", index=False)
    return w


# share column -> window flag it is computed from; "acoustic_share" is WP-102 as written
SHARES = {"acoustic_share": ("overlap", False), "acoustic_share_win": ("overlap_win", False),
          "acoustic_share_target": ("overlap", True), "acoustic_share_win_target": ("overlap_win", True)}


def acoustic(rerun: bool = False) -> pd.DataFrame:
    from sklearn.metrics import cohen_kappa_score
    w = windows() if rerun or not (RES / "xc_windows.csv").exists() else pd.read_csv(RES / "xc_windows.csv")
    rows, kap = [], []
    for sp in SPECIES:
        d = pd.read_csv(DEV / "raw" / sp / "xc_details.csv")[["recording", "flock_text"]]
        g = w[w.species == sp]
        tgt = pd.read_csv(DEV / "wav32" / sp / "windows.csv")               # ARIA target windows, conf >= 0.9
        tgt = set(zip(tgt.file.str[:-4], tgt.start.round(1)))
        g = g.assign(target=[(r, round(s, 1)) in tgt for r, s in zip(g.recording, g.start)])
        a = g.groupby("recording").agg(n_windows=("overlap", "size"), n_active=("n_events", lambda v: int((v > 0).sum())),
                                       n_target=("target", "sum"), n_overlap=("overlap", "sum"), n_overlap_win=("overlap_win", "sum"))
        for col, (flag, only_target) in SHARES.items():
            a[col] = (g[g.target] if only_target else g).groupby("recording")[flag].mean()
        d = d.merge(a.reset_index(), on="recording", how="left")
        d["in_pool"] = d.recording.isin(pool_recordings(sp))
        pool = d[d.in_pool & d.n_windows.notna()]
        k = dict(species=sp, pool_recordings=len(pool), flock_text=int(pool.flock_text.sum()))
        for col in SHARES:
            thr = pool[col].quantile(0.75)
            f = (d[col] >= thr) & (d[col] > 0)                                 # p75 = 0 must not flag everything
            d["flock_" + col.replace("share", "flag")] = f
            fp = f[pool.index]
            k.update({f"{col}:p75": round(thr, 4), f"{col}:flagged": int(fp.sum()),
                      f"{col}:both": int((fp & pool.flock_text).sum()),
                      f"{col}:kappa": round(cohen_kappa_score(pool.flock_text, fp), 3),
                      f"{col}:median_text_yes": round(pool[pool.flock_text][col].median(), 4),
                      f"{col}:median_text_no": round(pool[~pool.flock_text][col].median(), 4)})
        d["flock_acoustic"] = d.flock_acoustic_flag
        d["flock"] = d.flock_text | d.flock_acoustic
        k["flock_either"] = int(d.loc[pool.index, "flock"].sum())
        d.insert(0, "species", sp)
        rows.append(d)
        kap.append(k)
    pd.concat(rows).round(4).to_csv(RES / "flock_flags.csv", index=False)
    k = pd.DataFrame(kap).set_index("species").T
    k.to_csv(RES / "flock_kappa.csv")
    return k


# ---- WP-801: single / small / flock --------------------------------------------------------------
WORDS = dict(one=1, two=2, three=3, four=4, five=5, six=6, seven=7, eight=8, nine=9, ten=10, eleven=11, twelve=12,
             fifteen=15, twenty=20)
NUM = r"(\d[\d,]*|" + "|".join(WORDS) + r")"
QUAL = r"(?:\b(?:about|approx\.?|aprox\.?|approximately|ca\.?|c\.?|circa|at least|total|ab|around|some|probably|roughly)\s*)?"
NOUN = r"(?:(?!of\b)[\w-]+\s+){0,2}?(?:birds|individuals|flamingos|ibis(?:es)?|hadedas?|hadadas?|queleas?|males|adults)\b"
FLOCK_RE = r"\b(flocks?|colon(?:y|ies|ie)|kolonie|bandada|schwarm|hundreds|thousands|dozens?|many birds|large group|huge group)\b"
MULTI_RE = r"\b(group|grupo|groupe|several|family|birds)\b"
SINGLE_RE = r"\b(one bird|single bird|a single|one individual|an individual|lone|solitary)\b"


def _n(s: str) -> float:
    return float(WORDS.get(s, None) or s.replace(",", ""))


def stated_n(text: str) -> float:
    """Number of birds the recordist names in type/rmk, NaN if none (WP-801 step 1)."""
    t = text.lower()
    m = re.search(rf"\b{NUM}\s*(?:-|–|to)\s*{NUM}\s+{NOUN}", t)
    if m:
        a, b = _n(m.group(1)), _n(m.group(2))
        a = a * 10 ** (len(str(int(b))) - len(str(int(a)))) if b >= 10 * a else a  # "4-500 birds"
        return (a + b) / 2
    for pat in (rf"{QUAL}\b{NUM}\s*(?:\(!\)\s*)?{NOUN}", rf"\b(?:flock|group|colony) of {QUAL}{NUM}\b",
                rf"\bc{NUM}\s+{NOUN}"):
        m = re.search(pat, t)
        if m:
            return _n(m.group(1))
    if re.search(r"\b(a pair|pair of|duet|couple)\b", t):
        return 2.0
    if re.search(SINGLE_RE, t) and not re.search(r"\b(another|other one|others)\b", t):
        return 1.0
    return np.nan


def text_class(text: str, n: float) -> str:
    """single | small | flock from a stated number; flock from flock words; multi = more than one,
    size unknown; silent = the text says nothing."""
    if n == n:
        return "single" if n < 1.5 else "small" if n <= 5 else "flock"
    t = text.lower()
    if re.search(FLOCK_RE, t):
        return "flock"
    if re.search(MULTI_RE, t) and not re.search(r"other birds|other species", t):
        return "multi"
    return "silent"


def regime() -> pd.DataFrame:
    """Text beats acoustics; acoustics (WP-102 share, p75 / p90 over the pool, > 0) decides where the
    text is silent, and between small and flock where it only says 'more than one'."""
    fl = pd.read_csv(RES / "flock_flags.csv")
    rows = []
    for sp in SPECIES:
        p = DEV / "raw" / sp / "xc_details.csv"
        d = pd.read_csv(p).drop(columns=["stated_n", "text_class", "acoustic_class", "regime"], errors="ignore")
        text = d.type.fillna("") + " | " + d.rmk.fillna("")
        d["stated_n"] = text.map(stated_n)
        d["text_class"] = [text_class(t, n) for t, n in zip(text, d.stated_n)]
        f = fl[fl.species == sp].set_index("recording")
        sh = d.recording.map(f.acoustic_share)
        pool = sh[d.recording.map(f.in_pool).fillna(False).astype(bool)]
        q75, q90 = pool.quantile(0.75), pool.quantile(0.9)
        d["acoustic_class"] = np.where(sh.isna(), "", np.where((sh >= q90) & (sh > 0), "flock",
                                       np.where((sh >= q75) & (sh > 0), "small", "single")))
        d["regime"] = np.where(d.text_class.isin(["single", "small", "flock"]), d.text_class,
                               np.where(d.text_class == "multi", np.where(d.acoustic_class == "flock", "flock", "small"),
                                        d.acoustic_class))
        d.to_csv(p, index=False)
        inp = d.recording.isin(pool_recordings(sp))
        for scope, g in (("pool", d[inp]), ("all", d)):
            rows.append(dict(species=sp, scope=scope, recordings=len(g), stated_n=int(g.stated_n.notna().sum()),
                             **{f"text_{c}": int((g.text_class == c).sum()) for c in ("single", "small", "flock", "multi", "silent")},
                             **{f"regime_{c}": int((g.regime == c).sum()) for c in ("single", "small", "flock", "")},
                             p75=round(q75, 4), p90=round(q90, 4)))
    t = pd.DataFrame(rows).rename(columns={"regime_": "no_audio"})
    t.to_csv(RES / "regime_counts.csv", index=False)
    return t


# ---- WP-801 step 3: nobody can listen here -> blind spectrogram check (Ersatzverfahren) -------------
FMAX = {"flamingo": 5000, "hadada": 6000, "quelea": 12000}
CHECK = RES / "regime_check"


def spectrograms(out: Path, n: int = 20, seed: int = 801) -> pd.DataFrame:
    """n random pool recordings per species -> <out>/<species>_<i>.png, no ID or text on the image;
    the key goes to results/regime_check/key.csv. Rows: 30-s overview around the densest target
    stretch, then 5-s zooms on the best and on a random target window."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import spectrogram
    rng, keys = np.random.default_rng(seed), []
    out.mkdir(parents=True, exist_ok=True); CHECK.mkdir(parents=True, exist_ok=True)
    for sp in SPECIES:
        recs = sorted(pool_recordings(sp))
        tgt = pd.read_csv(DEV / "wav32" / sp / "windows.csv")
        for i, r in enumerate(rng.choice(recs, n, replace=False)):
            x, _ = sf.read(DEV / "wav32" / sp / f"{r}.wav", dtype="float32")
            x = x.mean(1) if x.ndim == 2 else x
            t = tgt[tgt.file == f"{r}.wav"].sort_values("Confidence", ascending=False)
            best = float(t.start.iloc[0]) if len(t) else 0.0
            other = float(t.start.iloc[rng.integers(len(t))]) if len(t) else len(x) / C.SR / 2
            dens = [(t.start.between(s0, s0 + 27)).sum() for s0 in t.start] if len(t) else [0]
            s0 = float(t.start.iloc[int(np.argmax(dens))]) if len(t) else 0.0
            fig, ax = plt.subplots(3, 1, figsize=(12, 9), gridspec_kw=dict(height_ratios=[1.2, 1, 1]))
            for a_, (lo, dur, nfft, hop) in zip(ax, [(s0, 30, 1024, 256), (best - 1, 5, 1024, 96), (other - 1, 5, 1024, 96)]):
                lo = max(0.0, min(lo, len(x) / C.SR - dur))
                y = x[int(lo * C.SR):int((lo + dur) * C.SR)]
                f, tt, S = spectrogram(y, C.SR, nperseg=nfft, noverlap=nfft - hop)
                k = f <= FMAX[sp]
                db = 10 * np.log10(S[k] + 1e-12)
                a_.pcolormesh(tt + lo, f[k] / 1000, db, vmin=np.percentile(db, 20), vmax=db.max(), cmap="magma", shading="auto")
                a_.set_ylabel("kHz")
            ax[-1].set_xlabel("s")
            fig.suptitle(f"{sp} #{i:02d}")
            fig.tight_layout()
            fig.savefig(out / f"{sp}_{i:02d}.png", dpi=80)
            plt.close(fig)
            keys.append(dict(species=sp, check_id=f"{sp}_{i:02d}", recording=r))
    k = pd.DataFrame(keys)
    k.to_csv(CHECK / "key.csv", index=False)
    return k


def confusion() -> pd.DataFrame:
    """Hand classes (results/regime_check/labels.csv: check_id, hand, note) against the rule."""
    lab = pd.read_csv(CHECK / "labels.csv").merge(pd.read_csv(CHECK / "key.csv"), on=["check_id"])
    reg = pd.concat([pd.read_csv(DEV / "raw" / sp / "xc_details.csv").assign(species=sp) for sp in SPECIES])
    lab = lab.merge(reg[["species", "recording", "regime", "text_class", "acoustic_class", "stated_n"]], on=["species", "recording"])
    lab.to_csv(CHECK / "labels_joined.csv", index=False)
    rows = []
    decided = lambda g: g.text_class.isin(["single", "small", "flock"])
    for sp, g in lab.groupby("species"):
        s = g[g.hand != "unclear"]
        for rule in ("regime", "text_class", "acoustic_class"):
            for (h, r), n in s.groupby(["hand", rule]).size().items():
                rows.append(dict(species=sp, rule=rule, hand=h, predicted=r, n=n))
        for subset, x in (("all", s), ("confident", s[s.confidence != "low"]), ("text_decided", s[decided(s)]),
                          ("acoustic_decided", s[~decided(s)])):
            rows.append(dict(species=sp, rule="accuracy", hand=subset, n=len(x),
                             accuracy=round((x.regime == x.hand).mean(), 3) if len(x) else np.nan,
                             accuracy_flock_vs_rest=round(((x.regime == "flock") == (x.hand == "flock")).mean(), 3) if len(x) else np.nan))
    t = pd.DataFrame(rows)
    t.to_csv(RES / "regime_confusion.csv", index=False)
    return t


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "text"
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print({"text": xc_details, "acoustic": lambda: acoustic("--rerun" in sys.argv), "regime": regime,
               "spectrograms": lambda: spectrograms(Path(sys.argv[2])), "confusion": confusion}[cmd]())
