#!/usr/bin/env python3
"""WP-S-10: one set of flamingo scene parameters for all four dev aviaries (N 52/52/107/161) and the whole day.

S-08 fitted one aviary in two morning hours, so the population scaling stayed open. Here the targets are 16 windows:
4 dev aviaries x 1 h at 02, 08, 14 and 20 h (one recording day each, the day with most clips in that hour).

    shared     lam0 (bouts per bird and h), bout_scale, chorus_per_h, f0 and gamma (a chorus takes N * f0 * (N/52)^gamma
               birds: gamma = 0 chorus size grows with N, gamma = -1 it does not), level_hi, kappa and tex_db (texture
               presence 1 - exp(-kappa * 52 * act), not scaled by N: real empty-positive shares show no N trend, S-08)
    per window act -- multiplies lam0, chorus_per_h and the texture presence. Not searched: after every round it is
               moved so that the round's best trial meets the window's real ARIA share (coverage r = -ln(1 - share),
               act *= r_real / r_sim). Real day profiles differ by aviary (dev_aviary_6 0.9 at night, 0.3 by day;
               dev_aviary_5 flat), so no shared profile.
    beta       the per-bird rate's population exponent, lam(N) = lam0 * (N/52)^beta * site: a free act per window
               absorbs it during the search, so it is the slope of the aviaries' mean log act over log(N/52) afterwards
    texture    data/data_gen/texture/flamingo_all (all four dev aviaries) without the window's own aviary
    loss       scene/calibrate.py's score per window, mean over the 16 windows

    GPU env: $PY scene/calibrate_joint.py search [--rounds 5 --per 8]  -> results/calibration_joint.csv (one row per trial and
                                                                          window), calibration_joint_acts.csv,
                                                                          scene/configs/calibrated_joint.yaml
    GPU env: $PY scene/calibrate_joint.py search --extend --rounds 2   the same history, wider box for tex_db and gamma
    GPU env: $PY scene/calibrate_joint.py tail --rounds 3   WP-S-11: own texture factor per window (search_tail)
                                                    -> results/calibration_tail.csv, scene/configs/calibrated_tail.yaml
    loo / beta --of-tail                            the same evaluations on the S-11 history (results/calibration_joint_tail_*)
    GPU env: $PY scene/calibrate_joint.py loo        leave-one-aviary-out from the trial history + calibrated_v2 on the same
                                                     windows -> results/calibration_joint_loo.csv
    $PY scene/calibrate_joint.py beta                -> results/calibration_joint_beta.csv
"""
from __future__ import annotations
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import config as C                                                  # noqa: E402
import calibrate as K, check as CK, sequence as Q                   # noqa: E402
from compose import compose                                         # noqa: E402

AVIARIES = {"dev_aviary_2": 107, "dev_aviary_4": 161, "dev_aviary_5": 52, "dev_aviary_6": 52}
HOURS = (2, 8, 14, 20)
BANK = "joint_bank"                                                 # 161 individuals x 20 calls, seed 5, cfm_g2
CFG = HERE / "configs/calib_joint"
OUT = C.RESULTS / "calibration_joint.csv"
SUFFIX = ""                                                         # "_tail": loo/beta of the S-11 history
ACTS = C.RESULTS / "calibration_joint_acts.csv"
BOX = dict(lam_per_h=(2.0, 32.0, "log"), bout_scale=(0.5, 2.0, "lin"), chorus_per_h=(2.0, 40.0, "log"), f0=(0.0, 0.3, "lin"),
           gamma=(-1.0, 0.5, "lin"), level_hi=(-14.0, 0.0, "lin"), kappa=(0.002, 0.1, "log"), tex_db=(-18.0, 6.0, "lin"))
# --extend: the first search ended with tex_db at its bound (6) and gamma near it (0.42)
BOX_EXT = {**BOX, "gamma": (-1.0, 1.5, "lin"), "tex_db": (-18.0, 18.0, "lin")}


def windows() -> pd.DataFrame:
    rows = []
    for av, n in AVIARIES.items():
        d = pd.read_parquet(Q.ABL / "flamingo" / f"{av}.parquet")
        d = d[d.segment.astype(str) == "0"]
        for h in HOURS:
            day = d[d.start.dt.hour == h].day.value_counts().index[0]
            rows.append(dict(aviary=av, n=n, hour=h, day=day, key=f"{av.split('_')[-1]}h{h:02d}"))
    return pd.DataFrame(rows)


def real_share(w) -> float:
    d = pd.read_parquet(Q.ABL / "flamingo" / f"{w.aviary}.parquet")
    d = d[(d.segment.astype(str) == "0") & (d.day == w.day) & (d.start.dt.hour == w.hour)]
    det = pd.read_csv(C.BASE / "detections" / f"{w.aviary}_detections.csv")
    return float(CK.aria_positive(det, d.file).mean())


def species(p: dict, n: int, act: float, aviary: str, tex: float | None = None) -> dict:
    return dict(n=n, a=[0.5, 1.0], lam_per_h=round(p["lam_per_h"] * act, 4), bout_scale=round(p["bout_scale"], 3),
                synchrony=dict(chorus_per_h=round(p["chorus_per_h"] * act, 4),
                               fraction=round(float(np.clip(p["f0"] * (n / 52) ** p["gamma"], 0, 1)), 4), jitter_s=2.0),
                individuals=dict(voice_between=0.5, level_db=[round(p["level_hi"] - 18, 2), round(p["level_hi"], 2)]),
                callbank=BANK, calls_per_individual=20,
                texture=dict(kappa=round(p["kappa"] * 52 / n * (act if tex is None else tex), 6), level_db=round(p["tex_db"], 2), pool="flamingo_all", exclude=[aviary]))


def config(name: str, sp: dict, w) -> dict:
    return dict(name=name, seed=5, generator="cfm_g2", aviary=name,
                schedule=dict(aviary=w.aviary, species="flamingo", days=[w.day], hours=[int(w.hour), int(w.hour) + 1]),
                background=dict(level_db=-6), species=dict(flamingo=sp))


_NETS: list = []


def crnn_counts(x) -> np.ndarray:
    import torch
    from crnn import CRNN
    if not _NETS:
        for s in (0, 1, 2):
            m = CRNN().cuda(); m.load_state_dict(torch.load(CK.MODELS / f"flamingo_seed{s}/best.pt", map_location="cuda")); m.eval()
            _NETS.append(m)
    with torch.no_grad():
        return np.median([torch.cat([m(x[i:i + 256].cuda()).cpu() for i in range(0, len(x), 256)]).numpy() for m in _NETS], 0)


_REAL: dict = {}


def evaluate(name: str, w) -> dict:
    import soundfile as sf, torch
    root = C.WORK / "scenes" / name
    k = pd.read_parquet(root / "clips.parquet")
    if w.key not in _REAL:
        _REAL[w.key] = K.real(w.aviary, k.file, k.start_s.to_numpy())
    x = torch.from_numpy(np.stack([sf.read(root / "aviaries" / name / d / f, dtype="float32")[0] for f, d in zip(k.file, k.day)]))
    pos = CK.aria_positive(pd.read_csv(root / "aria_detections.csv"), k.file)
    r = K.score(dict(pos=pos, crnn=crnn_counts(x), gaps=Q.bout_gaps(k.start_s.to_numpy(), pos)), _REAL[w.key])
    shutil.rmtree(root / "aviaries", ignore_errors=True)            # 16 windows x trials: keep tables, not audio
    return dict(r, true_calls_mean=k.calls.mean(), texture_share=(k.texture > 0).mean())


def run(trials: list[tuple], W: pd.DataFrame) -> pd.DataFrame:
    """trials = (trial name, shared params, act per window key[, texture factor per window key]) -> one row per trial and window"""
    CFG.mkdir(parents=True, exist_ok=True)
    names, tex_of = [], {tr[0]: (tr[3] if len(tr) > 3 else {}) for tr in trials}
    for t, p, act, *_ in trials:
        for w in W.itertuples():
            n = f"{t}_{w.key}"
            sp = p["fixed"](w.n) if "fixed" in p else species(p, w.n, act[w.key], w.aviary, tex_of[t].get(w.key))
            f = CFG / f"{n}.yaml"
            f.write_text(f"# WP-S-10 trial {t}, {w.aviary} d{w.day[1:]} {w.hour:02d} h\n" + yaml.safe_dump(config(n, sp, w), sort_keys=False))
            compose(f)
            names.append((n, t, w))
    K.aria_round([n for n, _, _ in names])
    rows = []
    for n, t, w in names:
        p = next(tr[1] for tr in trials if tr[0] == t)
        act = next(tr[2] for tr in trials if tr[0] == t)
        rows.append(dict(trial=t, key=w.key, aviary=w.aviary, n=w.n, hour=w.hour, act=act.get(w.key, np.nan),
                         tex=tex_of[t].get(w.key, act.get(w.key, np.nan)), **evaluate(n, w),
                         **{k: v for k, v in p.items() if k in BOX}))
    return pd.DataFrame(rows)


def search(rounds: int, per: int, extend: bool = False) -> None:
    W = windows()
    W["share_real"] = [real_share(w) for w in W.itertuples()]
    r_real = -np.log(1 - W.share_real.clip(upper=0.98))
    act = dict(zip(W.key, r_real / -np.log(1 - 0.51)))              # 1 = dev_aviary_5 06-08 h, S-08's target
    rng, hist, acts = np.random.default_rng(10), [], []
    box, r0 = (BOX_EXT, 0) if extend else (BOX, 0)
    if extend:                                                      # continue the history with the wider box
        hist, acts = [pd.read_csv(OUT)], pd.read_csv(ACTS).to_dict("records")
        r0 = int(hist[0]["round"].max()) + 1
        rng = np.random.default_rng(10 + r0)
    for r in range(r0, r0 + rounds):
        best = None
        if hist:
            h = pd.concat(hist)
            m = h.groupby("trial").loss.mean().sort_values()
            b = h[h.trial == m.index[0]].set_index("key")
            best = b[list(BOX)].iloc[0].to_dict()
            # move every window's act so that the best trial's share would match the real one (damped, bounded)
            r_sim = -np.log(1 - b.share.clip(0.01, 0.98))
            act = {k: float(b.act[k] * np.clip((r_real[W.key == k].iloc[0] / r_sim[k]) ** 0.8, 1 / 3, 3)) for k in W.key}
        acts += [dict(round=r, key=k, act=v) for k, v in act.items()]
        params = [K.draw(rng, best, scale=(0.25 / (r or 1)) if not extend else 0.15, box=box) for _ in range(per)]
        if best is not None:
            params[0] = best                                         # the best so far again, with the moved acts
        t = run([(f"j{r}_{i:02d}", p, act) for i, p in enumerate(params)], W).assign(round=r)
        hist.append(t)
        h = pd.concat(hist)
        h.round(4).to_csv(OUT, index=False)
        pd.DataFrame(acts).to_csv(ACTS, index=False)
        m = h.groupby("trial").agg(loss=("loss", "mean"), share_err=("l_share", "mean"), crnn=("l_crnn", "mean")).sort_values("loss")
        print(f"round {r}: best {m.index[0]} loss {m.loss.iloc[0]:.2f} (share {m.share_err.iloc[0]:.2f}, crnn {m.crnn.iloc[0]:.2f})", flush=True)
    h = pd.concat(hist)
    bt = h.groupby("trial").loss.mean().idxmin()
    b = h[h.trial == bt].set_index("key")
    out = dict(trial=bt, shared={k: round(float(b[k].iloc[0]), 5) for k in BOX}, act={k: round(float(v), 4) for k, v in b.act.items()},
               windows=W[["key", "aviary", "n", "day", "hour"]].to_dict("records"))
    (HERE / "configs/calibrated_joint.yaml").write_text(
        "# WP-S-10: best joint trial over dev_aviary_2/4/5/6 x 02/08/14/20 h; per-bird rate = lam_per_h * act[window],\n"
        "# chorus fraction = f0 * (N/52)^gamma, texture presence = 1 - exp(-kappa * 52 * act); see scene/calibrate_joint.py\n"
        + yaml.safe_dump(out, sort_keys=False))


OUT_T, ACTS_T = C.RESULTS / "calibration_tail.csv", C.RESULTS / "calibration_tail_acts.csv"


def search_tail(rounds: int, per: int) -> None:
    """WP-S-11: two factors per window instead of one. R-04: the real tail follows the hour's call density, the ARIA share is
    saturated by flock sound. act (bout and chorus rate) is moved to the window's CRNN p90/p99, tex (texture presence) to
    its ARIA share. Start = the best S-10 trial, its act for both."""
    W = windows()
    W["share_real"] = [real_share(w) for w in W.itertuples()]
    r_real = pd.Series(-np.log(1 - W.share_real.clip(upper=0.98)).to_numpy(), index=W.key)
    h0 = pd.read_csv(OUT)
    b0 = h0[h0.trial == h0.groupby("trial").loss.mean().idxmin()].set_index("key")
    best, act, tex = b0[list(BOX)].iloc[0].to_dict(), b0.act.to_dict(), b0.act.to_dict()
    rng, hist, acts = np.random.default_rng(20), [], []
    for r in range(rounds):
        if hist:
            h = pd.concat(hist)
            b = h[h.trial == h.groupby("trial").loss.mean().idxmin()].set_index("key")
            best = b[list(BOX)].iloc[0].to_dict()
            q = np.sqrt((b.p90_real + 0.1) / (b.p90 + 0.1) * (b.p99_real + 0.1) / (b.p99 + 0.1))
            r_sim = -np.log(1 - b.share.clip(0.01, 0.98))
            act = {k: float(b.act[k] * np.clip(q[k] ** 0.8, 1 / 3, 3)) for k in W.key}
            tex = {k: float(b.tex[k] * np.clip((r_real[k] / r_sim[k]) ** 0.8, 1 / 3, 3)) for k in W.key}
        acts += [dict(round=r, key=k, act=act[k], tex=tex[k]) for k in W.key]
        params = [best] + [K.draw(rng, best, scale=0.15, box=BOX_EXT) for _ in range(per - 1)]
        t = run([(f"t{r}_{i:02d}", p, act, tex) for i, p in enumerate(params)], W).assign(round=r)
        hist.append(t)
        h = pd.concat(hist)
        h.round(4).to_csv(OUT_T, index=False)
        pd.DataFrame(acts).to_csv(ACTS_T, index=False)
        m = h.groupby("trial").agg(loss=("loss", "mean"), share_err=("l_share", "mean"), crnn=("l_crnn", "mean")).sort_values("loss")
        print(f"round {r}: best {m.index[0]} loss {m.loss.iloc[0]:.2f} (share {m.share_err.iloc[0]:.2f}, crnn {m.crnn.iloc[0]:.2f})", flush=True)
    h = pd.concat(hist)
    b = h[h.trial == h.groupby("trial").loss.mean().idxmin()].set_index("key")
    out = dict(trial=str(b.trial.iloc[0]), shared={k: round(float(b[k].iloc[0]), 5) for k in BOX},
               act={k: round(float(v), 4) for k, v in b.act.items()}, tex={k: round(float(v), 4) for k, v in b.tex.items()},
               windows=W[["key", "aviary", "n", "day", "hour"]].to_dict("records"))
    (HERE / "configs/calibrated_tail.yaml").write_text(
        "# WP-S-11: as calibrated_joint.yaml, but texture presence = 1 - exp(-kappa * 52 * tex[window]) with its own factor\n"
        + yaml.safe_dump(out, sort_keys=False))


def beta() -> pd.DataFrame:
    """beta from a trial's acts: mean log act per aviary over log(N/52). The best 5 trials share their acts, so the spread is
    also taken over the windows: 2000 draws resampling each aviary's 4 windows (beta_lo/hi = 5/95 %)"""
    h = pd.read_csv(OUT)
    top = h.groupby("trial").loss.mean().nsmallest(5).index
    rows, rng = [], np.random.default_rng(0)
    for t in top:
        g = h[h.trial == t]
        a = g.groupby(["aviary", "n"]).act.apply(lambda x: np.log(x).mean()).reset_index()
        slope, icpt = np.polyfit(np.log(a.n / 52), a.act, 1)
        bs = []
        for _ in range(2000):
            m = [(np.log(n / 52), np.log(rng.choice(x.act.to_numpy(), len(x))).mean()) for (av, n), x in g.groupby(["aviary", "n"])]
            bs.append(np.polyfit(*zip(*m), 1)[0])
        rows.append(dict(trial=t, loss=g.loss.mean(), beta=slope, beta_lo=np.percentile(bs, 5), beta_hi=np.percentile(bs, 95), log_site_52=icpt,
                         **{f"site_{r.aviary.split('_')[-1]}": float(np.exp(r.act - slope * np.log(r.n / 52))) for r in a.itertuples()},
                         **{k: h[h.trial == t][k].iloc[0] for k in BOX}))
    t = pd.DataFrame(rows).round(4)
    t.to_csv(C.RESULTS / f"calibration_joint{SUFFIX}_beta.csv", index=False)
    print(t.to_string(index=False))
    return t


def loo() -> None:
    """per aviary: the trial best on the other three aviaries' windows, scored on the left-out one (its acts follow its own
    ARIA share only), against calibrated_v2 run unchanged on the same windows"""
    from challenge import v2_flamingo
    W = windows()
    h = pd.read_csv(OUT)
    f2 = C.RESULTS / "calibration_joint_v2.csv"
    if f2.exists():
        v2 = pd.read_csv(f2)
    else:
        v2 = run([("v2", {"fixed": lambda n: v2_flamingo(n, 0.75) | {"n": n, "a": [0.5, 1.0], "callbank": BANK}}, {})], W)
        v2.to_csv(f2, index=False)
    rows = []
    for av in AVIARIES:
        other = h[h.aviary != av].groupby("trial").loss.mean()
        t = other.idxmin()
        for src, g in (("joint (LOO)", h[(h.trial == t) & (h.aviary == av)]), ("calibrated_v2", v2[v2.aviary == av])):
            rows.append(dict(left_out=av, params=src, trial=t if src.startswith("joint") else "v2", loss=g.loss.mean(),
                             loss_without_share=(g.loss - g.l_share).mean(), l_share=g.l_share.mean(), l_crnn=g.l_crnn.mean(),
                             l_bouts=g.l_bouts.mean(), l_ks=g.l_ks.mean(),
                             share=g.share.mean(), share_real=g.share_real.mean(), p99=g.p99.mean(), p99_real=g.p99_real.mean(),
                             p50=g.p50.mean(), p50_real=g.p50_real.mean()))
    t = pd.DataFrame(rows).round(3)
    t.to_csv(C.RESULTS / f"calibration_joint{SUFFIX}_loo.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["search", "tail", "loo", "beta"])
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--per", type=int, default=8)
    ap.add_argument("--extend", action="store_true", help="continue results/calibration_joint.csv with BOX_EXT")
    ap.add_argument("--of-tail", action="store_true", help="loo / beta on the S-11 history (calibration_tail.csv)")
    a = ap.parse_args()
    if a.of_tail:
        OUT, ACTS, SUFFIX = OUT_T, ACTS_T, "_tail"
    {"search": lambda: search(a.rounds, a.per, a.extend), "tail": lambda: search_tail(a.rounds, a.per), "loo": loo, "beta": beta}[a.step]()
