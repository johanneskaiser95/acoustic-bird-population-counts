#!/usr/bin/env python3
"""Stage 2 of a scene: individuals (S-01) + call bank (S-03) + bout model (S-04) -> a virtual aviary in corpus form.

Everything a scene does is in its YAML config (scene/configs/<name>.yaml); the composer adds no choices of its own:
    schedule     the clip times of a real aviary (file names rec_d<day>_<hh_mm_ss>.wav, 2.75 s each), optionally
                 cut to hours and thinned (stride), so the duty cycle is the corpus' and not invented
    species      per species: n, individual spreads, activity a, bout rate lam, bout_scale (XC bouts are censored),
                 episodes (clustered calling, hadada in S-04), synchrony (chorus events: each bird joins with
                 probability 'fraction', jittered) -- S-04 showed independent birds cannot reproduce real aviaries;
                 bed (calls_per_bird_h, level_db relative to the bird): quiet calls outside bouts, the flock sound
                 S-06 found missing (marked bed=True in calls.parquet, counted in the clip truth like any call);
                 murmur (calls_per_bird_min, level_db, lowpass_hz): dense, quiet, low-passed calls, the distant flock
                 sound of S-08 (marked murmur=True, kept out of the clip's countable calls, counted in murmur_calls);
                 texture (kappa, level_db): real empty-positive flock sound of dev_aviary_2/4 in a clip with probability
                 1 - exp(-kappa * n) -- ARIA hears it, the counter counts nothing (S-08); pool/exclude (S-10): another
                 texture folder, and aviaries whose clips must not be used (the calibration target itself)
                 callbank: the name of a scene whose bank is reused instead of generating one (S-10)
                 profile: 24 hourly factors (max 1) that thin bout starts, chorus entries and texture presence by the
                 clock hour, so lam_per_h, chorus_per_h and kappa are the peak hour's (S-10 day profile);
                 texture.profile overrides it for the texture (S-11)
    background   dev-aviary clips without any generator species, one per clip, fixed by the clip index
Calls are taken from the bank cyclically per individual (call k mod bank size), so one bank serves any duration.

    CUDA_VISIBLE_DEVICES=0 $PY scene/compose.py scene/configs/demo.yaml
    -> data/data_gen/scenes/<name>/aviaries/<aviary>/<day>/*.wav, aviary_config.json, ground_truth.csv,
       calls.parquet (one row per call), clips.parquet (true calls, individuals, overlap per clip), config.yaml + sha256
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, yaml

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import config as C                                                  # noqa: E402
import sequence as Q                                                # noqa: E402
from individuals import sample_individuals                          # noqa: E402

CLIP_S = 2.75
CLIP = int(CLIP_S * C.SR)
SCI = {"flamingo": ("Greater Flamingo", "Phoenicopterus roseus"), "quelea": ("Red-billed Quelea", "Quelea quelea"),
       "hadada": ("Hadada Ibis", "Bostrychia hagedash")}


def schedule(cfg: dict) -> pd.DataFrame:
    s = cfg["schedule"]
    sp = s.get("species", "flamingo")
    d = pd.read_parquet(Q.ABL / Q.ABL_NAME.get(sp, sp) / f"{s['aviary']}.parquet")   # generator or ablation species name
    d = d[(d.segment.astype(str) == "0") & d.day.isin(s["days"])].copy()
    h0, h1 = s.get("hours", [0, 24])
    d = d[(d.start.dt.hour >= h0) & (d.start.dt.hour < h1)].sort_values("start").iloc[::s.get("stride", 1)]
    t0 = d.start.min().normalize()
    return pd.DataFrame({"file": d.file.to_numpy(), "day": d.day.to_numpy(), "t": (d.start - t0).dt.total_seconds().to_numpy()})


def poisson_times(rng, rate_per_h: float, t0: float, t1: float) -> np.ndarray:
    return np.sort(rng.uniform(t0, t1, rng.poisson(rate_per_h / 3600 * (t1 - t0))))


def calls(cfg: dict, sched: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    from callbank import build
    rng = np.random.default_rng(cfg["seed"])
    t0, t1 = sched.t.min(), sched.t.max() + CLIP_S
    rows, inds = [], []
    for sp, sc in cfg["species"].items():
        p = json.loads((HERE / f"sequence_{sp}.json").read_text())
        icfg = {**sc.get("individuals", {}), "a": sc.get("a", [0.3, 0.9])}
        ind = sample_individuals(sp, sc["n"], icfg, seed=cfg["seed"])
        gen = sc.get("generator", cfg.get("generator", "cfm_g2"))
        if sc.get("callbank"):   # S-10: a bank built once (scene name) and shared, its individuals a superset of these
            shared = C.WORK / "scenes" / sc["callbank"] / "callbank"
            bank = pd.read_parquet(shared / "callbank.parquet")
            bank = bank[bank.individual.isin(ind.individual)].assign(path=lambda b: [str(shared / x) for x in b.path])
        else:
            bank = build(cfg["name"], ind, sc.get("calls_per_individual", 40), gen, cfg["seed"])
        size = bank.groupby("individual").size()
        syn = sc.get("synchrony", {})
        prof = np.asarray(sc["profile"], float) if "profile" in sc else None   # S-10: 24 hourly factors, peak = 1
        keep = (lambda t: prof[(np.asarray(t) // 3600).astype(int) % 24]) if prof is not None else None
        chorus = poisson_times(rng, syn.get("chorus_per_h", 0.0), t0, t1)
        if keep is not None:
            chorus = chorus[rng.uniform(size=len(chorus)) < keep(chorus)]
        ep = sc.get("episodes")
        episodes = None
        if ep:
            st = poisson_times(rng, ep["per_h"], t0, t1)
            episodes = np.c_[st, st + ep["length_s"]]
        for r in ind.itertuples():
            joins = chorus[rng.uniform(size=len(chorus)) < syn.get("fraction", 0.0)]
            joins = joins + rng.normal(0, syn.get("jitter_s", 0.5), len(joins))
            e = Q.events(r._asdict(), t0, t1, p, rng, sc.get("lam_per_h", p["lam_bouts_per_bird_h"]),
                         bout_scale=sc.get("bout_scale", 1.0), episodes=episodes, extra_starts=joins, keep=keep)
            bed = sc.get("bed")
            if bed:   # S-06: real flocks keep ARIA busy between bouts; quiet calls scattered in time, outside any bout
                tb = np.sort(rng.uniform(t0, t1, rng.poisson(bed["calls_per_bird_h"] / 3600 * (t1 - t0))))
                pref = np.array([getattr(r, f"p_type{t}") for t in range(C.N_TYPES)])
                e = pd.concat([e.assign(bed=False), pd.DataFrame({"onset_s": tb, "call_type": rng.choice(C.N_TYPES, len(tb), p=pref / pref.sum()),
                                                                  "bout": -1, "bed": True})], ignore_index=True)
            else:
                e = e.assign(bed=False)
            mur = sc.get("murmur")
            if mur:   # S-08: distant flock sound -- dense, quiet, low-passed calls; ARIA hears it, the counter finds no calls
                tm = np.sort(rng.uniform(t0, t1, rng.poisson(mur["calls_per_bird_min"] / 60 * (t1 - t0))))
                e = pd.concat([e.assign(murmur=False), pd.DataFrame({"onset_s": tm, "call_type": 0, "bout": -2, "bed": False,
                                                                     "murmur": True})], ignore_index=True)
            else:
                e = e.assign(murmur=False)
            k = np.arange(len(e)) % size[r.individual]
            b = bank[bank.individual == r.individual].set_index("k")
            e = e.assign(individual=r.individual, species=sp, k=k, path=b.path.reindex(k).to_numpy(),
                         duration=b.duration.reindex(k).to_numpy(),
                         level_db=r.level_db + np.where(e.bed, (bed or {}).get("level_db", 0.0), 0.0)
                         + np.where(e.murmur, (mur or {}).get("level_db", 0.0), 0.0),
                         lowpass_hz=np.where(e.murmur, (mur or {}).get("lowpass_hz", 0.0), 0.0))
            rows.append(e)
        inds.append(ind.assign(generator=gen))
    c = pd.concat(rows, ignore_index=True).sort_values("onset_s").reset_index(drop=True)
    c["offset_s"] = c.onset_s + c.duration
    return c, pd.concat(inds, ignore_index=True)


def backgrounds(n: int, seed: int) -> list[str]:
    b = pd.read_csv(C.XC / "background/background.csv")
    named = "|".join(C.SPECIES[s].lower() for s in C.SPECIES)
    b = b[~b.species_present.fillna("").str.lower().str.contains(named)]
    return list(b.path.sample(n, replace=True, random_state=seed))


_LP: dict = {}


def _lowpass(path, c, hz):
    """per worker cache: a murmur call is reused often, filtering it once is enough"""
    from scipy.signal import butter, sosfilt
    k = (str(path), hz)
    if k not in _LP:
        _LP[k] = sosfilt(butter(4, hz, fs=C.SR, output="sos"), c).astype(np.float32)
    return _LP[k]


def _render(job):
    dst, bg, level_bg, items, bank_root, tex = job
    y, _ = sf.read(C.XC / bg, dtype="float32")
    x = np.resize(y if y.ndim == 1 else y.mean(1), CLIP)
    x = x * (C.REF_RMS * 10 ** (level_bg / 20) / (np.sqrt(np.mean(x ** 2)) + 1e-9))
    for path, level in tex:                                              # real flock-sound texture, already RMS-normalised
        t, _ = sf.read(path, dtype="float32")
        x += np.resize(t, CLIP) * 10 ** (level / 20)
    for path, off, level, lp in items:                                   # off: call onset relative to the clip
        c, _ = sf.read(bank_root / path, dtype="float32")
        c = (_lowpass(path, c, lp) if lp > 0 else c) * 10 ** (level / 20)
        a, b = int(round(off * C.SR)), int(round(off * C.SR)) + len(c)
        lo, hi = max(a, 0), min(b, CLIP)
        if hi > lo:
            x[lo:hi] += c[lo - a:hi - a]
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, np.clip(x, -1, 1).astype(np.float32), C.SR)


def compose(cfg_path: Path) -> Path:
    cfg = yaml.safe_load(cfg_path.read_text())
    root = C.WORK / "scenes" / cfg["name"]
    av = cfg.get("aviary", f"{cfg['name']}_aviary")
    out = root / "aviaries"
    shutil.rmtree(out, ignore_errors=True)
    sched = schedule(cfg)
    c, ind = calls(cfg, sched)
    t = sched.t.to_numpy()
    # every call that overlaps a clip, with its share inside the clip (a call cut by the clip edge counts partly)
    jobs, rows, bgs = [], [], backgrounds(len(sched), cfg["seed"])
    # S-08 'texture': real empty-positive flock sound (scene/flocknoise.py textures), present in a clip with probability
    # 1 - exp(-kappa * n), so its share of clips grows with the population and saturates
    trng, tex_of = np.random.default_rng(cfg["seed"] + 1), [[] for _ in range(len(sched))]
    for sp, sc in cfg["species"].items():
        tx = sc.get("texture")
        if tx:
            pool = sorted((C.WORK / "texture" / tx.get("pool", sp)).glob("*.wav"))
            pool = [q for q in pool if not q.name.startswith(tuple(f"{a}__" for a in tx.get("exclude", [])))]   # S-10: no own-aviary texture
            prof = tx.get("profile", sc.get("profile"))                 # S-11: the texture may follow its own day profile
            hf = np.asarray(prof, float)[(sched.t.to_numpy() // 3600).astype(int) % 24] if prof is not None else 1.0
            on = trng.uniform(size=len(sched)) < 1 - np.exp(-tx["kappa"] * sc["n"] * hf)
            for i in np.flatnonzero(on):
                tex_of[i].append((str(pool[trng.integers(len(pool))]), float(tx["level_db"])))
    on, off = c.onset_s.to_numpy(), c.offset_s.to_numpy()
    for i, (f, day, s) in enumerate(sched.itertuples(index=False)):
        m = np.flatnonzero((off > s) & (on < s + CLIP_S))
        g_all = c.iloc[m]
        jobs.append((str(out / av / day / f), bgs[i], cfg.get("background", {}).get("level_db", -6.0),
                     list(zip(g_all.path, g_all.onset_s - s, g_all.level_db, g_all.lowpass_hz)), root / "callbank", tex_of[i]))
        mur_n = int(g_all.murmur.sum())
        g = g_all[~g_all.murmur]                                             # murmur is sound, not countable calls
        inside = (np.minimum(g.offset_s, s + CLIP_S) - np.maximum(g.onset_s, s)) / g.duration
        grid = np.linspace(s, s + CLIP_S, 56)
        overlap = int(max(((g.onset_s.to_numpy()[:, None] <= grid) & (g.offset_s.to_numpy()[:, None] > grid)).sum(0).max(initial=0), 0)) if len(g) else 0
        rows.append(dict(file=f, day=day, start_s=s, calls=float(inside.sum()), onsets=int(((g.onset_s >= s) & (g.onset_s < s + CLIP_S)).sum()),
                         individuals=g.individual.nunique(), max_overlap=overlap, murmur_calls=mur_n, texture=len(tex_of[i]),
                         **{f"calls_{sp}": float(inside[g.species == sp].sum()) for sp in cfg["species"]}))
    with ProcessPoolExecutor(int(os.environ.get("COMPOSE_WORKERS", 24))) as pool:   # fewer next to ARIA (BirdNET is CPU)
        list(pool.map(_render, jobs, chunksize=64))
    pd.DataFrame(rows).to_parquet(root / "clips.parquet", index=False)
    c.to_parquet(root / "calls.parquet", index=False)
    ind.to_parquet(root / "individuals.parquet", index=False)
    days = sorted(sched.day.unique())
    (out / "aviary_config.json").write_text(json.dumps({av: {
        "day_mapping": {d: f"2025-01-{int(d[1:]):02d}" for d in days},
        "target_species": [SCI[sp][0] for sp in cfg["species"]], "n_files": len(sched)}}, indent=1))
    pd.DataFrame([dict(aviary_id=av, common_name=SCI[sp][0], scientific_name=SCI[sp][1], count=sc["n"], is_target=1)
                  for sp, sc in cfg["species"].items()]).to_csv(out / "ground_truth.csv", index=False)
    (root / "config.yaml").write_text(cfg_path.read_text())
    (root / "config.sha256").write_text(hashlib.sha256(cfg_path.read_bytes()).hexdigest())
    print(f"  {cfg['name']}: {len(sched)} clips, {len(c)} calls from {len(ind)} individuals, "
          f"positive clips {np.mean([r['calls'] > 0 for r in rows]):.2f}", flush=True)
    return root


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    compose(ap.parse_args().config)
