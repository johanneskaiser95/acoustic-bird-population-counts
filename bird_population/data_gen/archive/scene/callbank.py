#!/usr/bin/env python3
"""Stage 1 of a scene: every individual's calls, generated once and independent of how a scene arranges them.

A call is fixed by (scene seed, individual, call index): its call type (from the individual's repertoire), duration
(species' durations of that type x the individual's duration factor), voice (the individual's mean + the within spread)
and the generator's starting noise and Griffin-Lim phase all come from that key's own random stream. Adding an
individual or more calls therefore leaves every existing call as it was; a new scene layout (stage 2, compose) needs
no new generation.

    generator 'cfm_g2' etc.   learned versions (generate.py); 'cfm_ref_g2' (WP-S-09) gives each individual a vector drawn
                              in the reference encoder's space, or a voice clone of the train recording in ind.reference
                              (voice_clones())
    generator 'real'          real train snippets; one individual = one Xeno-Canto recording, its calls cycled. Quelea
                              uses it while the generator fails there (ARIA <= 0.19 vs 0.35 for real calls).
    generator 'wpe_<arm>_s<seed>_g<g>'  the models of data_gen/ (WP-E), Griffin-Lim, same per-call keys
    generator 'mix_wpe_...'   half of the positions a real train call of the call type and near voice (WP-A-02, 1:1 as G-10)

    CUDA_VISIBLE_DEVICES=0 $PY scene/callbank.py demo [--name demo] [--generator cfm_ref_g2 [--clone]]
                                                          -> data/data_gen/scenes/<name>/callbank/
    $PY scene/callbank.py check [--name demo]             individuality of the bank against real recordings with the same
                                                          number of individuals and calls -> data_gen/archive/results/callbank_check.csv
                                                          (one row block per bank name, other banks kept)
                                                          (TF on the GPU for PERCH, see workpackages/README.md)
    build(name, individuals, n_calls, generator, scene_seed) -> callbank.parquet + <individual>/<k>.wav
"""
from __future__ import annotations
import argparse, hashlib, os, sys
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import config as C, model as M, spec as S, generate as Gn, reference as R    # noqa: E402
from train import cond_tensors                                     # noqa: E402
from individuals import sample_individuals                         # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # CPU: kleine Rufbänke, wenn die GPU belegt ist
SHAPE = (1, C.F_BINS, C.T_FRAMES)


def key_rng(*key) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha256("/".join(map(str, key)).encode()).hexdigest()[:15], 16))


def plan(ind: pd.DataFrame, n_calls: int, scene_seed: int) -> pd.DataFrame:
    """call conditions, one row per (individual, k)"""
    tr = Gn.table().query("split == 'train'")
    rows = []
    for r in ind.itertuples():
        pref = np.array([getattr(r, f"p_type{t}") for t in range(C.N_TYPES)])
        durs = {t: g.duration.to_numpy() for t, g in tr[tr.species == r.species].groupby("call_type")}
        for k in range(n_calls):
            rng = key_rng(scene_seed, r.individual, k)
            ct = int(rng.choice(C.N_TYPES, p=pref / pref.sum()))
            d = float(np.clip(rng.choice(durs[ct]) * r.duration_factor, 0.06, (C.T_FRAMES - 1) * C.HOP / C.SR))
            rows.append(dict(individual=r.individual, species=r.species, k=k, call_type=ct, duration=d,
                             voice_f=float(r.voice_f * np.exp(rng.normal(0, r.voice_f_within))),
                             voice_bw=float(r.voice_bw * np.exp(rng.normal(0, r.voice_bw_within))),
                             seed=int(rng.integers(2 ** 62))))
    return pd.DataFrame(rows)


def render_learned(c: pd.DataFrame, version: str, scene_seed: int = 0, batch: int = int(os.environ.get("CALLBANK_BATCH", 64))) -> list[np.ndarray]:
    kind, g, gi = Gn.parse(version)
    net, ck = Gn.load_net(kind)
    # '_ind' model: one vector per individual, constant over its calls, from the individual's own random stream
    # '_ref' model: the same draw in the projected space, or a voice clone when the individual has a reference recording
    vec = {i: Gn.draw_individual(ck, sp, key_rng(scene_seed, i, "vector")) for i, sp in
           c.drop_duplicates("individual")[["individual", "species"]].itertuples(index=False)} if net.uses_ind else {}
    if net.ref_dim and "reference" in c and c.reference.notna().any():
        tr = Gn.table().query("split == 'train'")
        first = c.drop_duplicates("individual").dropna(subset=["reference"])
        sets = [key_rng(scene_seed, i, "reference").permutation(tr.index[tr.recording == rec].to_numpy())[:R.MAX_REF]
                for i, rec in zip(first.individual, first.reference)]
        vec.update(zip(first.individual, R.project(net, sets)))
    st = np.array([ck["stats"][s] for s in c.species])
    voice = np.stack([(np.log(c.voice_f) - st[:, 0]) / st[:, 1], (np.log(c.voice_bw) - st[:, 2]) / st[:, 3]], 1)
    out = []
    for i in range(0, len(c), batch):
        b = c.iloc[i:i + batch]
        gens = [torch.Generator().manual_seed(int(s) % 2 ** 63) for s in b.seed]
        noise = torch.stack([torch.randn(SHAPE, generator=gg) for gg in gens])
        phase = torch.stack([torch.rand(C.N_FFT // 2 + 1, C.T_FRAMES, generator=gg)
                             for gg in gens])
        sp, ct, dur, v = cond_tensors(b, voice[i:i + batch], DEV)
        on = torch.zeros(len(sp), dtype=torch.bool, device=DEV)
        iv = dict(ind=torch.from_numpy(np.stack([vec[i] for i in b.individual])).to(DEV)) if vec else {}
        with torch.no_grad(), torch.autocast(DEV.type, torch.bfloat16):
            s = M.sample(net, kind.split("_")[0], net.cond(sp, ct, dur, v, on, **iv), net.cond(sp, ct, dur, v, ~on, **iv),
                         steps=50, guidance=g, noise=noise, c_noind=net.cond(sp, ct, dur, v, on) if iv else None,
                         ind_guidance=gi).float()
        y = S.griffin_lim(s, phase0=phase).cpu().numpy()
        out += [Gn.trim(a, d) for a, d in zip(y, b.duration)]
    return out


_WPE: dict = {}


def wpe_net(tag: str):
    """a checkpoint of data_gen/work/models; its UNet takes n_sp (1 or 8), the archived one a fixed 8 and individual vectors"""
    if tag not in _WPE:
        import importlib.util
        spec = importlib.util.spec_from_file_location("wpe_model", C.ROOT / "data_gen/model.py")
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        ck = torch.load(C.ROOT / "data_gen/work/models" / tag / "best.pt", map_location=DEV, weights_only=False)
        net = m.UNet(len(ck["species"])).to(DEV)
        net.load_state_dict(ck["ema"]); net.eval()
        _WPE[tag] = (net, ck)
    return _WPE[tag]


def render_wpe(c: pd.DataFrame, version: str, batch: int = int(os.environ.get("CALLBANK_BATCH", 64))) -> list[np.ndarray]:
    """as data_gen/generate.learned (Euler, 50 steps), except that noise and phase come from each call's own key"""
    arm, seed, g = version.removeprefix("wpe_").split("_")
    guidance, out = float(g[1:]), {}
    for sp, d in c.groupby("species", sort=False):
        net, ck = wpe_net(f"{arm}_{seed}" if arm == "multi" else f"{arm}_{sp}_{seed}")
        st, sid = ck["stats"][sp], ck["species"].index(sp)
        voice = np.stack([(np.log(d.voice_f) - st[0]) / st[1], (np.log(d.voice_bw) - st[2]) / st[3]], 1)
        for i in range(0, len(d), batch):
            b = d.iloc[i:i + batch]
            gens = [torch.Generator().manual_seed(int(s) % 2 ** 63) for s in b.seed]
            x = torch.stack([torch.randn(SHAPE, generator=gg) for gg in gens]).to(DEV)
            phase = torch.stack([torch.rand(C.N_FFT // 2 + 1, C.T_FRAMES, generator=gg) for gg in gens])
            s = torch.full((len(b),), sid, device=DEV)
            ct = s * C.N_TYPES + torch.tensor(b.call_type.to_numpy(), device=DEV)
            dur = torch.tensor(np.minimum(b.duration.to_numpy() * C.SR / C.HOP, C.T_FRAMES), device=DEV).float()
            v = torch.tensor(voice[i:i + batch], device=DEV).float()
            on = torch.zeros(len(b), dtype=torch.bool, device=DEV)
            with torch.no_grad(), torch.autocast(DEV.type, torch.bfloat16):
                cc, cu = net.cond(s, ct, dur, v, on), net.cond(s, ct, dur, v, ~on)
                ts = torch.linspace(0, 1, 51)
                for t0, t1 in zip(ts[:-1], ts[1:]):
                    tt = torch.full((len(b),), float(t0), device=DEV)
                    o = net(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([cc, cu]))
                    x = x + (t1 - t0) * (o[len(b):] + guidance * (o[:len(b)] - o[len(b):]))
            y = S.griffin_lim(x.clamp(-1, 1).float(), phase0=phase).cpu().numpy()
            out.update({k: Gn.trim(a, dd) for k, a, dd in zip(b.index, y, b.duration)})
    return [out[k] for k in c.index]


def render_mix(c: pd.DataFrame, version: str, scene_seed: int) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """half of the positions (by each call's key) keep the generated call, the others take a real train call of the same call type,
    one of the 20 nearest in voice. Real calls come from the pool the counters trained on; see prereg.json for how that is read."""
    tr = Gn.table().query("split == 'train'")
    real = np.array([key_rng(scene_seed, r.individual, r.k, "mix").uniform() < 0.5 for r in c.itertuples()])
    gen = dict(zip(c.index[~real], render_wpe(c[~real], version.removeprefix("mix_"))))
    c = c.copy()
    for r in c[real].itertuples():
        t = tr[(tr.species == r.species) & (tr.call_type == r.call_type)]
        d = (np.log(t.voice_f) - np.log(r.voice_f)) ** 2 + (np.log(t.voice_bw) - np.log(r.voice_bw)) ** 2
        near = d.nsmallest(20).index.to_numpy()
        pick = int(key_rng(scene_seed, r.individual, r.k, "pick").choice(near))
        c.loc[r.Index, ["duration", "voice_f", "voice_bw"]] = [float(tr.duration[pick]), float(tr.voice_f[pick]), float(tr.voice_bw[pick])]
        gen[r.Index] = Gn.trim(Gn.waves(np.array([pick])).numpy()[0], float(tr.duration[pick]))
    return c, [gen[k] for k in c.index]


def voice_clones(ind: pd.DataFrame, scene_seed: int) -> pd.DataFrame:
    """each individual clones one train recording with >= 5 calls (distinct per species): reference = its calls, voice =
    the recording's mean voice, so the 2-d voice and the reference do not contradict each other"""
    tr = Gn.table().query("split == 'train'")
    out = []
    for sp, g in ind.groupby("species", sort=False):
        t = tr[tr.species == sp]
        n = t.recording.value_counts()
        recs = key_rng(scene_seed, sp, "references").permutation(sorted(n[n >= 5].index))[:len(g)]
        m = t[t.recording.isin(recs)].groupby("recording")[["voice_f", "voice_bw"]].agg(lambda x: float(np.exp(np.log(x).mean())))
        out.append(g.assign(reference=recs, voice_f=m.voice_f[recs].to_numpy(), voice_bw=m.voice_bw[recs].to_numpy()))
    return pd.concat(out).loc[ind.index]


def render_real(ind: pd.DataFrame, n_calls: int, scene_seed: int) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """one individual = one train recording with >= 5 calls, drawn without replacement per species"""
    tr = Gn.table().query("split == 'train'")
    rows, ys = [], []
    for sp, g in ind.groupby("species"):
        t = tr[tr.species == sp]
        n = t.recording.value_counts()
        recs = sorted(n[n >= 5].index)
        pick = key_rng(scene_seed, sp, "recordings").permutation(recs)[:len(g)]
        for r, rec in zip(g.itertuples(), pick):
            calls = t[t.recording == rec].sort_values("path")
            for k in range(n_calls):
                c = calls.iloc[k % len(calls)]
                rows.append(dict(individual=r.individual, species=sp, k=k, call_type=int(c.call_type), duration=float(c.duration),
                                 voice_f=float(c.voice_f), voice_bw=float(c.voice_bw), seed=-1, recording=rec))
                ys.append(Gn.trim(Gn.waves(np.array([c.name])).numpy()[0], c.duration))
    return pd.DataFrame(rows), ys


def build(name: str, ind: pd.DataFrame, n_calls: int, generator: str, scene_seed: int) -> pd.DataFrame:
    root = C.WORK / "scenes" / name / "callbank"
    if generator == "real":
        c, ys = render_real(ind, n_calls, scene_seed)
    elif generator.startswith("wpe_"):
        c = plan(ind, n_calls, scene_seed)
        ys = render_wpe(c, generator)
    elif generator.startswith("mix_"):
        c, ys = render_mix(plan(ind, n_calls, scene_seed), generator, scene_seed)
    else:
        c = plan(ind, n_calls, scene_seed)
        if "reference" in ind:
            c = c.merge(ind[["individual", "reference"]], on="individual", how="left")
        ys = render_learned(c, generator, scene_seed)
    c = c.assign(generator=generator, path=[f"{r.individual}/{r.k:04d}.wav" for r in c.itertuples()])
    for r, y in zip(c.itertuples(), ys):
        p = root / r.path
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, y.astype(np.float32), C.SR)
    old = root / "callbank.parquet"
    if old.exists():
        prev = pd.read_parquet(old)
        c = pd.concat([prev[~prev.individual.isin(c.individual)], c], ignore_index=True)
    c.to_parquet(old, index=False)
    return c


DEMO = {"flamingo": dict(n=10, generator="cfm_g2"), "hadada": dict(n=4, generator="cfm_g2"), "quelea": dict(n=5, generator="real")}


def demo(name: str = "demo", n_calls: int = 20, scene_seed: int = 7, clone: bool = False) -> None:
    for sp, d in DEMO.items():
        ind = sample_individuals(sp, d["n"], seed=scene_seed)
        ind = voice_clones(ind, scene_seed) if clone and d["generator"] != "real" else ind
        c = build(name, ind, n_calls, d["generator"], scene_seed)
        print(f"  {name} {sp}: {d['n']} individuals x {n_calls} calls ({d['generator']})", flush=True)


def ratio(x: np.ndarray, groups: np.ndarray) -> float:
    """sd of the group means / pooled sd inside the groups (as individuals.measure)"""
    d = pd.DataFrame({"x": x, "g": groups})
    m = d.groupby("g").x
    within = np.sqrt((m.var(ddof=1) * (m.size() - 1)).sum() / (len(d) - d.g.nunique()))
    return float(m.mean().std() / within)


def cos_ratio(e: np.ndarray, groups: np.ndarray) -> float:
    """mean cosine distance between calls of different individuals / of the same individual"""
    e = e / np.linalg.norm(e, axis=1, keepdims=True)
    d = 1 - e @ e.T
    same = groups[:, None] == groups[None, :]
    off = ~np.eye(len(e), dtype=bool)
    return float(d[~same].mean() / d[same & off].mean())


def check(name: str = "demo") -> pd.DataFrame:
    import os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    from prepare import describe
    from perch_hoplite.zoo import model_configs
    import tensorflow as tf
    perch = model_configs.load_model_by_name("perch_v2_gpu" if tf.config.list_physical_devices("GPU") else "perch_v2_cpu")

    def embed(ys):
        x = np.stack([np.pad(y, (0, 5 * C.SR))[:5 * C.SR] for y in ys])
        return np.vstack([np.asarray(perch.batch_embed(x[k:k + 32, None, :]).embeddings).reshape(-1, 1536) for k in range(0, len(x), 32)])

    def canvas(y):
        out = np.zeros(C.CANVAS, np.float32); out[:min(len(y), C.CANVAS)] = y[:C.CANVAS]; return out

    root = C.WORK / "scenes" / name / "callbank"
    c = pd.read_parquet(root / "callbank.parquet")
    tr = Gn.table().query("split == 'train'")
    rows = []
    for sp, g in c.groupby("species"):
        ys = [sf.read(root / p, dtype="float32")[0] for p in g.path]
        f = np.log([describe(canvas(y))["voice_f"] for y in ys])
        n_ind, n_calls = g.individual.nunique(), int(g.groupby("individual").size().min())
        # the same design from real recordings: n_ind random recordings with >= n_calls calls, n_calls each
        t = tr[tr.species == sp]
        vc = t.recording.value_counts()
        recs = key_rng("check", sp).permutation(sorted(vc[vc >= n_calls].index))[:n_ind]
        rr = pd.concat([t[t.recording == r].head(n_calls) for r in recs])
        ry = [Gn.trim(w, d) for w, d in zip(Gn.waves(rr.index.to_numpy()).numpy(), rr.duration)]
        rf = np.log(rr.voice_f.to_numpy())
        rows.append(dict(bank=name, species=sp, generator=g.generator.iloc[0], individuals=n_ind, calls_each=n_calls,
                         voice_ratio=ratio(f, g.individual.to_numpy()), real_voice_ratio=ratio(rf, rr.recording.to_numpy()),
                         voice_followed=float(np.corrcoef(f, np.log(g.voice_f))[0, 1]) if g.generator.iloc[0] != "real" else np.nan,
                         perch_ratio=cos_ratio(embed(ys), g.individual.to_numpy()),
                         real_perch_ratio=cos_ratio(embed(ry), rr.recording.to_numpy())))
    r = pd.DataFrame(rows).round(3)
    out = C.RESULTS / "callbank_check.csv"
    old = pd.read_csv(out) if out.exists() else r.iloc[:0]
    pd.concat([old[old.bank != name], r], ignore_index=True).to_csv(out, index=False)
    print(r.to_string(index=False))
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["demo", "check"])
    ap.add_argument("--name", default="demo")
    ap.add_argument("--generator", default=None, help="override the learned generator of the demo (e.g. cfm_ref_g2)")
    ap.add_argument("--clone", action="store_true", help="'_ref' generator: individuals clone train recordings")
    a = ap.parse_args()
    if a.generator:
        for d in DEMO.values():
            d["generator"] = a.generator if d["generator"] != "real" else "real"
    demo(a.name, clone=a.clone) if a.step == "demo" else check(a.name)
