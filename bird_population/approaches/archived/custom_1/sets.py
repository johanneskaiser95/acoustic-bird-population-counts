#!/usr/bin/env python3
"""Fixed synthetic aviaries (WP-401) and every stage-2 number measured on them (WP-402-406).

All counters are compared on the same sets. A set is stored as its composition --
individuals, snippet and background paths, channel, render seed -- never as audio;
render() rebuilds the audio bit for bit. `val` picks parameters, `test` only reports.
Both draw from the XC val pool (merge_sessions, unseen by the encoder), so they share
individuals and differ in draws; `test_inat` (iNaturalist recordings) shares nothing
with training or val. Calls are drawn without replacement (synth.draw_calls).

Windows are cut like count.py's (event +- count.SEG pad_s): that is what a counter
sees on a real aviary. The encoder was trained on uncut windows (README, Risiken).

Conditions (WP-406) perturb the test sets: label noise (flock = one label holds a second
recording, duplicate = one recording split into two labels) at rate r, and impure
windows at the WP-203 rate (wp203: 39 % two-voice windows + 35 % non-target windows;
voice2: a second voice in 74 % of windows), see synth.P_OVERLAP.

    ./sets.py make --species hadada                  -> results/hadada/synthetic_sets_*.json
    ./sets.py embed --species hadada --runs DIR ...  -> DIR/sets_emb/<cond>.npz
    ./sets.py calibrate --species hadada --run DIR   -> DIR/cluster.json, cluster_grid.csv (WP-402/406)
    ./sets.py report --species hadada --run DIR      -> DIR/estimates.csv + the WP-402-406 tables
    ./sets.py coverage --species hadada              -> results/hadada/coverage*.csv, chao1_check.csv (WP-405)
"""
from __future__ import annotations
import argparse, json, os, sys, zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
import config as C
import cluster
from synth import NONTARGET_PER_CALL, P_OVERLAP, Pool, draw_calls, random_channel, render_item

N_GRID = {"hadada": [1, 2, 3, 4, 5, 6, 8, 10, 15, 20], "flamingo": [1, 2, 5, 10, 20, 50, 100, 150, 200, 250]}
PER_N = 20
SPLITS = {"val": 0, "test": 1, "test_inat": 2}
ACT_N, ACT_MED = {"hadada": 5, "flamingo": 50}, [1, 2, 5, 10, 20]                   # WP-404
NOISE_R = [0.1, 0.3]
CONTAM = {"none": 0.0, "wp203": P_OVERLAP, "voice2": 0.74}
MAX_CALLS = 512


def trim_s(species: str) -> float | None:
    from count import SEG
    return SEG[species]["pad_s"]


def rel(p) -> str:
    return os.path.relpath(p, C.DATA)


def pool(species: str, split: str) -> Pool:
    if split == "test_inat":
        from reference_encoders import portal_pool
        return portal_pool(species)
    return Pool.build(species, "val", merge_sessions=True)


def compose(p: Pool, n_ind: int, rng: np.random.Generator, med: float | None = None) -> dict:
    items = draw_calls(p, n_ind, rng, med)
    if len(items) > MAX_CALLS:
        items = [items[j] for j in rng.choice(len(items), MAX_CALLS, replace=False)]
    ch = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for k, v in random_channel(rng).items()}
    its = [dict(kind="call", ind=i, voice=i, path=rel(q), bg=rel(p.backgrounds[rng.integers(len(p.backgrounds))]))
           for i, q in items]
    return dict(n_ind=n_ind, n_true=len({i for i, _ in items}), channel=ch, render_seed=int(rng.integers(2 ** 31)),
                items=its)


def make(species: str):
    out = C.RESULTS / species
    for split, k in SPLITS.items():
        p = pool(species, split)
        sets = [dict(id=f"{split}_N{n:03d}_{i:02d}", **compose(p, n, np.random.default_rng([401, k, n, i])))
                for n in N_GRID[species] for i in range(PER_N)]
        write(out / f"synthetic_sets_{split}.json", species, split, sets)
    p = pool(species, "val")
    sets = [dict(id=f"activity_med{m:02d}_{i:02d}", med=m, **compose(p, ACT_N[species], np.random.default_rng([404, m, i]), m))
            for m in ACT_MED for i in range(PER_N)]
    write(out / "synthetic_sets_activity.json", species, "activity", sets)


def write(path: Path, species: str, split: str, sets: list[dict]):
    json.dump(dict(species=species, split=split, pool="iNat (portal_pool)" if split == "test_inat" else "XC val, merge_sessions",
                   win_s=C.SPECIES[species]["win_s"], trim_s=trim_s(species), sets=sets), open(path, "w"), indent=1)
    n = [len(s["items"]) for s in sets]
    print(f"{path.name}: {len(sets)} sets, calls/set median {np.median(n):.0f} (max {max(n)})", flush=True)


def load_sets(species: str, split: str) -> dict:
    return json.load(open(C.RESULTS / species / f"synthetic_sets_{split}.json"))


# ---- perturbations (WP-406) ---------------------------------------------------------------------------
def cond_key(split: str, noise: str = "none", r: float = 0.0, contam: str = "none") -> str:
    return f"{split}__{noise}{r:g}__{contam}"


def parse(key: str) -> tuple[str, str, float, str]:
    split, nr, contam = key.split("__")
    noise = nr.rstrip("0123456789.")
    return split, noise, float(nr[len(noise):]), contam


def perturb(s: dict, p: Pool, noise: str, r: float, contam: str) -> dict:
    """Label noise first (which labels exist), then impure windows (what the segmenter hands over)."""
    if noise == "none" and contam == "none":
        return s
    rng = np.random.default_rng([406, zlib.crc32(s["id"].encode()), zlib.crc32(f"{noise}{r}{contam}".encode())])
    items = [dict(it) for it in s["items"]]
    bg = lambda: rel(p.backgrounds[rng.integers(len(p.backgrounds))])
    inds = sorted({it["ind"] for it in items})
    if noise == "flock":                                                             # label i holds a 2nd recording
        spare = [i for i in p.calls if i not in inds]
        spare = [spare[j] for j in rng.permutation(len(spare))]
        for i in inds:
            if rng.random() < r and spare:
                e, k = spare.pop(), sum(it["ind"] == i for it in items)
                items += [dict(kind="call", ind=i, voice=e, path=rel(q), bg=bg())
                          for q in rng.choice(p.calls[e], min(k, len(p.calls[e])), replace=False)]
    elif noise == "duplicate":                                                       # one recording, two labels
        for i in inds:
            mine = [j for j, it in enumerate(items) if it["ind"] == i]
            if len(mine) >= 2 and rng.random() < r:
                for j in rng.permutation(mine)[:len(mine) // 2]:
                    items[j]["ind"] = i + "#b"
    if contam != "none":
        calls = list(items)
        for it in calls:
            if rng.random() < CONTAM[contam]:                                        # second voice from the aviary
                others = [x for x in calls if x["voice"] != it["voice"]] or [x for x in calls if x["path"] != it["path"]] or [it]
                q = others[rng.integers(len(others))]
                it.update(kind="overlap", partner=q["path"], gain_db=float(rng.uniform(-6, 0)))
        if contam == "wp203":
            x = NONTARGET_PER_CALL * len(calls)
            items += [dict(kind="nontarget", ind="", voice="", src=bg(), bg=bg(), dur_s=float(rng.uniform(0.2, 0.8)))
                      for _ in range(int(x) + (rng.random() < x - int(x)))]
    return dict(s, items=items, n_true=len({it["ind"] for it in items if it["ind"]}),
                render_seed=int(rng.integers(2 ** 31)))


def condition(species: str, key: str) -> list[dict]:
    split, noise, r, contam = parse(key)
    raw = load_sets(species, split)["sets"]
    if noise == "none" and contam == "none":
        return raw
    p = pool(species, split)
    return [perturb(s, p, noise, r, contam) for s in raw]


def render(s: dict, n: int, trim: float | None) -> np.ndarray:
    rng = np.random.default_rng(s["render_seed"])
    return np.stack([render_item(it, s["channel"], n, rng, trim) for it in s["items"]])


def _render(job):
    return render(*job)


# ---- embeddings ------------------------------------------------------------------------------------
MAIN_CONDS = ([cond_key("val"), cond_key("val", contam="wp203"), cond_key("test"), cond_key("test", contam="wp203"),
               cond_key("test", contam="voice2"), cond_key("test_inat"), cond_key("test_inat", contam="wp203"),
               cond_key("activity")]
              + [cond_key("test", nz, r, c) for nz in ("flock", "duplicate") for r in NOISE_R for c in CONTAM])
SEED_CONDS = MAIN_CONDS[:4]


def emb_path(run: Path, key: str) -> Path:
    return Path(run) / "sets_emb" / f"{key}.npz"


def embed_conditions(species: str, runs: list[Path], keys: list[str], workers: int = 12):
    from train import embed, load_encoder
    n, tr = int(C.SPECIES[species]["win_s"] * C.SR), trim_s(species)
    for key in keys:
        todo = [r for r in runs if not emb_path(r, key).exists()]
        if not todo:
            continue
        encs = {r: load_encoder(species, Path(r) / "encoder.pt") for r in todo}
        sets = condition(species, key)
        out = {r: [] for r in todo}
        with ProcessPoolExecutor(workers) as ex:
            for w in ex.map(_render, [(s, n, tr) for s in sets], chunksize=2):
                for r, enc in encs.items():
                    out[r].append(embed(enc, w, bs=64))
        for r in todo:
            emb_path(r, key).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(emb_path(r, key), emb=np.concatenate(out[r]).astype(np.float16),
                                off=np.cumsum([0] + [len(e) for e in out[r]]), ids=np.array([s["id"] for s in sets]),
                                n_true=np.array([s["n_true"] for s in sets]), n_ind=np.array([s["n_ind"] for s in sets]),
                                med=np.array([s.get("med", np.nan) for s in sets], float),
                                ind=np.array([it["ind"] for s in sets for it in s["items"]]),
                                kind=np.array([it["kind"] for s in sets for it in s["items"]]))
        print(f"{key}: {len(sets)} sets, {sum(len(s['items']) for s in sets)} windows -> {len(todo)} runs", flush=True)


def load_emb(run: Path, key: str) -> tuple[list[np.ndarray], pd.DataFrame]:
    z = np.load(emb_path(run, key))
    e = z["emb"].astype(np.float32)
    e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-12                          # float16 round trip
    sets = [e[a:b] for a, b in zip(z["off"][:-1], z["off"][1:])]
    meta = pd.DataFrame(dict(set_id=z["ids"], n_true=z["n_true"], n_ind=z["n_ind"], med=z["med"],
                             n_calls=[len(x) for x in sets]))
    return sets, meta


# ---- counting methods --------------------------------------------------------------------------------
COUNTERS = {"set_counter": "counter.pt", "set_counter_contam": "counter_contam.pt"}


def counters(run: Path) -> dict:
    """Set counters present in run -> callable(e) -> float."""
    import torch
    from model import SetCounter
    from train import DEV
    out = {}
    for name, f in COUNTERS.items():
        if (Path(run) / f).exists():
            net = SetCounter().to(DEV)
            net.load_state_dict(torch.load(Path(run) / f, map_location=DEV)); net.eval()

            @torch.no_grad()
            def one(e, net=net):
                return float(torch.exp(net(torch.from_numpy(np.ascontiguousarray(e, np.float32))[None].to(DEV)))) if len(e) else 0.0
            out[name] = one
    return out


def _grid(job):
    fn, grid, e = job
    return [cluster.METHODS[fn][0](e, g) for g in grid]


def grid_table(sets: list[np.ndarray], meta: pd.DataFrame, workers: int = 12) -> pd.DataFrame:
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for fn, (_, grid) in cluster.METHODS.items():
            for (i, m), est in zip(meta.iterrows(), ex.map(_grid, [(fn, grid, e) for e in sets], chunksize=4)):
                rows += [dict(set_id=m.set_id, n_true=m.n_true, fn=fn, param=float(g), estimate=v) for g, v in zip(grid, est)]
    return pd.DataFrame(rows)


def calibrate(species: str, run: Path):
    """WP-402: each clustering method's one parameter by MAE on the clean val sets; WP-406 variant
    *_contam: the same on val sets with WP-203 impurity (what count.py actually hands over)."""
    fitted, tabs = {}, []
    for tag, key in (("", cond_key("val")), ("_contam", cond_key("val", contam="wp203"))):
        g = grid_table(*load_emb(run, key)).assign(cond=key)
        tabs.append(g)
        g["ae"] = (g.estimate - g.n_true).abs()
        mae = g.groupby(["fn", "param"]).ae.mean().reset_index()
        for fn, m in mae.groupby("fn", sort=False):
            b = m.loc[m.ae.idxmin()]
            fitted[fn + tag] = dict(fn=fn, param=float(b.param), calibration=key, synthetic_val_mae=round(float(b.ae), 3))
            print(f"{fn + tag:24s} param {b.param:.3f}  val MAE {b.ae:.2f}", flush=True)
    json.dump(fitted, open(Path(run) / "cluster.json", "w"), indent=2)
    pd.concat(tabs).to_csv(Path(run) / "cluster_grid.csv", index=False)


def _apply(job):
    fitted, e = job
    return [cluster.METHODS[v["fn"]][0](e, v["param"]) for v in fitted.values()]


def estimates(species: str, run: Path, keys: list[str], workers: int = 12) -> pd.DataFrame:
    """Every method of the run on every set of the given conditions -> DIR/estimates.csv (long)."""
    run = Path(run)
    fitted = json.load(open(run / "cluster.json"))
    names, nets, rows = list(fitted), counters(run), []
    for key in keys:
        if not emb_path(run, key).exists():
            continue
        sets, meta = load_emb(run, key)
        with ProcessPoolExecutor(workers) as ex:
            cl = list(ex.map(_apply, [(fitted, e) for e in sets], chunksize=4))
        nn_ = {k: [f(e) for e in sets] for k, f in nets.items()}
        split, noise, r, contam = parse(key)
        for i, m in meta.iterrows():
            base = dict(cond=key, split=split, noise=noise, r=r, contam=contam, set_id=m.set_id, n_true=m.n_true,
                        n_ind=m.n_ind, med=m.med, n_calls=m.n_calls)
            rows += [dict(base, method=k, estimate=v) for k, v in zip(names, cl[i])]
            rows += [dict(base, method=k, estimate=round(v[i], 3)) for k, v in nn_.items()]
    t = pd.DataFrame(rows)
    t["err"] = t.estimate - t.n_true
    t.to_csv(run / "estimates.csv", index=False)
    return t


# ---- reports ----------------------------------------------------------------------------------------
LABEL = "explorativ (Tor 1 grenzwertig)"


def curves(t: pd.DataFrame, run: Path):
    """WP-402/403: MAE, relative error and bias per N; N* = smallest N with median rel. error > 25 %;
    n_star_tail = first N above the largest N that still meets 25 % (the curve is not monotone)."""
    t = t[(t.noise == "none") & (t.contam.isin(["none", "wp203"])) & t.split.isin(["test", "test_inat"])].copy()
    t["rel"] = t.err.abs() / t.n_true
    g = t.groupby(["split", "contam", "method", "n_true"]).agg(mae=("err", lambda x: x.abs().mean()), bias=("err", "mean"),
                                                              rel_mean=("rel", "mean"), rel_median=("rel", "median"),
                                                              sets=("err", "size")).reset_index()
    nstar = g[g.rel_median > 0.25].groupby(["split", "contam", "method"]).n_true.min().rename("n_star")
    ok = lambda x: x.n_true[x.rel_median <= 0.25].max() if (x.rel_median <= 0.25).any() else 0
    tail = g.groupby(["split", "contam", "method"]).apply(                            # non-monotone: N = 1 often
        lambda x: x.n_true[x.n_true > ok(x)].min() if (x.n_true > ok(x)).any() else np.nan,  # fails first
        include_groups=False).rename("n_star_tail")
    le10 = t[t.n_true <= 10].groupby(["split", "contam", "method"]).err.apply(lambda x: x.abs().mean()).rename("mae_n_le10")
    tot = t.groupby(["split", "contam", "method"]).agg(mae_all=("err", lambda x: x.abs().mean()),
                                                       bias_all=("err", "mean")).join([le10, nstar, tail]).reset_index()
    g = g.merge(tot, on=["split", "contam", "method"]).round(4).assign(label=LABEL)
    for kind, sel in (("cluster", ~g.method.str.startswith("set_counter")), ("counter", g.method.str.startswith("set_counter"))):
        g[sel].to_csv(run / f"{kind}_vs_N.csv", index=False)
    return g, tot


def plot_curves(g: pd.DataFrame, run: Path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for a, (split, contam) in zip(ax, [("test", "none"), ("test", "wp203"), ("test_inat", "none")]):
        d = g[(g.split == split) & (g.contam == contam)]
        for m, x in d.groupby("method"):
            a.plot(x.n_true, x.mae, marker="o", ms=3, lw=1.2, ls="--" if "contam" in m else "-", label=m)
        a.set_title(f"{split}, Fenster {'rein' if contam == 'none' else 'WP-203-verunreinigt'}", fontsize=9)
        a.set_xlabel("N (gehörte Individuen)"); a.grid(alpha=0.3)
    ax[0].set_ylabel("MAE"); ax[-1].legend(fontsize=7)
    fig.suptitle(f"Hadada · Zählfehler über N · {LABEL}", fontsize=10)
    fig.tight_layout(); fig.savefig(run / "mae_vs_N.pdf"); fig.savefig(run / "mae_vs_N.png", dpi=120)


def activity(t: pd.DataFrame, run: Path):
    """WP-404: at fixed N, Spearman rho(estimate, calls in the set); contrast = calls / k, k fitted on val."""
    from scipy.stats import spearmanr
    v = t[t.cond == cond_key("val")].drop_duplicates("set_id")
    k = float(np.median(v.n_calls / v.n_true))                                        # calls per individual on val
    a = t[t.split == "activity"]
    rows = []
    act = a.drop_duplicates("set_id").assign(method="activity (calls/k)")
    act["estimate"] = act.n_calls / k
    for m, x in pd.concat([a, act]).groupby("method"):
        rho, p = spearmanr(x.estimate, x.n_calls)
        rows.append(dict(method=m, rho=round(rho, 3), p=p, mae=(x.estimate - x.n_true).abs().mean(),
                         est_mean=x.estimate.mean(), calls_min=x.n_calls.min(), calls_median=x.n_calls.median(),
                         calls_max=x.n_calls.max(), k=round(k, 3), label=LABEL))
        for med, y in x.groupby("med"):
            rows[-1][f"est_med{int(med)}"] = round(y.estimate.mean(), 2)
    r = pd.DataFrame(rows).round(4)
    r.to_csv(run / "activity_invariance.csv", index=False)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for m, x in pd.concat([a, act]).groupby("method"):
        if m.endswith("_contam") and m != "set_counter_contam":                      # same estimates as the clean fit
            continue
        ax.scatter(x.n_calls + np.random.default_rng(0).uniform(-0.3, 0.3, len(x)), x.estimate, s=8,
                   label=f"{m} (ρ {r.set_index('method').rho[m]:+.2f})")
    ax.axhline(ACT_N["hadada"], color="k", lw=0.8)
    ax.set_xlabel("Rufe in der Menge"); ax.set_ylabel("Schätzung"); ax.legend(fontsize=6)
    ax.set_title(f"Aktivitäts-Invarianz, N = {ACT_N['hadada']} · {LABEL}", fontsize=9)
    fig.tight_layout(); fig.savefig(run / "activity_invariance.pdf"); fig.savefig(run / "activity_invariance.png", dpi=120)
    return r


def label_noise(t: pd.DataFrame, run: Path) -> pd.DataFrame:
    """WP-406: signed bias per method, label-noise type x r x window impurity (test sets)."""
    x = t[t.split == "test"]
    r = x.assign(q=x.err / x.n_true).groupby(["noise", "r", "contam", "method"]).agg(
        bias=("err", "mean"), mae=("err", lambda e: e.abs().mean()), rel_bias=("q", "mean"), n_sets=("err", "size"))
    r = r.reset_index().round(4).assign(label=LABEL)
    r.to_csv(run / "label_noise.csv", index=False)
    return r


def coverage(species: str, reps: int = 1000) -> pd.DataFrame:
    """WP-405: expected share of N birds heard at least once after m calls, call rates ~ lognormal(0, sd)
    around the set median as in synth.draw_calls (sd 0.8; 1.5 as a harsher check). Real m: isolated
    calls (yield.csv, conf 0.3) and the share that carries a target voice (26 % pure + 39 % two-voice)."""
    rng, rows = np.random.default_rng(405), []
    y = pd.read_csv(C.RESULTS / "yield.csv")
    y = y[(y.species == species) & (y.min_conf == 0.3)].groupby("aviary").isolated_calls.sum()
    dev = C.SPECIES[species]["dev"]
    ms = sorted({1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 60, 80, 100, 150, 200, 300, 500}
                | {int(v * f) for v in y for f in (1.0, 0.26, 0.65)})
    for sd in (0.8, 1.5):
        for n in range(1, 21):
            w = rng.lognormal(0, sd, (reps, n))
            p = w / w.sum(1, keepdims=True)
            for m in ms:
                heard = (rng.multinomial(m, p) > 0).sum(-1) if n > 1 else np.ones(reps)
                rows.append(dict(sd=sd, n=n, m=m, heard_mean=heard.mean(), share=heard.mean() / n,
                                 p_all=(heard == n).mean()))
    cov = pd.DataFrame(rows).round(4)
    cov.to_csv(C.RESULTS / species / "coverage.csv", index=False)
    real = []
    for av, m in y.items():
        for what, f in (("isolated", 1.0), ("target_voice", 0.65), ("pure", 0.26)):
            for n in ([dev[av]] if av in dev else [2, 4, 6, 8]):
                for sd in (0.8, 1.5):
                    mm = int(m * f)
                    x = cov[(cov.sd == sd) & (cov.n == n)]
                    r = x.iloc[(x.m - mm).abs().argmin()]
                    real.append(dict(aviary=av, n=n, n_is_truth=av in dev, calls=what, m=mm, sd=sd,
                                     heard_mean=r.heard_mean, share=r.share, p_all=r.p_all))
    real = pd.DataFrame(real).assign(label=LABEL)
    real.to_csv(C.RESULTS / species / "coverage_real.csv", index=False)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for n in (2, 4, 6, 10, 20):
        x = cov[(cov.sd == 0.8) & (cov.n == n)]
        ax.plot(x.m, x.share, label=f"N = {n}")
    for av, m in y.items():
        ax.axvline(m * 0.26, color="grey", lw=0.6, ls=":")
        ax.text(m * 0.26, 0.02, f"{av.replace('_aviary_', '')} rein", rotation=90, fontsize=6)
    ax.set_xscale("log"); ax.set_xlabel("Rufe m"); ax.set_ylabel("Anteil gehörter Vögel"); ax.legend(fontsize=7)
    ax.set_title(f"Abdeckung (Rufraten lognormal σ 0,8) · {LABEL}", fontsize=9)
    fig.tight_layout(); fig.savefig(C.RESULTS / species / "coverage.pdf"); fig.savefig(C.RESULTS / species / "coverage.png", dpi=120)
    return real


def chao1_check(species: str, run: Path) -> pd.DataFrame:
    """WP-405: Chao1 from the agglomerative clusters (singletons f1, doubletons f2) vs the plain cluster count."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist
    fitted = json.load(open(Path(run) / "cluster.json"))
    rows = []
    for key in (cond_key("test"), cond_key("test", contam="wp203")):
        sets, meta = load_emb(run, key)
        for name in ("agglomerative", "agglomerative_contam"):
            thr = fitted[name]["param"]
            for e, m in zip(sets, meta.itertuples()):
                lab = fcluster(linkage(pdist(e, "cosine"), "average"), thr, "distance") if len(e) > 1 else np.ones(1, int)
                c = np.bincount(lab)[1:]
                f1, f2 = (c == 1).sum(), (c == 2).sum()
                rows.append(dict(cond=key, method=name, n_true=m.n_true, s_obs=len(c), chao1=len(c) + f1 * (f1 - 1) / (2 * (f2 + 1))))
    t = pd.DataFrame(rows)
    r = t.groupby(["cond", "method"]).apply(lambda g: pd.Series(dict(
        mae_s_obs=(g.s_obs - g.n_true).abs().mean(), mae_chao1=(g.chao1 - g.n_true).abs().mean(),
        bias_s_obs=(g.s_obs - g.n_true).mean(), bias_chao1=(g.chao1 - g.n_true).mean())), include_groups=False)
    r = r.reset_index().round(3).assign(label=LABEL)
    r.to_csv(Path(run) / "chao1_check.csv", index=False)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["make", "embed", "calibrate", "report", "coverage"])
    ap.add_argument("--species", default="hadada")
    ap.add_argument("--runs", nargs="*", default=[], help="embed: run folders with encoder.pt")
    ap.add_argument("--run", default=None, help="calibrate/report: run folder (default results/<species>)")
    ap.add_argument("--conds", nargs="*", help="embed: condition keys (default: all for the main run)")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    run = Path(a.run) if a.run else C.RESULTS / a.species
    if a.what == "make":
        make(a.species)
    elif a.what == "embed":
        embed_conditions(a.species, [Path(r) for r in a.runs] or [run], a.conds or MAIN_CONDS, a.workers)
    elif a.what == "calibrate":
        calibrate(a.species, run)
    elif a.what == "coverage":
        with pd.option_context("display.width", 200, "display.max_rows", 200):
            print(coverage(a.species)); print(chao1_check(a.species, run))
    else:
        t = estimates(a.species, run, a.conds or MAIN_CONDS, a.workers)
        g, tot = curves(t, run)
        plot_curves(g, run)
        with pd.option_context("display.width", 200, "display.max_rows", 200):
            print(tot)
            if (t.split == "activity").any():
                print(activity(t, run))
            if (t.noise != "none").any():
                print(label_noise(t, run))


if __name__ == "__main__":
    sys.exit(main())
