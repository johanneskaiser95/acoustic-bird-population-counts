#!/usr/bin/env python3
"""WP-A-02/03: the 16 switch settings on a synthetic challenge set, and the hypotheses of prereg.json on them.

The ablation stages run unchanged: its config is pointed at a folder that looks like the baseline (detections, day mappings, features) and
at the set's per-clip counts, as approaches/mix/synthaug_new/evaluate.py does. Nothing here decides anything: the rules are in prereg.json.

    $PY synthetic/v5.py <tag> factorial     all 16 runs -> <set>/ablation/runs/, results/factorial.csv, errors.csv
    $PY synthetic/v5.py <tag> sim2real      dev rows only -> results/sim2real.csv, sim2real.json
    $PY synthetic/v5.py <tag> hypotheses    eval rows, needs sim2real -> results/hypotheses.csv, flock.csv, crossover.csv, crossover.pdf
Results of the primary tag v5 go to synthetic/results/, those of another tag to synthetic/results/<tag>/. --out overrides (smoke tests).
"""
from __future__ import annotations
import argparse, hashlib, json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import config as C, run as R, s1_clips as S1, s3_estimate as S3  # noqa: E402

PREREG = HERE / "prereg.json"
BOOT, RNG_SEED, CI = 10_000, 20261104, 98.75
ACTIVITY_SETS = {1: [(0.25,), (0.5,), (1.0,)], 2: [(0.25, 0.5), (0.5, 1.0)], 4: [(0.25, 1.0)]}
ABL_SPECIES = {"flamingo": "Greater Flamingo", "quelea": "Red-billed Quelea", "ibis": "Hadada Ibis"}
SCENE_SP = {"ibis": "hadada"}                     # ablation species name -> name in the aviary ids


def check_prereg() -> dict:
    if hashlib.sha256(PREREG.read_bytes()).hexdigest() != (HERE / "prereg.sha256").read_text().split()[0]:
        raise SystemExit("prereg.json no longer matches prereg.sha256")
    return json.loads(PREREG.read_text())


def aviaries(tag: str) -> pd.DataFrame:
    a = pd.read_csv(C.ROOT / f"data/data_gen/challenge_{tag}/aviaries.csv")
    return a.assign(abl=a.species.map({v: k for k, v in SCENE_SP.items()}).fillna(a.species)).set_index("aviary")


def point(tag: str, out: Path) -> Path:
    """C -> this set; builds the baseline-shaped folder and the per-seed clip tables the stages expect"""
    S = C.ROOT / f"data/data_gen/challenge_{tag}"
    A = S / "ablation"
    base, models = A / "base", A / "models"
    a = aviaries(tag)
    (base / "detections").mkdir(parents=True, exist_ok=True)
    (base / "repo").mkdir(exist_ok=True)
    (base / "features").mkdir(exist_ok=True)
    for split, cfg, feat in (("dev", "aviary_config.json", "stage2_features_aria.csv"), ("eval", "eval_aviary_config.json", "stage2_features_eval.csv")):
        for d in (S / split / "detections").glob("*_detections.csv"):
            if not (base / "detections" / d.name).exists():
                (base / "detections" / d.name).symlink_to(d)
        shutil.copy(S / split / "aviaries/aviary_config.json", base / "repo" / cfg)
        shutil.copy(S / split / "features.csv", base / "features" / feat)
        for r in a[a.split == split].itertuples():
            c = None
            for s in C.SEEDS:
                o = models / f"{r.abl}_seed{s}" / f"clips_{r.Index}.csv"
                if not o.exists():
                    c = pd.read_parquet(S / split / "crnn" / f"{r.Index}.parquet") if c is None else c
                    o.parent.mkdir(parents=True, exist_ok=True)
                    c[["file"]].assign(count=c[f"seed{s}"]).to_csv(o, index=False)
    C.BASE, C.MODELS, C.RUNS, C.SHARED, C.RESULTS = base, models, A / "runs", A / "runs/_shared", out
    C.SPECIES = {k: v for k, v in ABL_SPECIES.items() if k in set(a.abl)}
    for attr, split in (("DEV", "dev"), ("EVAL", "eval")):
        setattr(C, attr, {sp: a[(a.abl == sp) & (a.split == split)].n.to_dict() for sp in C.SPECIES})
    C.TAIL = {sp: C.TAIL[sp] for sp in C.SPECIES}
    return A


def factorial(tag: str, out: Path) -> None:
    point(tag, out)
    out.mkdir(parents=True, exist_ok=True)
    for source, build in (("aria", S1.aria), ("crnn", S1.crnn)):            # stage 1 here, to drop the parser's cache after each aviary
        for sp in C.SPECIES:
            for av in C.aviaries(sp):
                p = S1.out_path(source, sp, av)
                if not p.exists():
                    p.parent.mkdir(parents=True, exist_ok=True)
                    build(sp, av).to_parquet(p, index=False)
                    S1.aria_parsed.cache_clear()
    for on in C.factorial():
        R.run(on)
    f = R.collect()
    e = pd.concat([pd.read_csv(p).assign(run=p.parent.name) for p in sorted(C.RUNS.glob("*/predictions.csv"))])
    e.to_csv(out / "errors.csv", index=False)
    print(f.pivot(index="run", columns="species", values="eval_mae").round(2).to_string())


# ------------------------------------------------------------------------------- tests
def boot_ci(x: np.ndarray, ci: float = CI) -> tuple[float, float]:
    rng = np.random.default_rng(RNG_SEED)
    m = x[rng.integers(0, len(x), (BOOT, len(x)))].mean(1)
    return float(np.percentile(m, (100 - ci) / 2)), float(np.percentile(m, 100 - (100 - ci) / 2))


def verdict(delta: float, lo: float, hi: float, minimal: float, seeds_agree: bool = True) -> str:
    if hi < 0 and -delta >= minimal:
        return "confirmed" if seeds_agree else "undecided"
    if lo > 0 or lo > -minimal:
        return "refuted"
    return "undecided"


class Cells:
    """aviary features of the runs and predictions on any subset of aviaries, as stage 3"""

    def __init__(self, tag: str):
        self.a = aviaries(tag)
        self._f = {}

    def features(self, run: str, sp: str) -> pd.DataFrame:
        if (run, sp) not in self._f:
            self._f[run, sp] = pd.read_csv(C.RUNS / run / "02_aviary" / f"{sp}.csv")
        return self._f[run, sp]

    def errors(self, run: str, sp: str, activities=None, seed: int | None = None) -> pd.DataFrame:
        f = self.features(run, sp)
        if activities is not None:
            f = f[f.aviary.map(self.a.activity).isin(activities)]
        if seed is not None:
            f = f.assign(feature=f[f"seed{seed}"] * f.flock_factor)
        e = S3.estimate(f[["aviary", "split", "true_count", "feature"]])
        return e.assign(err=(e.predicted_count - e.true_count).abs()).set_index("aviary")

    def eval_err(self, run: str, sp: str, **kw) -> pd.Series:
        e = self.errors(run, sp, **kw)
        return e[e.split == "eval"].err

    def dev_err(self, run: str, sp: str) -> pd.Series:
        e = self.errors(run, sp)
        return e[e.split == "dev"].err


def row(hyp, sp, part, a: pd.Series, b: pd.Series, seed_deltas=None) -> dict:
    d = (b - a).dropna().to_numpy()
    delta, (lo, hi) = float(d.mean()), boot_ci(d)
    mae = float(a.mean())
    agree = seed_deltas is None or all(x < 0 for x in seed_deltas)
    return dict(hypothesis=hyp, species=sp, part=part, n_aviaries=len(d), mae_a=mae, mae_b=float(b.mean()), delta=delta, ci_lo=lo, ci_hi=hi,
                minimal_effect=0.1 * mae, seed_deltas=" ".join(f"{x:.2f}" for x in (seed_deltas or [])),
                verdict=verdict(delta, lo, hi, 0.1 * mae, agree))


def cell(on: set) -> str:
    return C.name(on)


def h1(c: Cells, sp: str) -> list[dict]:
    a, b, rows = cell({"crnn", "plain"}), cell({"crnn", "tail", "plain"}), []
    avail = set(c.a[c.a.abl == sp].activity)
    for contrast, sets in ACTIVITY_SETS.items():
        sets = [s for s in sets if set(s) <= avail]
        if not sets:
            continue
        def pooled(run, seed=None):
            return pd.concat([c.eval_err(run, sp, activities=s, seed=seed) for s in sets]).groupby(level=0).mean()
        seed_deltas = [float((pooled(b, s) - pooled(a, s)).mean()) for s in C.SEEDS]
        r = row("H1", sp, f"contrast_{contrast}x", pooled(a), pooled(b), seed_deltas)
        if contrast == 1:      # "not at equal activity": here the claim is that the tail does NOT win
            win = r["ci_hi"] < 0 and -r["delta"] >= r["minimal_effect"]
            r["verdict"] = "refuted" if win else "confirmed"
        rows.append(r)
    v = {r["part"]: r["verdict"] for r in rows}
    if len(v) == 3:
        overall = ("refuted" if "refuted" in v.values() else
                   "confirmed" if all(x == "confirmed" for x in v.values()) else "undecided")
        rows.append(dict(hypothesis="H1", species=sp, part="overall", verdict=overall))
    return rows


def occupancy_gate(c: Cells, sp: str = "flamingo") -> dict:
    f = pd.concat([pd.read_csv(C.BASE / "features" / x) for x in ("stage2_features_aria.csv", "stage2_features_eval.csv")])
    occ = f[f.species == C.SPECIES[sp]].set_index("aviary").positive_audio_fraction
    a = c.a[c.a.abl == sp].assign(occ=occ)
    rho = {float(x): float(g.occ.corr(g.n, method="spearman")) for x, g in a.groupby("activity")}
    top = a[a.activity == a.activity.max()]
    gap = float(top[top.n >= 52].occ.mean() - top[top.n <= 15].occ.mean())
    return dict(spearman_occupancy_n=rho, gap_at_full_activity=gap, holds=bool(min(rho.values()) >= 0.5 and gap >= 0.15))


def h2(c: Cells) -> tuple[list[dict], dict]:
    sp, a, b = "flamingo", cell({"crnn", "tail", "plain"}), cell({"crnn", "tail"})
    gate = occupancy_gate(c)
    small = c.a[(c.a.abl == sp) & (c.a.n <= 15)].index
    large = c.a[(c.a.abl == sp) & (c.a.n >= 52)].index
    pick = lambda e, idx: e[e.index.isin(idx)]
    seed_deltas = [float((pick(c.eval_err(b, sp, seed=s), small) - pick(c.eval_err(a, sp, seed=s), small)).mean()) for s in C.SEEDS]
    r = row("H2", sp, "n_le_15", pick(c.eval_err(a, sp), small), pick(c.eval_err(b, sp), small), seed_deltas)
    if not gate["holds"]:
        r["verdict"] = "not_testable"
    ctl = row("H2", sp, "control_n_ge_52", pick(c.eval_err(a, sp), large), pick(c.eval_err(b, sp), large))
    ctl["verdict"] = "descriptive"
    return [r, ctl], gate


def h3_terms(c: Cells, sp: str, err) -> dict:
    """the four mean cells of the crnn x tail table over days and plain"""
    t = {}
    for name, on in (("base", set()), ("crnn", {"crnn"}), ("tail", {"tail"}), ("both", {"crnn", "tail"})):
        t[name] = sum(err(cell(on | set(x)), sp) for x in ((), ("days",), ("plain",), ("days", "plain"))) / 4
    return t


def h3(c: Cells, sp: str) -> dict:
    t = h3_terms(c, sp, c.eval_err)
    i = ((t["both"] - t["crnn"]) - (t["tail"] - t["base"])).dropna().to_numpy()
    lo, hi = boot_ci(i)
    mae = float(t["base"].mean())
    seeds = []
    for s in C.SEEDS:
        ts = h3_terms(c, sp, lambda run, x: c.eval_err(run, x, seed=s) if "crnn" in C.parse(run) else c.eval_err(run, x))
        seeds.append(float(((ts["both"] - ts["crnn"]) - (ts["tail"] - ts["base"])).mean()))
    v = verdict(float(i.mean()), lo, hi, 0.1 * mae, all(x < 0 for x in seeds))
    if v == "confirmed" and not (t["both"].mean() < t["crnn"].mean() and t["both"].mean() < t["tail"].mean()):
        v = "undecided"
    return dict(hypothesis="H3", species=sp, part="interaction", n_aviaries=len(i), mae_a=mae, mae_b=float(t["both"].mean()), delta=float(i.mean()), ci_lo=lo, ci_hi=hi,
                minimal_effect=0.1 * mae, seed_deltas=" ".join(f"{x:.2f}" for x in seeds), verdict=v,
                mae_crnn=float(t["crnn"].mean()), mae_tail=float(t["tail"].mean()))


def h4(c: Cells, tag: str) -> dict | None:
    """G-10 counters on repetition 1 of the set (counters_v5.py); per seed a rate from dev, SD of the predictions per eval aviary"""
    S = C.ROOT / f"data/data_gen/challenge_{tag}"
    a = c.a[(c.a.abl == "flamingo") & (c.a.rep == 1)]
    if not all((S / r.split / "crnn_synth" / f"{r.Index}.parquet").exists() for r in a.itertuples()):
        return None
    p99, pred = {}, {}
    for r in a.itertuples():
        t = pd.read_parquet(S / r.split / "crnn_synth" / f"{r.Index}.parquet")
        p99[r.Index] = {k: float(np.percentile(t[k], 99)) for k in t.columns if k != "file"}
    p = pd.DataFrame(p99).T
    for col in p:
        e = S3.estimate(pd.DataFrame(dict(aviary=a.index, split=a.split, true_count=a.n, feature=p.loc[a.index, col].to_numpy())))
        pred[col] = e.set_index("aviary").predicted_count
    pred = pd.DataFrame(pred).loc[a[a.split == "eval"].index]
    sd = {arm: pred[[k for k in pred if k.startswith(arm)]].std(axis=1, ddof=1) for arm in "AB"}
    d = (sd["B"] - sd["A"]).to_numpy()
    lo, hi = boot_ci(d)
    return dict(hypothesis="H4", species="flamingo", part="seed_sd_v5", n_aviaries=len(d), mae_a=float(sd["A"].mean()), mae_b=float(sd["B"].mean()), delta=float(d.mean()),
                ci_lo=lo, ci_hi=hi, minimal_effect=0.1 * float(sd["A"].mean()), verdict=verdict(float(d.mean()), lo, hi, 0.1 * float(sd["A"].mean())))


def sim2real(tag: str, out: Path) -> dict:
    """dev rows only, flamingo; real values from the ablation's own results"""
    check_prereg()
    point(tag, out)
    c, sp, rows = Cells(tag), "flamingo", []
    t = h3_terms(c, sp, c.dev_err)
    inter = (t["both"] - t["crnn"]) - (t["tail"] - t["base"])
    lo, hi = boot_ci(inter.to_numpy(), 95)
    runs = [C.name(on) for on in C.factorial()]
    errs = pd.DataFrame({r: c.dev_err(r, sp) for r in runs})
    days = np.mean([errs[r] - errs[C.name(set(C.parse(r)) - {"days"})] for r in runs if "days" in C.parse(r)], 0)
    real_i = pd.read_csv(HERE.parent / "results/interactions.csv").query("species == 'flamingo' and metric == 'dev_mae' and a == 'crnn' and b == 'tail'").interaction.iloc[0]
    real_d = pd.read_csv(HERE.parent / "results/effects.csv").query("species == 'flamingo' and metric == 'dev_mae' and switch == 'days'").main.iloc[0]
    ok_i, ok_d = bool(inter.mean() < 0 and hi < 0), bool(abs(days.mean()) <= 0.1 * errs.to_numpy().mean())
    res = dict(tag=tag, prereg_sha256=hashlib.sha256(PREREG.read_bytes()).hexdigest(), n_dev_aviaries=len(inter), passed=ok_i and ok_d,
               crnn_x_tail=dict(synthetic=float(inter.mean()), ci95=[lo, hi], real=float(real_i), ok=ok_i),
               days=dict(synthetic=float(days.mean()), mean_dev_mae=float(errs.to_numpy().mean()), real=float(real_d), ok=ok_d))
    out.mkdir(parents=True, exist_ok=True)
    (out / "sim2real.json").write_text(json.dumps(res, indent=1))
    pd.DataFrame([dict(effect="crnn_x_tail", synthetic=inter.mean(), ci_lo=lo, ci_hi=hi, real=real_i, ok=ok_i),
                  dict(effect="days", synthetic=days.mean(), real=real_d, ok=ok_d)]).to_csv(out / "sim2real.csv", index=False)
    print(json.dumps(res, indent=1))
    return res


def crossover(c: Cells, out: Path) -> pd.DataFrame:
    rows = []
    for sp in C.SPECIES:
        av = c.a[c.a.abl == sp]
        q = av.n.quantile([1 / 3, 2 / 3]).to_numpy()
        band = lambda n: "small" if n <= q[0] else "medium" if n <= q[1] else "large"
        for contrast, sets in ACTIVITY_SETS.items():
            sets = [s for s in sets if set(s) <= set(av.activity)]
            for run, label in ((cell({"plain"}), "aria_mean"), (cell({"tail", "plain"}), "aria_tail"), (cell({"crnn", "plain"}), "crnn_mean"), (cell({"crnn", "tail", "plain"}), "crnn_tail")):
                if not sets:
                    continue
                e = pd.concat([c.eval_err(run, sp, activities=s) for s in sets]).groupby(level=0).mean()
                for b in ("small", "medium", "large", "all"):
                    idx = [a for a in e.index if b == "all" or band(c.a.n[a]) == b]
                    rows.append(dict(species=sp, contrast=contrast, n_band=b, n_range=f"{av.n.min()}-{av.n.max()}" if b == "all" else "/".join(str(n) for n in sorted(av.n.unique()) if band(n) == b),
                                     system=label, mae=float(e[idx].mean()), aviaries=len(idx)))
    t = pd.DataFrame(rows).round(3)
    t.to_csv(out / "crossover.csv", index=False)
    plot_crossover(t, out)
    return t


def plot_crossover(t: pd.DataFrame, out: Path) -> None:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = t[t.species == "flamingo"]
    bands = ["small", "medium", "large"]
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8), sharex=True)
    style = {"crnn_mean": ("#b0641c", "o", "mean"), "crnn_tail": ("#1f5f99", "s", "tail (p99)")}
    for ax, b in zip(axes, bands):
        h = g[g.n_band == b]
        for s, (col, mk, lab) in style.items():
            x = h[h.system == s].sort_values("contrast")
            ax.plot(x.contrast, x.mae, color=col, marker=mk, lw=1.8, ms=5, label=lab)
        ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4], ["1x", "2x", "4x"]); ax.minorticks_off()
        ax.set_title(f"N = {h.n_range.iloc[0]}", fontsize=10); ax.set_xlabel("activity contrast between aviaries", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", lw=0.4, alpha=0.5); ax.set_ylim(bottom=0)
    axes[0].set_ylabel("MAE on eval aviaries (birds)", fontsize=9); axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "crossover.pdf"); fig.savefig(out / "crossover.png", dpi=180)


def flock_table(c: Cells, out: Path) -> None:
    sp = "flamingo"
    a, b = c.errors(cell({"crnn", "tail", "plain"}), sp), c.errors(cell({"crnn", "tail"}), sp)
    f = pd.concat([pd.read_csv(C.BASE / "features" / x) for x in ("stage2_features_aria.csv", "stage2_features_eval.csv")])
    f = f[f.species == C.SPECIES[sp]].set_index("aviary")
    t = c.a[c.a.abl == sp][["split", "n", "activity", "rep", "source"]].assign(
        occupancy=f.positive_audio_fraction, flock_index=f.flock_index, err_plain=a.err, err_flock=b.err, pred_plain=a.predicted_count, pred_flock=b.predicted_count)
    t["delta"] = t.err_flock - t.err_plain
    t.reset_index().round(4).to_csv(out / "flock.csv", index=False)


def hypotheses(tag: str, out: Path) -> None:
    check_prereg()
    point(tag, out)
    s2r = json.loads((out / "sim2real.json").read_text())
    c, rows = Cells(tag), []
    for sp in C.SPECIES:
        rows += h1(c, sp)
        rows.append(h3(c, sp))
    h2_rows, gate = h2(c)
    rows += h2_rows
    h = h4(c, tag)
    if h:
        rows.append(h)
    t = pd.DataFrame(rows).assign(tag=tag, usable=s2r["passed"], sim2real_passed=s2r["passed"], occupancy_gate_holds=gate["holds"],
                                  low_power=lambda x: x.species != "flamingo")
    t.round(3).to_csv(out / "hypotheses.csv", index=False)
    (out / "hypotheses_meta.json").write_text(json.dumps(dict(prereg_sha256=hashlib.sha256(PREREG.read_bytes()).hexdigest(), code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                                              sim2real=s2r, occupancy_gate=gate, h4_available=bool(h)), indent=1))
    crossover(c, out)
    flock_table(c, out)
    print(f"sim-to-real passed: {s2r['passed']} (crnn x tail {s2r['crnn_x_tail']['synthetic']:.1f}, real {s2r['crnn_x_tail']['real']:.1f}; days {s2r['days']['synthetic']:.2f})")
    print(t[["hypothesis", "species", "part", "n_aviaries", "mae_a", "mae_b", "delta", "ci_lo", "ci_hi", "verdict"]].round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("step", choices=["factorial", "sim2real", "hypotheses"])
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    check_prereg()
    res = a.out or (HERE / "results" if a.tag == "v5" else HERE / "results" / a.tag)
    {"factorial": factorial, "sim2real": sim2real, "hypotheses": hypotheses}[a.step](a.tag, res)
