#!/usr/bin/env python3
"""Task graph of the generator WPs F-01, F-03, F-05, F-06, F-07, F-09 -> compute_tasks/draft/ (only there; WP-F-02 is part of F-06).

    $PY data_gen/make_tasks_generator.py           the real tasks
    $PY data_gen/make_tasks_generator.py --smoke   short tasks over every new code path, names smoke*, tables in work/smoke_wp_f/

Chain per chunk of a few versions of one model (a detector skips finished versions, so a restart loses little):
    train -> generate.py calls (or vocode.py) -> clips -> birdnet, perch, birdset, aria, birdnet_emb
Per WP, once every chunk is done, into results/wp_f/<WP>/: score -> metrics -> compare (or vocoder_compare); prdc. These write one file
each, so they run in one chain and no WP shares a file with another.
"""
from __future__ import annotations
import argparse, json, math, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "compute_tasks"
WORK = ROOT / "data_gen/work"
SA_TYPE = "python_vocoder_gpu"
SA_PY = str(WORK / "t2a/stable-audio-3/.venv/bin/python")
PY = "/home/johannes/projects/birds_counting/.venv/bin/python"
SPECIES = ("flamingo", "quelea", "hadada", "house_sparrow", "oystercatcher", "wigeon", "hoopoe", "turtle_dove")
SEEDS = (0, 1, 2)
BASE = ["real", "copy_gl"]
PRIO = {"WP-F-06": 40, "WP-F-05": 35, "WP-F-07": 30, "WP-F-03": 20, "WP-F-01": 15, "WP-F-09": 0}

# step: script, type, (ram, vram, threads), estimated hours for one version of 3 879 calls (file times of the runs of 2026-10-22/26,
# partly next to a training). VRAM as measured in the smoke test of 2026-11-04: reserved peaks, PERCH grows well past the 9 GB of earlier
# notes (16-20 GB at batch 64); RAM from the same test with headroom for the full versions.
STEP = {
    "calls":   ("data_gen/generate.py", "python_gpu", (6, 14, 4), 0.3),
    "render":  ("data_gen/vocode.py", SA_TYPE, (6, 3, 4), 0.1),
    "clips":   ("data_gen/generate.py", "python_cpu", (3, 0, 2), 0.02),
    "birdnet": ("data_gen/detect.py", "python_cpu", (4, 0, 8), 0.06),
    "perch":   ("data_gen/detect.py", "python_gpu", (6, 20, 4), 0.03),
    "birdset": ("data_gen/detect_birdset.py", SA_TYPE, (4, 4, 4), 0.05),
    "aria":    ("data_gen/detect.py", "python_gpu", (6, 8, 4), 0.6),
    "emb":     ("data_gen/quality.py", "python_cpu", (4, 0, 6), 0.03),
}
STEP_TRAIN = (14, 12, 4)                                  # measured at batch 48: 10.5 GB RAM, 11 GB VRAM (the 7 GB of the notes omit validation)
TWO_SCALES_VRAM = 21                                      # three forward passes per step instead of two: 20.1 GB measured
tasks: dict[str, dict] = {}


def add(tid, wp, title, kind, script, args, res, deps=(), hours=0.5, outputs=(), slack=2):
    ram, vram, thr = res
    timeout = max(1800, math.ceil(slack * hours * 3600))
    tasks[tid] = dict(title=title, work_package=wp, type=kind, script=script, args=[str(a) for a in args], priority=PRIO[wp],
                      depends_on=list(deps), resources=dict(ram_gb=ram, vram_gb=vram, cpu_threads=thr, timeout_s=timeout),
                      outputs=list(outputs))
    tasks[tid]["_hours"] = hours
    return tid


def train_args(species, seed, tag, *extra):
    return ["--species", species, "--seed", seed, "--tag", tag, "--resume", *extra]


def train(wp, tag, species, seed, hours, *extra):
    # slack 3: next to other GPU jobs a run took 2.1x as long (multi_s0 0.86 h, multi_s1 1.84 h), and a timeout is not restarted
    return add(f"{wp}_train_{tag}", wp, f"Training {tag}", "python_gpu", "data_gen/train.py", train_args(species, seed, tag, *extra),
               STEP_TRAIN, hours=hours, outputs=[f"data_gen/work/models/{tag}/best.pt"], slack=3)


def chunk(wp, name, versions, deps, share=1.0, species=(), limit=0, render=None, two_scales=False):
    """generation + clips + the four detectors + BirdNET embeddings for these versions; share = part of the 3 879 calls"""
    n, tag = len(versions), name
    h = lambda step: max(0.02, STEP[step][3] * n * share)
    if render:
        make = versions                                   # the vocoder's input versions; outputs are <version>+<vocoder>
        out = [f"{v}+{render}" for v in versions]
        script, kind, res, _ = STEP["render"]
        args = ["--vocoder", render, "--versions", *make] + (["--limit", limit] if limit else [])
        first = add(f"{wp}_render_{tag}", wp, f"Rendern mit {render}: {tag}", kind, script, args, res, deps, h("render"),
                    [f"data_gen/work/gen/{v}" for v in out])
    else:
        out = versions
        script, kind, res, _ = STEP["calls"]
        res = (res[0], TWO_SCALES_VRAM, res[2]) if two_scales else res
        args = ["calls", "--versions", *out] + (["--species", *species] if species else []) + (["--limit", limit] if limit else [])
        first = add(f"{wp}_calls_{tag}", wp, f"Rufe erzeugen: {tag}", kind, script, args, res, deps, h("calls") * (1.5 if two_scales else 1),
                    [f"data_gen/work/gen/{v}" for v in out])
    script, kind, res, _ = STEP["clips"]
    clip = add(f"{wp}_clips_{tag}", wp, f"Clips: {tag}", kind, script, ["clips", "--versions", *out], res, [first], h("clips"))
    made = {}
    for step, args, title in (("birdnet", ["birdnet", "--versions", *out, "--jobs", 2], "BirdNET"),
                              ("perch", ["perch", "--versions", *out], "PERCH"),
                              ("birdset", ["--versions", *out], "BirdSet"),
                              ("aria", ["aria", "--versions", *out, "--jobs", 1], "ARIA"),
                              ("emb", ["birdnet_emb", "--versions", *out, "--workers", min(3, n)], "BirdNET-Embeddings")):
        script, kind, res, _ = STEP[step]
        made[step] = add(f"{wp}_{step}_{tag}", wp, f"{title}: {tag}", kind, script, args, res, [clip], h(step),
                         [f"data_gen/work/det/{'birdnet_emb' if step == 'emb' else step}"])
    return out, list(made.values())


def evaluate(wp, out, versions, deps, emb_deps, compare_args, hours=0.5, prdc_versions=None, extra_deps=()):
    """score -> metrics -> compare in one chain, prdc beside it; all into out"""
    v = list(dict.fromkeys(versions))
    pv = [x for x in (prdc_versions or v) if x != "real"]
    s = add(f"{wp}_score", wp, "Detektoren auswerten", "python_cpu", "data_gen/detect.py", ["score", "--versions", *v, "--out", out],
            (8, 0, 2), [*deps, *extra_deps], hours, [f"{out}/detector.csv"])
    m = add(f"{wp}_metrics", wp, "FD, Vielfalt, post_js, Nähe zum Training", "python_gpu", "data_gen/metrics.py", ["--versions", *v, "--out", out],
            (8, 3, 8), [s], hours, [f"{out}/metrics.csv"])
    script, kind, args = compare_args
    c = add(f"{wp}_compare", wp, "Vergleich nach der Regel aus WP-E-06", kind, script, args, (8, 0, 2), [m], hours, [out])
    p = add(f"{wp}_prdc", wp, "Precision/Recall, Density/Coverage, FD-inf", "python_cpu", "data_gen/quality.py",
            ["prdc", "--versions", *pv, "--out", out, "--workers", 6], (10, 0, 6), [*emb_deps, *deps, *extra_deps], hours, [f"{out}/prdc.csv"])
    return [s, m, c, p]


def pairs_args(out, pairs, runs=(), best=()):
    a = ["pairs", "--dir", out, "--pairs", *pairs]
    if runs:
        a += ["--runs", *runs]
    if best:
        a += ["--best-g", *best]
    return "data_gen/compare.py", "python_cpu", a


def versions(arm, gs, seeds=SEEDS):
    return [f"{arm}_s{s}_g{g}" for s in seeds for g in gs]


def results(wp):
    return f"data_gen/results/wp_f/{wp}"


# ------------------------------------------------------------------------------------------------ the WPs
def wp_f_06():
    """g in {1.5, 3, 4, 6}, multi and full, seeds 0-2. g = 1, 2 and g = 4 of seed 0 exist."""
    wp, out, dets, embs = "WP-F-06", results("WP-F-06"), [], []
    gs = ("1.5", "3", "4", "6")
    for arm in ("multi", "full"):
        for s in SEEDS:
            v = [f"{arm}_s{s}_g{g}" for g in gs if f"{arm}_s{s}_g{g}" not in (f"{a}_s0_g4" for a in ("multi", "full"))]
            _, made = chunk(wp, f"{arm}_s{s}", v, [])
            dets += made[:4]; embs.append(made[4])
    g4 = ["multi_s0_g4", "full_s0_g4"]                    # these two exist, only without BirdNET embeddings
    script, kind, res, h = STEP["emb"]
    embs.append(add(f"{wp}_emb_s0_g4", wp, "BirdNET-Embeddings: vorhandene g = 4", kind, script, ["birdnet_emb", "--versions", *g4, "--workers", 2], res, (), h * 2))
    allg = ("1", "1.5", "2", "3", "4", "6")
    ver = BASE + [x for a in ("multi", "full") for x in versions(a, allg)]
    pairs = [f"full@g{g}:multi@g{g}" for g in allg]
    evaluate(wp, out, ver, dets, embs, pairs_args(out, pairs, best=("full", "multi", *[f"g{g}" for g in allg])))


def wp_f_05():
    wp, out, dets, embs = "WP-F-05", results("WP-F-05"), [], []
    for s in SEEDS:
        tag = f"multilong_s{s}"
        t = train(wp, tag, "all", s, 5.5, "--steps", 143000, "--patience", 4000, "--plateau", 0.01)
        _, made = chunk(wp, f"s{s}", versions("multilong", ("1", "2"), (s,)), [t])
        dets += made[:4]; embs.append(made[4])
    ver = BASE + [x for a in ("multilong", "multi", "full") for x in versions(a, ("1", "2"))]
    pairs = [f"multilong@g{g}:{b}@g{g}" for g in ("1", "2") for b in ("multi", "full")]
    evaluate(wp, out, ver, dets, embs, pairs_args(out, pairs, runs=("multilong", "multi", "full")))


def wp_f_03():
    wp, out, dets, embs = "WP-F-03", results("WP-F-03"), [], []
    for s in SEEDS:
        ts = [train(wp, f"wham_{sp}_s{s}", sp, s, 0.3, "--init", f"multi_s{s}", "--steps", "matched") for sp in SPECIES]
        _, made = chunk(wp, f"s{s}", versions("wham", ("1", "2"), (s,)), ts)
        dets += made[:4]; embs.append(made[4])
    ver = BASE + [x for a in ("wham", "multi", "full") for x in versions(a, ("1", "2"))]
    pairs = [f"wham@g{g}:{b}@g{g}" for g in ("1", "2") for b in ("multi", "full")]
    evaluate(wp, out, ver, dets, embs, pairs_args(out, pairs, runs=("wham", "multi", "full")))


def fidelity_task(wp, tid, title, ver, out, deps=(), res=(14, 0, 12)):
    return add(tid, wp, title, "python_cpu", "data_gen/quality.py", ["fidelity", "--versions", *ver, "--out", out, "--workers", 12], res, deps, 0.5,
               [f"{out}/fidelity_summary.csv"])


def wp_f_07():
    """part 1 from existing calls; part 2 separate dropout, grid of two guidance scales.
    Grid: {1, 2, 4}^2, the diagonal is plain guidance at g = 1, 2, 4. Baseline multi at g = 4 needs F-06 for seeds 1, 2."""
    wp, out, dets, embs = "WP-F-07", results("WP-F-07"), [], []
    have = [f"{a}_s{s}_g{g}" for a in ("multi", "match", "full") for s in SEEDS for g in ("1", "2")] + [f"{a}_s0_g4" for a in ("multi", "match", "full")]
    fidelity_task(wp, f"{wp}_fidelity_part1", "Treue zur Bedingung über g, aus vorhandenen Rufen", have, f"{out}/part1")
    grid = ("1", "2", "4")
    for s in SEEDS:
        tag = f"multisep_s{s}"
        t = train(wp, tag, "all", s, 1.2, "--attr-dropout", 0.1)
        for gs in grid:
            _, made = chunk(wp, f"s{s}_g{gs}", [f"multisep_s{s}_g{gs}a{ga}" for ga in grid], [t], two_scales=True)
            dets += made[:4]; embs.append(made[4])
    g_ver = [f"multisep_s{s}_g{a}a{b}" for s in SEEDS for a in grid for b in grid]
    ver = BASE + g_ver + [x for a in ("multi",) for x in versions(a, grid)]
    pairs = [f"multisep@g{g}a{g}:multi@g{g}" for g in grid] + [f"multisep@g{a}a{b}:multisep@g1a1" for a in grid for b in grid if (a, b) != ("1", "1")]
    f06 = [f"WP-F-06_{d}_multi_s{s}" for d in ("birdnet", "perch", "birdset", "aria", "emb") for s in (1, 2)]
    evaluate(wp, out, ver, dets, embs, pairs_args(out, pairs, runs=("multisep", "multi")), extra_deps=f06)
    sweep = [x for a in ("multi", "full") for x in versions(a, ("1", "1.5", "2", "3", "4", "6"))]
    fidelity_task(wp, f"{wp}_fidelity_grid", "Treue zur Bedingung: Gitter und Sweep", g_ver + sweep, out,
                  [*(f"{wp}_calls_s{s}_g{g}" for s in SEEDS for g in grid), *(f"WP-F-06_calls_{a}_s{s}" for a in ("multi", "full") for s in SEEDS)])


def wp_f_09():
    """flamingo and house sparrow thinned to 100 / 300 / 1 000 calls together (one multi model per size), multi and full, 3 seeds."""
    wp, out, dets, embs = "WP-F-09", results("WP-F-09"), [], []
    thin = ("flamingo", "house_sparrow")
    share = 1200 / 3879
    arms = []
    for n in (100, 300, 1000):
        arms += [f"multin{n}", f"fulln{n}"]
        for s in SEEDS:
            ts = [train(wp, f"multin{n}_s{s}", "all", s, 1.2, "--subsample", n)]
            ts += [train(wp, f"fulln{n}_{sp}_s{s}", sp, s, 1.0, "--subsample", n, "--patience", 4000, "--plateau", 0.01) for sp in thin]
            v = [f"{a}n{n}_s{s}_g{g}" for a in ("multi", "full") for g in ("1", "2")]
            _, made = chunk(wp, f"n{n}_s{s}", v, ts, share=share, species=thin)
            dets += made[:4]; embs.append(made[4])
    ver = BASE + [x for a in (*arms, "multi", "full") for x in versions(a, ("1", "2"))]
    pairs = []
    for n in (100, 300, 1000):
        for g in ("1", "2"):
            pairs += [f"fulln{n}@g{g}:multin{n}@g{g}", f"multin{n}@g{g}:multi@g{g}", f"fulln{n}@g{g}:full@g{g}"]
    pairs += [f"full@g{g}:multi@g{g}" for g in ("1", "2")]
    evaluate(wp, out, ver, dets, embs, pairs_args(out, pairs, runs=(*arms, "multi", "full")))


def wp_f_01():
    wp, out, dets, embs = "WP-F-01", results("WP-F-01"), [], []
    t = add(f"{wp}_train", wp, "Vocos weitertrainieren (bis 12 h, Stopp bei Val-Mel-Plateau)", SA_TYPE, "data_gen/vocoder_vocos.py",
            ["train", "--resume", "--out", "vocos2", "--hours", 12, "--lr", 2e-4, "--stop-window", 20000], (8, 8, 4), hours=12,
            outputs=["data_gen/work/vocoder/vocos2/best.pt"])
    gen = [f"{a}_s{s}_g{g}" for a in ("multi", "full") for s in SEEDS for g in ("2", "1")]
    groups = [["copy", *gen[:2]], *[gen[k:k + 3] for k in range(2, len(gen), 3)]]
    for k, g in enumerate(groups):
        _, made = chunk(wp, f"{k}", g, [t], render="vocos2")
        dets += made[:4]; embs.append(made[4])
    plain = ["real", "copy_gl", *gen]
    with_voc = [f"{v}+{voc}" for v in ["copy", *gen] for voc in ("vocos", "vocos2", "bigvganft")]
    v = plain + with_voc
    compare = "data_gen/vocoder_compare.py", "python_cpu", ["--dir", out, "--vocoders", "vocos", "vocos2", "bigvganft"]
    evaluate(wp, out, v, dets, embs, compare)
    add(f"{wp}_copysyn", wp, "Copy-Synthesis gegen echte Rufe", "python_cpu", "data_gen/quality.py",
        ["copysyn", "--versions", "copy_gl", "copy+vocos", "copy+vocos2", "copy+bigvganft", "--out", out, "--workers", 6], (8, 0, 6),
        [f"{wp}_render_0"], 0.3, [f"{out}/vocoder_copy.csv"])


# ------------------------------------------------------------------------------------------------ smoke tests
def smoke():
    """short runs on 'smoke*' names; tables in work/smoke_wp_f/. The smoke* outputs under work/ are removed by hand afterwards."""
    w, out = "WP-F-06", "data_gen/work/smoke_wp_f"
    tiny = ("--steps", 120, "--batch", 8)
    mini = lambda wp, name, title, *a: add(f"{wp}_smoke_{name}", wp, title, "python_gpu", "data_gen/train.py", train_args(*a), (10, 8, 4), hours=0.25)
    ts = [mini("WP-F-03", f"train_{sp}", f"Rauchtest --init {sp}", sp, 0, f"smokewham_{sp}_s0", "--init", "multi_s0", *tiny) for sp in ("flamingo", "house_sparrow")]
    ts.append(mini("WP-F-07", "train", "Rauchtest --attr-dropout", "all", 0, "smokemultisep_s0", "--attr-dropout", 0.1, *tiny))
    ts.append(mini("WP-F-09", "train_multi", "Rauchtest --subsample multi", "all", 0, "smokemultin100_s0", "--subsample", 100, *tiny))
    ts += [mini("WP-F-09", f"train_{sp}", f"Rauchtest --subsample {sp}", sp, 0, f"smokefulln100_{sp}_s0", "--subsample", 100, *tiny) for sp in ("flamingo", "house_sparrow")]
    # killed mid-run, then continued; batch 48 as in the real runs, so this also measures the memory of a training
    cmd = f"{PY} data_gen/train.py " + " ".join(map(str, train_args("all", 0, "smokemultilong_s0", "--steps", 1500)))
    ts.append("WP-F-05_smoke_resume")
    tasks[ts[-1]] = dict(title="Rauchtest --resume nach Abbruch", work_package="WP-F-05", type="shell", command=f"timeout -s KILL 100 {cmd}; {cmd}",
                         priority=PRIO["WP-F-05"], depends_on=[], resources=dict(ram_gb=14, vram_gb=8, cpu_threads=4, timeout_s=1800), _hours=0.1)
    gen = ["smokewham_s0_g1.5", "smokemultilong_s0_g1.5", "smokemultisep_s0_g2a1", "smokemultin100_s0_g2", "smokefulln100_s0_g2"]
    _, made = chunk(w, "smoke", gen, ts, share=0.2, species=("flamingo", "house_sparrow"), limit=64)
    vcmd = f"{SA_PY} data_gen/vocoder_vocos.py train --resume --out smokevocos --hours 0.04 --lr 2e-4 --stop-window 200 --stop-hold 0 --eval-every 100"
    tasks["WP-F-01_smoke_train"] = dict(title="Rauchtest Vocos --resume", work_package="WP-F-01", type="shell", command=f"timeout -s KILL 90 {vcmd}; {vcmd}",
                                        priority=PRIO["WP-F-01"], depends_on=[], resources=dict(ram_gb=14, vram_gb=8, cpu_threads=4, timeout_s=1800), _hours=0.1)
    voc_in = ["copy", "multi_s0_g2", "full_s0_g2"]
    vout, vmade = chunk("WP-F-01", "smoke", voc_in, ["WP-F-01_smoke_train"], share=0.2, render="smokevocos", limit=25)
    all_v = ["real", "copy_gl", "multi_s0_g2", "full_s0_g2", *gen, *vout, *(f"{v}+vocos" for v in voc_in)]
    pairs = ["smokemultilong@g1.5:multi@g2", "smokemultisep@g2a1:multi@g2", "smokefulln100@g2:smokemultin100@g2", "smokewham@g1.5:full@g2"]
    evaluate(w, out, all_v, made[:4] + vmade[:4], [made[4], vmade[4]],
             pairs_args(out, pairs, runs=("smokemultilong", "smokewham"), best=("smokemultilong", "multi", "g1.5", "g2")), 0.25)
    add("WP-F-01_smoke_compare", "WP-F-01", "Rauchtest vocoder_compare", "python_cpu", "data_gen/vocoder_compare.py",
        ["--dir", out, "--vocoders", "vocos", "smokevocos"], (8, 0, 2), [f"{w}_metrics"], 0.25)
    add("WP-F-01_smoke_copysyn", "WP-F-01", "Rauchtest copysyn", "python_cpu", "data_gen/quality.py",
        ["copysyn", "--versions", "copy_gl", "copy+smokevocos", "--out", out, "--workers", 4], (6, 0, 4), ["WP-F-01_render_smoke"], 0.25)
    fidelity_task("WP-F-07", "WP-F-07_smoke_fidelity", "Rauchtest fidelity", ["multi_s0_g2", "full_s0_g2", *gen], out, [f"{w}_calls_smoke"])
    # the old versions must come out as in results/
    reg = f"{out}/regress"
    old = ["real", "multi_s0_g2", "full_s1_g1", "multi_s0_g2+vocos"]
    s = add(f"{w}_smoke_regress_score", w, "Rauchtest: alte Versionen wie results/ (score)", "python_cpu", "data_gen/detect.py",
            ["score", "--versions", *old, "--out", reg], (8, 0, 2), hours=0.25)
    add(f"{w}_smoke_regress_metrics", w, "Rauchtest: alte Versionen wie results/ (metrics)", "python_gpu", "data_gen/metrics.py",
        ["--versions", *old, "--out", reg], (8, 3, 8), [s], 0.25)
    add(f"{w}_smoke_regress_prdc", w, "Rauchtest: alte Versionen wie results/ (prdc)", "python_cpu", "data_gen/quality.py",
        ["prdc", "--versions", "multi_s0_g2", "full_s1_g1", "--out", reg, "--workers", 2], (6, 0, 2), [s], 0.25)
    # every id reads <WP>_smoke_*
    name = {}
    for t in tasks:
        wp, rest = t[:7], t[8:]
        name[t] = t if rest.startswith("smoke") else f"{wp}_smoke_{rest.removesuffix('_smoke')}"
    for t in list(tasks):
        d = tasks.pop(t)
        d["depends_on"] = [name[x] for x in d["depends_on"]]
        tasks[name[t]] = d


# ------------------------------------------------------------------------------------------------
def job_type() -> None:
    p = TASKS / "job_types.json"
    t = json.loads(p.read_text()) if p.exists() else {}
    t.setdefault(SA_TYPE, dict(description="Python-Skript in der Vocoder-/BirdSet-venv (work/t2a/stable-audio-3), mit GPU",
                               cmd=[SA_PY, "{script}", "*args"],
                               resources=dict(kind="gpu", ram_gb=8, vram_gb=8, cpu_threads=4, timeout_s=3600)))
    tmp = p.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(t, indent=2, ensure_ascii=False) + "\n"); tmp.replace(p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    job_type()
    if a.smoke:
        smoke()
    else:
        wp_f_06(); wp_f_05(); wp_f_07(); wp_f_03(); wp_f_01(); wp_f_09()
    missing = {d for t in tasks.values() for d in t["depends_on"]} - set(tasks)
    assert not missing, missing
    draft = TASKS / "draft"; draft.mkdir(exist_ok=True)
    summary: dict[str, list[float]] = {}
    for tid, t in tasks.items():
        s = summary.setdefault(t["work_package"], [0, 0.0, 0.0])
        h = t.pop("_hours")
        s[0] += 1
        s[1 if t["resources"]["vram_gb"] else 2] += h
        for state in ("open", "running", "done", "failed"):
            assert not (TASKS / state / f"{tid}.json").exists() or a.smoke, f"{tid} is already {state}"
        (draft / f"{tid}.json").write_text(json.dumps(t, indent=2, ensure_ascii=False) + "\n")
    for wp, (n, g, c) in sorted(summary.items()):
        print(f"{wp}: {n} Tasks, ~{g:.0f} GPU-h, ~{c:.0f} CPU-h")
    print(f"{len(tasks)} Tasks in {draft}")


if __name__ == "__main__":
    main()
