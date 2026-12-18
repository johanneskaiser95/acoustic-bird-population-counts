#!/usr/bin/env python3
"""WP-GV-01 as scheduler tasks (~/projects/scheduler/TASKS.md). The chain: spectrograms -> twins per vocoder -> gates ->
pools -> clip sets -> counters -> per-clip counts -> score. Counters split between PC and cluster as prereg_vocoder.json
"machines" says; the cluster pushes the clip set once (rsync skips files it already has) and pulls only the model folder.

    python3 make_tasks.py <out dir>        normally ~/projects/bird_population/compute_tasks/draft
"""
import json, sys
from pathlib import Path

WP = "WP-GV-01"
GVV = "data/mix/griffin_vs_vocoder/scripts/gvv.py"
SA = "/home/johannes/projects/bird_population/data_gen/work/t2a/stable-audio-3/.venv/bin/python"
VARIANTS = {"mb0_gl64": "C", "mb0_vocos": "CB", "mb0_bigvganft": "CB",
            "mb1_vocos": "C", "mb1_bigvganft": "C", "mb2_vocos": "C", "mb2_bigvganft": "C"}
CLUSTER = {("mb0_bigvganft", "C")} | {(v, "C") for v in VARIANTS if v[2] in "12"}
SEEDS = range(10)
H = 3600


def res(kind, ram, vram, thr, hours):
    return {"ram_gb": ram, "vram_gb": vram, "cpu_threads": thr, "timeout_s": int(hours * H)}


def task(id_, title, type_, args=None, command=None, depends=(), resources=None, **extra):
    t = {"title": title, "work_package": WP, "type": type_, "priority": 5, "depends_on": list(depends),
         "resources": resources, "cwd": "."}
    if command:
        t["command"] = command
    else:
        t["script"], t["args"] = GVV, [str(a) for a in args]
    return id_, {**t, **extra}


def tasks():
    out = []
    for k in (0, 1, 2):
        out.append(task(f"{WP}_specs_mb{k}", f"Spektrogramme multibudget_s{k}_g1", "python_gpu", ["specs", k],
                        resources=res("gpu", 10, 14, 4, 3)))
    renders = []
    for k in (0, 1, 2):
        for voc in ("gl64", "vocos", "bigvganft"):
            if voc == "gl64" and k:
                continue
            i = f"{WP}_render_mb{k}_{voc}"
            renders.append(i)
            dep = [f"{WP}_specs_mb{k}"]
            if voc == "gl64":         # the Griffin-Lim of gen_twins.py ran in this venv
                out.append(task(i, f"Zwillinge mb{k} {voc}", "python_gpu", ["render", k, voc], depends=dep,
                                resources=res("gpu", 8, 8, 4, 2)))
            else:                     # vocos and BigVGAN live in the vocoder venv (data_gen/vocode.py)
                out.append(task(i, f"Zwillinge mb{k} {voc}", "shell", command=f"{SA} {GVV} render {k} {voc}", depends=dep,
                                resources=res("gpu", 8, 10, 4, 3)))
    out.append(task(f"{WP}_check", "Gates G1, G2 und Hörproben", "python_cpu", ["check"], depends=renders,
                    resources=res("cpu", 8, 0, 2, 2)))
    infer_deps = {0: [], 1: [], 2: []}
    for v, arms in VARIANTS.items():
        k = int(v[2])
        out.append(task(f"{WP}_pools_{v}", f"Pools {v}", "python_cpu", ["pools", v], depends=[f"{WP}_check"],
                        resources=res("cpu", 4, 0, 2, 1)))
        for arm in arms:
            b = f"{WP}_build_{v}_{arm}"
            out.append(task(b, f"Clips {v} Arm {arm}, Gate G3", "python_cpu", ["build", v, arm],
                            depends=[f"{WP}_pools_{v}"], resources=res("cpu", 24, 0, 16, 4)))
            for s in SEEDS:
                i = f"{WP}_train_{v}_{arm}_s{s}"
                infer_deps[k].append(i)
                extra = {}
                if (v, arm) in CLUSTER:
                    model = f"data/mix/griffin_vs_vocoder/data/runs/{v}/models/flamingo_{arm}_seed{s}"
                    extra["remote"] = {"host": "uni", "only": True, "est_h": 0.5, "timeout_s": 6 * H, "marker": "time.json",
                                       "push": [GVV.rsplit("/", 1)[0] + "/*.py", "approaches/mix/synthaug_new/*.py",
                                                "approaches/r1_yang_crnn/crnn.py",
                                                f"data/mix/griffin_vs_vocoder/data/runs/{v}/clips/flamingo/{arm}/"],
                                       "pull": [model]}
                out.append(task(i, f"Zähler {v} Arm {arm} Seed {s}" + (" (Cluster)" if extra else ""), "python_gpu",
                                ["train", v, arm, s], depends=[b], resources=res("gpu", 16, 4, 6, 4), **extra))
    for k in (0, 1, 2):
        out.append(task(f"{WP}_infer_mb{k}", f"Clip-Zählungen aller Zähler mb{k}", "python_gpu", ["infer", k],
                        depends=infer_deps[k], resources=res("gpu", 32, 10, 14, 10)))
    out.append(task(f"{WP}_score", "Auswertung nach prereg_vocoder.json", "python_cpu", ["score"],
                    depends=[f"{WP}_infer_mb{k}" for k in (0, 1, 2)], resources=res("cpu", 8, 0, 2, 1)))
    return out


if __name__ == "__main__":
    d = Path(sys.argv[1]); d.mkdir(parents=True, exist_ok=True)
    ts = tasks()
    for i, t in ts:
        (d / f"{i}.json").write_text(json.dumps(t, indent=1, ensure_ascii=False))
    n_cl = sum("remote" in t for _, t in ts)
    print(f"{len(ts)} tasks -> {d} ({n_cl} counters on the cluster, "
          f"{sum('_train_' in i for i, _ in ts) - n_cl} on the PC)")
