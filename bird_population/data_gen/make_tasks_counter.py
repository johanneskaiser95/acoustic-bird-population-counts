#!/usr/bin/env python3
"""Task graph of WP-A-02/03/04, the checks P-01..05 and WP-F-04 -> ../compute_tasks/draft/ (writes nothing else, nothing starts by itself).

    $PY data_gen/make_tasks_counter.py          all tasks
    $PY data_gen/make_tasks_counter.py --smoke  only the *_smoke_* tasks, with their results in throwaway folders

Why chunks: v5 has 144 aviaries, each of ~10k clips; a chunk (split, species, N) is one task per step, so one failure costs one chunk.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "compute_tasks/draft"
PY = "/home/johannes/projects/birds_counting/.venv/bin/python"
SA = "data_gen/work/t2a/stable-audio-3/.venv/bin/python"
CH = "data_gen/archive/scene/challenge.py"
H = 3600
P_A0203, P_A04, P_F04 = 28, 55, 25
SMOKE = "/tmp/claude-1000/-home-johannes-projects-bird-population/a49a21cf-4932-496e-82c6-fa5efce3d37d/scratchpad/counter_smoke"

GRID = {"v5": {"flamingo": [5, 8, 11, 15, 25, 52, 107, 161], "quelea": [30, 61, 100, 153], "hadada": [2, 4, 6, 8]},
        "v5mix": {"flamingo": [5, 8, 11, 15, 25, 52, 107, 161]}}
tasks: dict[str, dict] = {}


def add(id_: str, wp: str, title: str, *, command: str | None = None, script: str | None = None, args: list | None = None, gpu: bool = False, ram: float = 4, vram: float = 0,
        cpu: int = 2, timeout: float = H, prio: int = 0, deps: list | None = None, outputs: list | None = None) -> str:
    t = dict(title=title, work_package=wp, type="shell" if command else "python_gpu" if gpu else "python_cpu", priority=prio, depends_on=deps or [],
             resources=dict(ram_gb=ram, vram_gb=vram, cpu_threads=cpu, timeout_s=int(timeout)))
    if command:
        t["command"] = command
    else:
        t["script"], t["args"] = script, [str(x) for x in (args or [])]
    if outputs:
        t["outputs"] = outputs
    tasks[id_] = t
    return id_


def ch(tag: str, step: str, only: str | None = None, env: str = "") -> str:
    return f"CHALLENGE_TAG={tag} CUDA_VISIBLE_DEVICES=0 {env} {PY} {CH} {step}" + (f" --only {only}" if only else "")


def chunks(tag: str) -> list[tuple[str, int, int]]:
    """(prefix, N, aviaries in it)"""
    return [(f"{split}_{sp}_N{n:03d}", n, 3 * (2 if tag == "v5" and sp == "flamingo" else 1)) for sp, pops in GRID[tag].items() for split in ("dev", "eval") for n in pops]


def scene_set(tag: str, wp="WP-A-02", prio=P_A0203) -> list[str]:
    """configs -> banks -> compose -> merge -> aria -> features -> crnn; returns the tasks that finish it. Speeds: smoke test + v4 logs."""
    p = f"{wp}_{tag}"
    cfg = add(f"{p}_configs", wp, f"{tag}: Szenen-Konfigurationen aus prereg und Belegungsregel", command=ch(tag, "configs"), prio=prio, timeout=600, outputs=[f"data_gen/archive/scene/configs/challenge_{tag}/"])
    composed, arias, feats, crnns = [], [], [], []
    frac = 0.5 if tag == "v5mix" else 1.0        # half of the positions need no generation
    for c, n, avs in chunks(tag):
        calls = n * 20 * avs * frac
        b = add(f"{p}_banks_{c}", wp, f"{tag}: Rufbank {c}", command=ch(tag, "banks", c), ram=8, vram=5, cpu=2, timeout=max(1800, calls / 4), prio=prio, deps=[cfg])
        comp_min = (0.5 + n / 16) * avs
        composed.append(add(f"{p}_compose_{c}", wp, f"{tag}: Volieren zusammensetzen {c}", command=ch(tag, "compose", c, "COMPOSE_WORKERS=12"), ram=14, cpu=12, timeout=max(1800, comp_min * 240), prio=prio, deps=[b]))
    m = add(f"{p}_merge", wp, f"{tag}: Volieren je Split verlinken", command=ch(tag, "merge"), ram=2, cpu=1, timeout=1800, prio=prio, deps=composed)
    for c, n, avs in chunks(tag):
        a = add(f"{p}_aria_{c}", wp, f"{tag}: ARIA {c}", command=ch(tag, "aria", c), ram=10, vram=8, cpu=4, timeout=avs * 10_000 / 23 * 3, prio=prio, deps=[m])
        arias.append(a)
        feats.append(add(f"{p}_features_{c}", wp, f"{tag}: Baseline-Merkmale {c}", command=ch(tag, "features", c), ram=16, vram=3, cpu=8, timeout=avs * 3600, prio=prio, deps=[a]))
        crnns.append(add(f"{p}_crnn_{c}", wp, f"{tag}: Referenz-CRNN {c}", command=ch(tag, "crnn", c), ram=12, vram=4, cpu=2, timeout=avs * 900, prio=prio, deps=[m]))
    fm = add(f"{p}_features_merge", wp, f"{tag}: Merkmale zusammenführen", command=ch(tag, "features_merge"), ram=2, cpu=1, timeout=600, prio=prio, deps=feats)
    ev = add(f"{p}_evaluate", wp, f"{tag}: Baseline, Referenz, Yang auf dem Satz", command=ch(tag, "evaluate"), ram=4, cpu=2, timeout=1800, prio=prio, deps=[fm, *crnns])
    fa = add(f"WP-A-03_{tag}_factorial", "WP-A-03", f"{tag}: 16 Schalter", script="approaches/ablation/synthetic/v5.py", args=[tag, "factorial"], ram=16, cpu=2, timeout=4 * H, prio=prio, deps=[fm, *crnns])
    s2r = add(f"{p}_sim2real", wp, f"{tag}: Sim-to-real-Prüfung auf dev", script="approaches/ablation/synthetic/v5.py", args=[tag, "sim2real"], ram=4, cpu=2, timeout=1800, prio=prio, deps=[fa], outputs=[f"approaches/ablation/synthetic/results/{'' if tag == 'v5' else tag + '/'}sim2real.json"])
    return [ev, s2r]


def full() -> None:
    # A-01/A-02/A-03 primary set
    v5_end = scene_set("v5")
    v5mix_end = scene_set("v5mix")
    h4 = add("WP-A-04_h4_counters", "WP-A-04", "H4: G-10-Zähler A, B auf v5 Wiederholung 1", script="approaches/ablation/synthetic/counters_v5.py", args=["v5"], gpu=True, ram=14, vram=8, cpu=2, timeout=8 * H, prio=P_A0203, deps=["WP-A-02_v5_merge"],
             outputs=["data/data_gen/challenge_v5/*/crnn_synth/"])
    add("WP-A-03_hypotheses", "WP-A-03", "H1-H4 auf v5, Crossover, Flock nach N und Belegung; berichtet die Sim-to-real-Prüfung mit", script="approaches/ablation/synthetic/v5.py", args=["v5", "hypotheses"], ram=8, cpu=2, timeout=2 * H, prio=P_A0203, deps=[*v5_end, h4],
        outputs=["approaches/ablation/synthetic/results/hypotheses.csv", "approaches/ablation/synthetic/results/crossover.csv"])
    add("WP-A-03_hypotheses_v5mix", "WP-A-03", "Gegenprobe: H1-H3 auf v5mix (1:1 echt + generiert)", script="approaches/ablation/synthetic/v5.py", args=["v5mix", "hypotheses"], ram=8, cpu=2, timeout=2 * H, prio=P_A0203, deps=v5mix_end,
        outputs=["approaches/ablation/synthetic/results/v5mix/hypotheses.csv"])
    # P-checks and A-04 part 1: minutes of CPU, nothing depends on v5
    conf = "approaches/ablation/confirm"
    for name, title, ram in (("counters", "P-01 Flock auf 23 anderen Zählern", 4), ("days", "P-02 gepaarter Tagestest Flamingo", 6), ("inventory", "P-05 Belegungsfaktor auf Inventarpaaren", 2)):
        pid = f"WP-A-04_{title[:4].replace('-', '').lower()}"
        pre = add(f"{pid}_prereg", "WP-A-04", f"{title}: Regel einfrieren", script=f"{conf}/{name}.py", args=["prereg"], ram=2, cpu=1, timeout=600, prio=P_A04)
        add(f"{pid}_evaluate", "WP-A-04", title, script=f"{conf}/{name}.py", args=["evaluate"], ram=ram, cpu=2, timeout=H, prio=P_A04, deps=[pre], outputs=[f"approaches/ablation/results/confirm_{name}.json"])
    add("WP-A-04_p03_aviaries", "WP-A-04", "P-03 Jackknife und Bootstrap über die Flamingo-Volieren", script=f"{conf}/aviaries.py", ram=4, cpu=2, timeout=H, prio=P_A04, outputs=["approaches/ablation/results/confirm_aviaries.csv"])
    add("WP-A-04_p04_factor", "WP-A-04", "P-04 Zerlegung des Faktors, nur dev", script=f"{conf}/factor.py", ram=4, cpu=2, timeout=H, prio=P_A04, outputs=["approaches/ablation/results/confirm_factor_dev.csv"])
    add("WP-A-04_part1_switch", "WP-A-04", "Schalter synth: 16 Kombinationen je Arm A, B, C, je Seed", script=f"{conf}/switch_synth.py", ram=10, cpu=2, timeout=4 * H, prio=P_A04, outputs=["approaches/ablation/results/synth_factorial.csv", "approaches/ablation/results/synth_interactions.csv"])
    # WP-F-04 (= A-04 part 2): 2 models x 2 vocoders x 3 seeds x 3 species x {pure, 1:1 real}
    w = "WP-F-04"
    runs = "data_gen/work/counter/runs"
    trained = []
    for model, g in (("multi", 2), ("full", 1)):
        for s in (0, 1, 2):
            v = f"{model}_s{s}_g{g}"
            sp = add(f"{w}_specs_{v}", w, f"Spektrogramme {v} (2000 Rufe je Art, Trainingsbedingungen)", script="data_gen/counter_render.py", args=["specs", "--version", v], gpu=True, ram=8, vram=6, cpu=2, timeout=3 * H, prio=P_F04, outputs=[f"data_gen/work/counter/spec/{v}/"])
            for voc in ("gl64", "bigvganft"):
                r = add(f"{w}_render_{v}_{voc}", w, f"{v} rendern mit {voc}", command=f"CUDA_VISIBLE_DEVICES=0 {PY if voc == 'gl64' else SA} data_gen/counter_render.py render --version {v} --vocoder {voc}", ram=8, vram=6, cpu=2, timeout=3 * H, prio=P_F04, deps=[sp], outputs=[f"data_gen/work/counter/train/{v}.{voc}/"])
                src = f"{v}.{voc}"
                for species in ("flamingo", "quelea", "hadada"):
                    for mix in ("", "real+"):
                        tid = f"{w}_train_{species}_{'mix_' if mix else ''}{v}_{voc}"
                        trained.append(add(tid, w, f"CRNN {species} auf {mix}{src}, Seed {s}", command=f"CUDA_VISIBLE_DEVICES=0 {PY} data_gen/archive/downstream.py {species} '{mix}{src}' --seed {s} --gen-root data_gen/work/counter/train --out {runs}",
                                           ram=10, vram=3, cpu=4, timeout=2 * H, prio=P_F04, deps=[r], outputs=[f"{runs}/{species}__{mix}{src}__s{s}.json"]))
    add(f"{w}_table", w, "Zählfehler je Modell und Vocoder, Kontraste; auch WP-A-04 Teil 2", script="data_gen/counter_table.py", ram=2, cpu=1, timeout=600, prio=P_F04, deps=trained, outputs=["data_gen/results/wp_f/WP-F-04/counter_summary.csv"])


def smoke() -> None:
    w, t = "WP-A-02", "v5smoke"
    p = f"{w}_smoke"
    s = f"{SMOKE}/ablation"
    c = add(f"{p}_configs", w, "Rauchtest v5: Konfigurationen", command=ch(t, "configs"), timeout=300)
    b = add(f"{p}_banks", w, "Rauchtest v5: Rufbänke", command=ch(t, "banks"), ram=8, vram=5, timeout=1800, deps=[c])
    m0 = add(f"{p}_compose", w, "Rauchtest v5: Zusammensetzen", command=ch(t, "compose", None, "COMPOSE_WORKERS=8"), ram=10, cpu=8, timeout=1800, deps=[b])
    m = add(f"{p}_merge", w, "Rauchtest v5: Verlinken", command=ch(t, "merge"), timeout=300, deps=[m0])
    ar, fe = [], []
    for split in ("dev", "eval"):
        for sp in ("flamingo", "quelea", "hadada"):
            only = f"{split}_{sp}"
            a = add(f"{p}_aria_{only}", w, f"Rauchtest v5: ARIA {only}", command=ch(t, "aria", only), ram=10, vram=8, cpu=4, timeout=1800, deps=[m])
            fe.append(add(f"{p}_features_{only}", w, f"Rauchtest v5: Merkmale {only}", command=ch(t, "features", only), ram=16, vram=3, cpu=8, timeout=1800, deps=[a]))
    fm = add(f"{p}_features_merge", w, "Rauchtest v5: Merkmale zusammenführen", command=ch(t, "features_merge"), timeout=300, deps=fe)
    cr = add(f"{p}_crnn", w, "Rauchtest v5: CRNN", command=ch(t, "crnn"), ram=8, vram=4, timeout=1800, deps=[m])
    ev = add(f"{p}_evaluate", w, "Rauchtest v5: challenge evaluate", command=ch(t, "evaluate"), timeout=600, deps=[fm, cr])
    fa = add(f"{p}_factorial", w, "Rauchtest v5: 16 Schalter", script="approaches/ablation/synthetic/v5.py", args=[t, "factorial", "--out", s], ram=8, timeout=1800, deps=[fm, cr])
    sr = add(f"{p}_sim2real", w, "Rauchtest v5: Sim-to-real", script="approaches/ablation/synthetic/v5.py", args=[t, "sim2real", "--out", s], timeout=600, deps=[fa])
    co = add(f"{p}_h4", w, "Rauchtest v5: G-10-Zähler", script="approaches/ablation/synthetic/counters_v5.py", args=[t, "--seeds", "2"], gpu=True, ram=8, vram=4, timeout=1800, deps=[m])
    add(f"{p}_hypotheses", w, "Rauchtest v5: Hypothesen und Abbildung", script="approaches/ablation/synthetic/v5.py", args=[t, "hypotheses", "--out", s], timeout=600, deps=[sr, co, ev])

    c2 = f"{SMOKE}/confirm"
    conf = "approaches/ablation/confirm"
    env = f"mkdir -p {c2} && CONFIRM_RES={c2}"
    q = " > /dev/null"             # only whether it runs; the numbers come from the frozen run
    add("WP-A-04_smoke_confirm", "WP-A-04", "Rauchtest P-01..05 und Schalter synth, Ausgaben verworfen",
        command=" && ".join(f"{env} {PY} {conf}/{x}{q}" for x in ("counters.py prereg", "counters.py evaluate", "days.py prereg", "days.py evaluate", "aviaries.py", "factor.py", "inventory.py prereg", "inventory.py evaluate", "switch_synth.py --species ibis --max-seeds 1")),
        ram=8, cpu=2, timeout=1800)

    w = "WP-F-04"
    r = f"{SMOKE}/counter"
    sp = add(f"{w}_smoke_specs", w, "Rauchtest Rufe für den Zähler: Spektrogramme", script="data_gen/counter_render.py", args=["specs", "--version", "full_s0_g1", "--limit", "60", "--root", r], gpu=True, ram=8, vram=6, timeout=900)
    gl = add(f"{w}_smoke_gl", w, "Rauchtest: Griffin-Lim", command=f"CUDA_VISIBLE_DEVICES=0 {PY} data_gen/counter_render.py render --version full_s0_g1 --vocoder gl64 --limit 60 --root {r}", ram=8, vram=6, timeout=900, deps=[sp])
    bv = add(f"{w}_smoke_bigvgan", w, "Rauchtest: BigVGAN-FT (Stable-Audio-venv)", command=f"CUDA_VISIBLE_DEVICES=0 {SA} data_gen/counter_render.py render --version full_s0_g1 --vocoder bigvganft --limit 60 --root {r}", ram=8, vram=8, timeout=900, deps=[sp])
    tr = add(f"{w}_smoke_train", w, "Rauchtest: CRNN 1 Epoche, rein und 1:1", command=f"CUDA_VISIBLE_DEVICES=0 {PY} data_gen/archive/downstream.py hadada full_s0_g1.gl64 real+full_s0_g1.bigvganft --seed 0 --gen-root {r}/train --out {r}/runs --max-epochs 1 --per-n 3", ram=8, vram=3, timeout=1500, deps=[gl, bv])
    add(f"{w}_smoke_table", w, "Rauchtest: Tabelle", script="data_gen/counter_table.py", args=["--runs", f"{r}/runs", "--out", f"{r}/table"], timeout=300, deps=[tr])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    (smoke if a.smoke else full)()
    DRAFT.mkdir(parents=True, exist_ok=True)
    for i, t in tasks.items():
        (DRAFT / f"{i}.json").write_text(json.dumps({"id": i, **t}, indent=1, ensure_ascii=False))     # scheduler status needs the id in a draft
    print(f"{len(tasks)} tasks -> {DRAFT}")
