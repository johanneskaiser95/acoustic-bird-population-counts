#!/usr/bin/env python3
"""All WP-E-02 training runs as one queue with a fixed number of parallel GPU jobs; one process to watch and kill.

    CUDA_VISIBLE_DEVICES=0 setsid nohup $PY queue_train.py --jobs 3 [--patience 4000] > work/logs/queue.log 2>&1 &

Order: the pilot (hadada, flamingo), then seed by seed every run of that seed, so a stopped queue still leaves complete
seeds. A run with a DONE marker is skipped, so the queue can be restarted.
"""
from __future__ import annotations
import argparse, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import config as C

PILOT = [("match", "hadada", 0), ("full", "hadada", 0), ("full", "flamingo", 0)]


def runs() -> list[tuple[str, str, int]]:
    out = list(PILOT)
    for s in C.SEEDS:
        out += [("multi", "all", s)] + [(arm, sp, s) for arm in ("match", "full") for sp in C.SPECIES]
    return list(dict.fromkeys(out))


def tag(arm: str, sp: str, seed: int) -> str:
    return f"multi_s{seed}" if arm == "multi" else f"{arm}_{sp}_s{seed}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--patience", type=int, default=0, help="early stopping for the 'full' runs only")
    ap.add_argument("--plateau", type=float, default=0.0, help="see train.py --plateau")
    ap.add_argument("--only", nargs="*", help="tags to run (default: all)")
    a = ap.parse_args()
    todo = [r for r in runs() if not a.only or tag(*r) in a.only]
    (C.WORK / "logs").mkdir(parents=True, exist_ok=True)

    def one(r):
        arm, sp, seed = r
        t = tag(*r)
        if (C.WORK / "models" / t / "DONE").exists():
            return f"[skip] {t}"
        cmd = [sys.executable, "train.py", "--species", sp, "--seed", str(seed), "--tag", t,
               "--steps", "matched" if arm == "match" else str(C.BUDGET)]
        if arm == "full" and a.patience:
            cmd += ["--patience", str(a.patience), "--plateau", str(a.plateau)]
        t0 = time.time()
        for attempt in range(3):          # a CUDA OOM from another GPU job once failed the whole queue in a minute
            with open(C.WORK / "logs" / f"{t}.log", "w") as f:
                rc = subprocess.run(cmd, cwd=C.HERE, stdout=f, stderr=subprocess.STDOUT).returncode
            if rc == 0:
                break
            time.sleep(300)
        return f"{'done' if rc == 0 else f'FAILED rc={rc}'} {t} {time.time() - t0:.0f}s attempts {attempt + 1}"

    print(f"{len(todo)} runs, {a.jobs} parallel", flush=True)
    with ThreadPoolExecutor(a.jobs) as pool:
        for m in pool.map(one, todo):
            print(time.strftime("%H:%M:%S"), m, flush=True)
    print("QUEUE DONE", flush=True)


if __name__ == "__main__":
    main()
