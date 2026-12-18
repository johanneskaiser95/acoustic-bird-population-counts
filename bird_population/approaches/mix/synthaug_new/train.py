#!/usr/bin/env python3
"""Train one counter of one arm with the original training code.

    CUDA_VISIBLE_DEVICES=0 $PY train.py <species> <arm> --seed S [--max-epochs N] [--out DIR]
    -> data/mix/synthaug/models/<species>_<arm>_seed<S>/{best.pt, log.csv, time.json}

flamingo: r1_yang_crnn/crnn.py train(seed, out=...), its data folder SYN pointed at the arm's clip set.
quelea/ibis: archived/crnn_r1/train.py train(name, seed). It has no output argument and writes next to its own
__file__ (results/<name>_seed<s>/), which would overwrite the reference checkpoints. Its module global __file__ is
therefore pointed into a staging folder whose results/<name>_seed<s> is a symlink to the arm's model folder; its
SPECIES[name]['data'] is pointed at the arm's clip set. No line of either training loop is copied. DataLoader workers
read the patched globals from the forked parent (checked).
"""
from __future__ import annotations
import argparse, json, multiprocessing as mp, os, time
from pathlib import Path
import arms as AR


def train(sp: str, arm: str, seed: int, max_epochs: int = 200, out: Path | None = None) -> Path:
    if mp.get_start_method() != "fork":
        raise SystemExit("DataLoader workers must inherit the patched data folder (fork start method)")
    out = Path(out) if out else AR.model_dir(sp, arm, seed)
    if (out / "best.pt").exists() and (out / "time.json").exists():
        print(f"{out} done, skipped"); return out / "best.pt"
    out.mkdir(parents=True, exist_ok=True)
    data = AR.clips_dir(sp, arm)
    if not AR.labels(sp, arm).exists():
        raise SystemExit(f"no clip set {data} (build.py {sp} {arm})")
    t0 = time.time()
    if sp == "flamingo":
        CR = AR.load(AR.R1 / "crnn.py", "synthaug_crnn_flamingo")
        CR.SYN, CR.SFX = data, AR.SPECIES[sp]["sfx"]
        CR.train(seed, max_epochs, out=out)
    else:
        T = AR.load(AR.CRNN_R1 / "train.py", "synthaug_train_r1")
        T.SPECIES = {**T.SPECIES, sp: {**T.SPECIES[sp], "data": data}}
        stage = AR.DATA / "models/.staging" / out.name
        (stage / "results").mkdir(parents=True, exist_ok=True)
        link = stage / "results" / f"{sp}_seed{seed}"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(out.resolve(), target_is_directory=True)
        T.__file__ = str(stage / "train.py")
        T.train(sp, seed, max_epochs)
    log = (out / "log.csv").read_text().splitlines()
    (out / "time.json").write_text(json.dumps(dict(species=sp, arm=arm, seed=seed, seconds=round(time.time() - t0, 1),
                                                   epochs=len(log) - 1, max_epochs=max_epochs,
                                                   gpu=os.environ.get("CUDA_VISIBLE_DEVICES")), indent=1))
    return out / "best.pt"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("species", choices=list(AR.SPECIES))
    ap.add_argument("arm", choices=AR.ARMS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--out", type=Path, help="smoke tests: somewhere other than models/")
    a = ap.parse_args()
    print(train(a.species, a.arm, a.seed, a.max_epochs, a.out))
