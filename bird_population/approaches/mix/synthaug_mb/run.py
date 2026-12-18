#!/usr/bin/env python3
"""WP-F-12: synthaug_new's steps with its paths pointed here. Arm A stays the counters of WP-G-10; the swapped positions are the same.

    $PY run.py pools                     conditions of WP-G-10 with new twin paths, calls.csv per arm
    $PY run.py prereg                    freeze before the first training (refuses to overwrite)
    $PY run.py build <species> <arm>     clip set, checked against arm A
    $PY run.py train <species> <arm> <seed>
    $PY run.py infer <species> <arm>
    $PY run.py dev | eval                decision on dev, then eval once with all CRNN switch sets
"""
from __future__ import annotations
import hashlib, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "synthaug_new"))
import arms as AR  # noqa: E402

OLD_DATA = AR.DATA
AR.DATA = AR.ROOT / "data/mix/synthaug_mb"
AR.RESULTS, AR.PREREG, AR.PREDICTIONS = HERE / "results", HERE / "prereg.json", HERE / "predictions.csv"
AR.GENERATOR = "multibudget_s0_g1"
_clips, _model = AR.clips_dir, AR.model_dir


def clips_dir(sp: str, arm: str) -> Path:
    return OLD_DATA / "clips" / sp / arm if arm == "A" else _clips(sp, arm)


def model_dir(sp: str, arm: str, seed: int) -> Path:
    return OLD_DATA / "models" / f"{sp}_{arm}_seed{seed}" if arm == "A" else _model(sp, arm, seed)


AR.clips_dir, AR.model_dir = clips_dir, model_dir


def pools() -> None:
    import pandas as pd
    import pools as P
    for sp in AR.SPECIES:
        out = AR.pool_dir(sp) / "conditions.csv"
        c = pd.read_csv(OLD_DATA / "pools" / sp / "conditions.csv")
        c["gen"] = [str(AR.pool_dir(sp) / "gen" / f"{i:05d}.wav") for i in range(len(c))]
        out.parent.mkdir(parents=True, exist_ok=True)
        c.to_csv(out, index=False)
        P.write_arms(sp, c)


def freeze() -> None:
    import prereg as PR
    print(PR.write(AR.PREREG)["sha256"])


def _content():
    """the WP-G-10 record plus what differs here; check() recomputes it through this function"""
    import prereg as PR
    base = _content.base()
    base.update(wp="WP-F-12", arm_A="the counters of WP-G-10, not retrained; twins replace the same positions",
                run_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return base


def main() -> None:
    import prereg as PR
    _content.base = PR.content
    PR.content = _content
    a = sys.argv[1:]
    if a[0] == "pools":
        return pools()
    if a[0] == "prereg":
        return freeze()
    if a[0] == "build":
        import build as B
        B.build(a[1], a[2])
        return print(B.check(a[1], a[2]))
    if a[0] == "train":
        import train as T
        return print(T.train(a[1], a[2], int(a[3])))
    sys.argv = [a[0], *a[1:]]
    if a[0] == "infer":
        import infer as I
        return I.main()
    import evaluate as E
    if a[0] == "dev":
        sys.argv = ["evaluate.py", "dev"]
    else:
        sys.argv = ["evaluate.py", "eval", "--factorial"]
    return E.main()


if __name__ == "__main__":
    main()
