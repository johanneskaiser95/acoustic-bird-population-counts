#!/usr/bin/env python3
"""WP-F-13: arm C of synthaug_new for one generator, paths pointed at data/mix/synthaug_gen/<generator>.

    $PY run.py <generator> pools
    $PY run.py <generator> build <species>
    $PY run.py <generator> train <species> <seed>
    $PY run.py <generator> infer <species>
"""
from __future__ import annotations
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "synthaug_new"))
import arms as AR  # noqa: E402

GENERATORS = ("multi_s0_g1", "multi_s0_g2", "full_s0_g1", "multibudget_s0_g1")
FLAMINGO_SEEDS, OTHER_SEEDS = list(range(10)), [0, 1, 2]
G10, F12 = AR.DATA, AR.ROOT / "data/mix/synthaug_mb"
_clips, _model = AR.clips_dir, AR.model_dir


def seeds(sp: str, gen: str) -> list[int]:
    if sp != "flamingo":
        return [] if gen == "multibudget_s0_g1" else OTHER_SEEDS   # WP-F-12 has them
    return FLAMINGO_SEEDS[3:] if gen == "multibudget_s0_g1" else FLAMINGO_SEEDS


def point(gen: str) -> None:
    """everything of `gen` in its own folder; arm A at WP-G-10; multibudget's clips and seeds 0-2 at WP-F-12"""
    assert gen in GENERATORS, gen
    AR.DATA, AR.GENERATOR = AR.ROOT / "data/mix/synthaug_gen" / gen, gen
    AR.RESULTS, AR.PREREG, AR.PREDICTIONS = HERE / "results", HERE / "prereg.json", HERE / "predictions.csv"
    reused = gen == "multibudget_s0_g1"

    def clips_dir(sp: str, arm: str) -> Path:
        if arm == "A":
            return G10 / "clips" / sp / "A"
        return F12 / "clips" / sp / arm if reused else _clips(sp, arm)

    def model_dir(sp: str, arm: str, seed: int) -> Path:
        if arm == "A":
            return G10 / "models" / f"{sp}_A_seed{seed}"
        return F12 / "models" / f"{sp}_{arm}_seed{seed}" if reused and seed < 3 else _model(sp, arm, seed)

    AR.clips_dir, AR.model_dir = clips_dir, model_dir
    AR.SEEDS["flamingo"]["C"] = FLAMINGO_SEEDS


def pools() -> None:
    import pandas as pd
    import pools as P
    for sp in AR.SPECIES:
        c = pd.read_csv(G10 / "pools" / sp / "conditions.csv")
        c["gen"] = [str(AR.pool_dir(sp) / "gen" / f"{i:05d}.wav") for i in range(len(c))]
        (AR.pool_dir(sp)).mkdir(parents=True, exist_ok=True)
        c.to_csv(AR.pool_dir(sp) / "conditions.csv", index=False)
        P.write_arms(sp, c)


def main() -> None:
    gen, step, *a = sys.argv[1:]
    point(gen)
    if step == "pools":
        return pools()
    if step == "build":
        import build as B
        B.build(a[0], "C")
        return print(B.check(a[0], "C"))
    if step == "train":
        import train as T
        return print(T.train(a[0], "C", int(a[1])))
    if step == "infer":
        import infer as I
        sys.argv = ["infer.py", a[0], "C", "--seeds", *map(str, seeds(a[0], gen))]
        return I.main()
    raise SystemExit(f"unknown step {step}")


if __name__ == "__main__":
    main()
