#!/usr/bin/env python3
"""Pool variants by recording regime, as a filter over custom_1.synth.Pool (WP-102, WP-801).

custom_1 stays unchanged: its Pool is built as usual (recordist split, checked
backgrounds), then snippets of excluded recordings are dropped, and so are
pseudo-individuals left with fewer than MIN_CALLS_PER_IND calls. The filter works
per recording, so merge_sessions (one pseudo-individual per session) still works.

  all           custom_1 as is
  clean         no text flock flag (WP-102 step 2; the flag the WP calls `flock`)
  clean_strict  neither text nor acoustic flag (WP-102 step 3; acoustic kappa ~ 0, see README)
  single | small | flock | nonflock   xc_details.regime (WP-801; nonflock = single + small)

    ./pools.py      -> results/pool_variants.csv (train/val pseudo-individuals per variant)
"""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "archived/custom_1"))
import config as C  # noqa: E402
from synth import Pool  # noqa: E402

VARIANTS = ("all", "clean", "clean_strict", "single", "small", "flock", "nonflock")


def allowed(species: str, variant: str) -> set | None:
    """Recordings a variant keeps; None = no filter."""
    if variant == "all":
        return None
    d = pd.read_csv(C.DATA / "synthetic_dev/raw" / species / "xc_details.csv")
    if variant == "clean":
        return set(d.recording[~d.flock_text])
    if variant == "clean_strict":
        f = pd.read_csv(HERE / "results/flock_flags.csv")
        f = f[f.species == species]
        return set(f.recording[~f.flock])
    assert "regime" in d, "run ./flock.py regime first (WP-801)"
    keep = {"nonflock": ("single", "small")}.get(variant, (variant,))
    return set(d.recording[d.regime.isin(keep)])


def recording(path: str) -> str:
    return Path(path).name.rsplit("_", 2)[0]


def build(species: str, variant: str = "clean", split: str = "train", **kw) -> Pool:
    pool = Pool.build(species, split, **kw)
    keep = allowed(species, variant)
    if keep is None:
        return pool
    calls = {k: [p for p in v if recording(p) in keep] for k, v in pool.calls.items()}
    return Pool({k: v for k, v in calls.items() if len(v) >= C.MIN_CALLS_PER_IND}, pool.backgrounds)


def report() -> pd.DataFrame:
    d = pd.read_csv(C.DATA / "synthetic_dev/raw/flamingo/xc_details.csv")
    rows = []
    for sp in C.SPECIES:
        for v in VARIANTS:
            if v in ("single", "small", "flock", "nonflock") and "regime" not in d:
                continue
            r = dict(species=sp, variant=v)
            for split in ("train", "val"):
                p = build(sp, v, split)
                r[split], r[f"{split}_snippets"] = len(p.calls), sum(map(len, p.calls.values()))
            rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "results/pool_variants.csv", index=False)
    return t


if __name__ == "__main__":
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(report())
