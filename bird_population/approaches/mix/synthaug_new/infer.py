#!/usr/bin/env python3
"""Per-clip counts of an arm's counters on every clip of the species' dev and eval aviaries.

    CUDA_VISIBLE_DEVICES=0 $PY infer.py <species> <arm> [--seeds ...] [--batch 256]
    -> data/mix/synthaug/models/<species>_<arm>_seed<s>/clips_<aviary>.csv   (file,count as in new_approach/models)

Clip loading is crnn_r1/evaluate_dev.py's Aviary (= r1_yang_crnn/infer_aggregate.py): the first 2.75 s of each corpus
file, 48 -> 32 kHz, unreadable files skipped. Each aviary is read once and fed to all seeds of the arm, because
reading the corpus, not the network, is what takes the time. Batch 256 as the original: the outputs depend on the
batch size by up to 0.013 calls (tests/test_infer.py).
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd, torch
import arms as AR


def aviaries(sp: str) -> list[str]:
    return AR.ablation().C.aviaries(sp)


def run(checkpoints: dict[str, Path], aviary: str, batch: int = 256, limit: int | None = None,
        workers: int = 12) -> dict[str, pd.DataFrame]:
    """checkpoint name -> per-clip counts of `aviary`; limit = first N files only (smoke tests)"""
    EV = AR.load(AR.CRNN_R1 / "evaluate_dev.py", "synthaug_evaluate_dev")
    nets = {}
    for k, ck in checkpoints.items():
        m = EV.CRNN().cuda(); m.load_state_dict(torch.load(ck, map_location="cuda")); m.eval(); nets[k] = m
    ds = EV.Aviary(aviary)
    if limit:
        ds = torch.utils.data.Subset(ds, range(min(limit, len(ds))))
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers, collate_fn=EV.collate)
    rows, skipped = {k: [] for k in nets}, []
    with torch.no_grad():
        for wav, names, bad in dl:
            skipped += bad
            if names:
                w = wav.cuda()
                for k, m in nets.items():
                    rows[k] += zip(names, m(w).cpu().numpy())
    if skipped:
        print(f"  {aviary}: {len(skipped)} unreadable files skipped: {skipped[:5]}", flush=True)
    return {k: pd.DataFrame(r, columns=["file", "count"]) for k, r in rows.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("species", choices=list(AR.SPECIES))
    ap.add_argument("arm", choices=AR.ARMS)
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    seeds = a.seeds or AR.SEEDS[a.species][a.arm]
    dirs = {s: AR.model_dir(a.species, a.arm, s) for s in seeds}
    missing = [str(d) for d in dirs.values() if not (d / "time.json").exists()]
    if missing:
        raise SystemExit(f"training not finished: {missing}")
    for av in aviaries(a.species):
        todo = {s: d / "best.pt" for s, d in dirs.items() if a.force or not (d / f"clips_{av}.csv").exists()}
        if not todo:
            continue
        for s, df in run(todo, av, a.batch).items():
            df.to_csv(dirs[s] / f"clips_{av}.csv", index=False)
        print(f"{a.species} {a.arm} {av}: seeds {sorted(todo)} done", flush=True)


if __name__ == "__main__":
    main()
