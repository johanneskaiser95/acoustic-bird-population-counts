#!/usr/bin/env python3
"""The WING paper's question for this project: is a counter trained on purely synthetic calls as good as one trained
on real calls? Counter = the reference system's CRNN (approaches/new_approach/crnn.py), task = calls per 2.75 s clip.

    CUDA_VISIBLE_DEVICES=0 $PY downstream.py <species> <source> [<source> ...] [--seed 0]
    $PY downstream.py table                                       -> results/downstream.csv
WP-F-04: --gen-root adds a folder of sources (data_gen/counter_render.py), --out another results folder; a run with a result is skipped there.

source = a generator version under data/data_gen/gen/train/ (real, copy_gl, pca, ddpm_g2, ...) or two joined by
'+' (equal volume from each, the paper's experiment 2). All sources use the same call conditions (generate.py train
draws them once), the same backgrounds, the same clip recipe; train/val come from the source, test always from real
held-out calls: the Xeno-Canto test recordings and, for flamingo and hadada, iNaturalist (another portal).
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, torch, torch.nn as nn
import config as C

sys.path.insert(0, str(C.APPR / "new_approach"))
from crnn import CRNN, sqrt_mse  # noqa: E402

N_MAX = {"flamingo": 30, "quelea": 30, "hadada": 8}
PER_N = {"train": 150, "val": 20, "test": 30}   # train = the reference recipe (crnn_r1 PER_N); 40 left the counter untrained
CLIP = int(2.75 * C.SR)
OUT = C.WORK / "downstream"
GEN_ROOTS = [C.WORK / "gen/train"]


def pool(source: str, sp: str, split: str) -> list[np.ndarray]:
    """calls of one source; train/val = 90/10 by condition index, test = real held-out (+ iNat)"""
    if split == "test":
        root = C.WORK / "gen/test/real" / sp
        return [sf.read(p, dtype="float32")[0] for p in sorted(root.glob("*.wav"))]
    files = sorted(next((r / source / sp for r in GEN_ROOTS if (r / source / sp).is_dir()), GEN_ROOTS[0] / source / sp).glob("*.wav"))
    keep = [f for f in files if (int(f.stem.split("_")[-1]) % 10 == 0) == (split == "val")]
    return [sf.read(p, dtype="float32")[0] for p in keep]


def backgrounds(split: str) -> list[np.ndarray]:
    b = pd.read_csv(C.XC / "background/background.csv")
    b = b[~b.species_present.fillna("").str.lower().str.contains("|".join(C.SPECIES[s].lower() for s in C.TARGET))]
    b = b[b.file.map(lambda f: {"train": 0, "val": 1, "test": 2}[split] == hash_split(f))]
    out = []
    for p in b.path[:600]:
        y, _ = sf.read(C.XC / p, dtype="float32")
        y = np.resize(y if y.ndim == 1 else y.mean(1), CLIP)
        out.append(y * (C.REF_RMS / (np.sqrt(np.mean(y ** 2)) + 1e-9)))
    return out


def hash_split(f: str) -> int:
    h = C.split_of(f)
    return {"train": 0, "val": 1, "test": 2}[h]


def clips(calls: list[np.ndarray], bgs: list[np.ndarray], sp: str, per_n: int, seed: int):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    gain = lambda: 10 ** (rng.uniform(-10, 10) / 20)
    for n in range(N_MAX[sp] + 1):
        for _ in range(per_n):
            x = bgs[rng.integers(len(bgs))] * gain()
            x = x.copy()
            for _ in range(n):
                c = calls[rng.integers(len(calls))][:CLIP] * gain()
                on = rng.integers(0, CLIP - len(c) + 1)
                x[on:on + len(c)] += c
            pk = np.abs(x).max()
            X.append((x * min(1, 0.99 / pk)).astype(np.float32)); Y.append(n)
    return torch.from_numpy(np.stack(X)), torch.tensor(Y, dtype=torch.float32)


def run(sp: str, source: str, seed: int, max_epochs: int = 100) -> dict:
    torch.manual_seed(seed)
    parts = source.split("+")
    tr_calls = {p: pool(p, sp, "train") for p in parts}
    va_calls = {p: pool(p, sp, "val") for p in parts}
    k = min(len(v) for v in tr_calls.values())                   # equal volume per part, total = one source
    tr = [c for p in parts for c in tr_calls[p][:k // len(parts)]]
    va = [c for p in parts for c in va_calls[p]]
    Xtr, Ytr = clips(tr, backgrounds("train"), sp, PER_N["train"], seed)
    Xva, Yva = clips(va, backgrounds("val"), sp, PER_N["val"], seed + 1)
    test = pool("real", sp, "test")
    src = np.array(["inat" if p.stem.startswith("inat") else "xc" for p in sorted((C.WORK / "gen/test/real" / sp).glob("*.wav"))])
    dev = torch.device("cuda"); net = CRNN().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    best, flat, state = math.inf, 0, None

    def predict(X):
        net.eval()
        with torch.no_grad():
            return torch.cat([net(X[i:i + 128].to(dev)).cpu() for i in range(0, len(X), 128)])

    for ep in range(max_epochs):
        net.train()
        for i in torch.randperm(len(Xtr)).split(32):
            loss = sqrt_mse(net(Xtr[i].to(dev), augment=True), Ytr[i].to(dev))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
        vm = float(((predict(Xva) - Yva) ** 2).mean()); sch.step(vm)
        if vm < best - 1e-6:
            best, flat, state = vm, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            flat += 1
            if flat >= 10:
                break
    net.load_state_dict(state)
    res = dict(species=sp, source=source, seed=seed, n_train_calls=len(tr), epochs=ep + 1, val_mse=best)
    for s in ("xc", "inat"):
        calls = [c for c, t in zip(test, src) if t == s]
        if not calls:
            continue
        Xte, Yte = clips(calls, backgrounds("test"), sp, PER_N["test"], 1000)
        p = predict(Xte)
        res |= {f"mae_{s}": float((p - Yte).abs().mean()), f"ratio_{s}": float(p.sum() / Yte.sum()),
                f"corr_{s}": float(np.corrcoef(p, Yte)[0, 1])}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{sp}__{source}__s{seed}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in res.items()}), flush=True)
    return res


def table() -> pd.DataFrame:
    d = pd.DataFrame([json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))])
    t = d.groupby(["species", "source"]).mean(numeric_only=True).drop(columns="seed").round(3)
    t["seeds"] = d.groupby(["species", "source"]).size()
    t.reset_index().to_csv(C.RESULTS / "downstream.csv", index=False)
    print(t.to_string())
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("species")
    ap.add_argument("sources", nargs="*")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gen-root", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--max-epochs", type=int, default=100)
    ap.add_argument("--per-n", type=int, help="clips per count in training, smoke tests only")
    a = ap.parse_args()
    if a.gen_root:
        GEN_ROOTS.insert(0, a.gen_root)
    if a.per_n:
        PER_N["train"] = a.per_n
    OUT = a.out or OUT
    if a.species == "table":
        table()
    else:
        for s in a.sources:
            if a.out and (OUT / f"{a.species}__{s}__s{a.seed}.json").exists():
                continue
            run(a.species, s, a.seed, a.max_epochs)
