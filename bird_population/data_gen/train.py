#!/usr/bin/env python3
"""Train one flow-matching U-Net, on all eight species or on one (WP-E-02).

    CUDA_VISIBLE_DEVICES=0 $PY train.py --species all --seed 0 --tag multi_s0
    CUDA_VISIBLE_DEVICES=0 $PY train.py --species hadada --seed 0 --steps matched --tag match_hadada_s0
    CUDA_VISIBLE_DEVICES=0 $PY train.py --species hadada --seed 0 --tag full_hadada_s0 [--patience 4000]
        -> work/models/<tag>/{best.pt, last.pt, log.csv, DONE}

The recipe is the archived cfm one (batch 48, AdamW 2e-4, wd 0.01, cosine to 10 %, clip 1.0, bf16, EMA 0.999,
condition dropout 0.1); multi-species draws species proportional to sqrt(count). Two changes keep short single-species
runs comparable and leave the 25k-step run as it was: warm-up = 4 % of the steps (1 000 at 25k) and an EMA ramp-up
(at 1.5k steps a plain 0.999 EMA would still hold 22 % of the random initialisation).
Validation runs per species with fixed noise, so single and multi losses of one species are comparable.

Options of the WP-F series:
    --resume           restart after a crash (the scheduler restarts a task once after OOM); a finished run is skipped
    --init multi_s0    start a single-species run from a multi-species best.pt (WP-F-03)
    --subsample 100    keep 100 training calls of config.THIN, see thin() (WP-F-09)
    --attr-dropout 0.1 second dropout: attributes alone, the species stays (WP-F-07, model.cond)
"""
from __future__ import annotations
import argparse, csv, copy, os, time
import numpy as np, pandas as pd, torch
import config as C, model as M, spec as S

VAL_BATCHES = 8


def matched_steps(species: str, d: pd.DataFrame | None = None) -> int:
    """the steps a species gets inside one multi-species run of C.BUDGET steps under sqrt(count) sampling"""
    d = table() if d is None else d
    r = np.sqrt(d[d.split == "train"].species.value_counts())
    return int(round(C.BUDGET * r[species] / r.sum()))


def table() -> pd.DataFrame:
    return pd.read_parquet(C.INPUT / "snippets.parquet").reset_index(drop=True)


def thin(d: pd.DataFrame, species: list[str], n: int, seed: int) -> pd.DataFrame:
    """keep n training calls of these species. Nested (the 100 lie inside the 300), one subset for multi and full at a seed,
    another for the next seed, so the seeds also average over the draw. Row labels stay: they index waves.npy."""
    drop = []
    for sp in species:
        idx = d.index[(d.species == sp) & (d.split == "train")].to_numpy()
        keep = np.random.default_rng([seed, list(C.SPECIES).index(sp)]).permutation(len(idx))[:n]
        drop.append(np.delete(idx, keep))
    return d.drop(index=np.concatenate(drop)) if drop else d


class Data:
    """snippets of the model's species; voice z-scored per species with train statistics"""
    def __init__(self, species: list[str], split: str, stats: dict | None = None, d: pd.DataFrame | None = None):
        d = table() if d is None else d
        self.species = species
        self.sp_id = {s: i for i, s in enumerate(species)}
        self.waves = np.load(C.INPUT / "waves.npy", mmap_mode="r")
        tr = d[(d.split == "train") & d.species.isin(species)]
        self.stats = stats or {sp: (np.log(g.voice_f).mean(), np.log(g.voice_f).std(), np.log(g.voice_bw).mean(),
                                    np.log(g.voice_bw).std()) for sp, g in tr.groupby("species")}
        self.d = d[(d.split == split) & d.species.isin(species)]
        n = self.d.species.map(self.d.species.value_counts())
        self.p = (n ** -0.5 / (n ** -0.5).sum()).to_numpy()   # species share prop. to sqrt(count); uniform for one species

    def voice(self, r: pd.DataFrame) -> np.ndarray:
        st = np.array([self.stats[s] for s in r.species])
        return np.stack([(np.log(r.voice_f) - st[:, 0]) / st[:, 1], (np.log(r.voice_bw) - st[:, 2]) / st[:, 3]], 1)

    def cond(self, r: pd.DataFrame, dev):
        sp = torch.tensor([self.sp_id[s] for s in r.species], device=dev)
        ct = sp * C.N_TYPES + torch.tensor(r.call_type.to_numpy(), device=dev)
        dur = torch.tensor(np.minimum(r.duration.to_numpy() * C.SR / C.HOP, C.T_FRAMES), device=dev).float()
        return sp, ct, dur, torch.tensor(self.voice(r), device=dev).float()

    def batch(self, n: int, rng: np.random.Generator, dev, rows: pd.DataFrame | None = None):
        r = self.d.iloc[np.sort(rng.choice(len(self.d), n, p=self.p))] if rows is None else rows
        x = torch.from_numpy(self.waves[r.index.to_numpy()].astype(np.float32) / 32767).to(dev)
        return S.to_spec(x), self.cond(r, dev)


def validate(net, va: Data, batch: int, dev) -> dict[str, float]:
    """per species: VAL_BATCHES fixed batches, fixed t and noise (seeded by species name and batch index)"""
    out = {}
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for sp in va.species:
            g = va.d[va.d.species == sp]
            rng = np.random.default_rng(1)
            ls = []
            for k in range(VAL_BATCHES):
                r = g.iloc[np.sort(rng.choice(len(g), batch))]
                x, (s, ct, dur, v) = va.batch(batch, rng, dev, rows=r)
                torch.manual_seed(sum(map(ord, sp)) * 100 + k)
                ls.append(M.loss(net, x, net.cond(s, ct, dur, v, torch.zeros_like(s, dtype=torch.bool))).item())
            out[sp] = float(np.mean(ls))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", default="all", choices=["all", *C.SPECIES])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", default=str(C.BUDGET), help="int or 'matched'")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--patience", type=int, default=0, help="stop this many steps after the best val loss (0 = off)")
    ap.add_argument("--plateau", type=float, default=0.0,
                    help="also stop when the val loss improved by less than this fraction over the last --patience steps")
    ap.add_argument("--min-steps", type=int, default=6000)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue from work/models/<tag>/resume.pt; skip if DONE")
    ap.add_argument("--init", help="tag of a multi-species run whose best.pt starts this single-species run")
    ap.add_argument("--subsample", type=int, default=0, help="training calls kept of config.THIN")
    ap.add_argument("--attr-dropout", type=float, default=0.0, help="probability of dropping the attributes alone")
    a = ap.parse_args()
    out = C.WORK / "models" / a.tag
    if a.resume and (out / "DONE").exists():
        print(f"[skip] {a.tag}", flush=True)
        return
    d = table()
    species = list(C.SPECIES) if a.species == "all" else [a.species]
    if a.subsample:
        d = thin(d, [s for s in C.THIN if s in species], a.subsample, a.seed)
    steps = matched_steps(a.species, d) if a.steps == "matched" else int(a.steps)
    warm = max(1, round(0.04 * steps))
    val_every = min(1000, max(100, steps // 10))
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); dev = torch.device("cuda")
    tr = Data(species, "train", d=d); va = Data(species, "val", tr.stats, d=d)
    w = np.sqrt(tr.d.species.value_counts()).reindex(species); w = (w / w.sum()).to_numpy()   # weights of the overall val loss
    net = M.UNet(len(species)).to(dev).to(memory_format=torch.channels_last); ema = copy.deepcopy(net).eval()
    fwd = net if a.no_compile else torch.compile(net)   # 0.18 -> 0.11 s per step, 19 -> 7 GB; the step is compute-bound
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / warm) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * s / steps))))
    out.mkdir(parents=True, exist_ok=True)
    (out / "DONE").unlink(missing_ok=True)
    meta = dict(species=species, stats=tr.stats, seed=a.seed, steps=steps, tag=a.tag)
    meta.update({k: v for k, v in dict(init=a.init, subsample=a.subsample, attr_dropout=a.attr_dropout).items() if v})
    state_path = out / "resume.pt"
    state = torch.load(state_path, map_location=dev, weights_only=False) if a.resume and state_path.exists() else None
    if a.init and state is None:
        ck = torch.load(C.WORK / "models" / a.init / "best.pt", map_location=dev, weights_only=False)
        start = M.narrow(ck["ema"], ck["species"].index(a.species))
        net.load_state_dict(start); ema.load_state_dict(start)
    print(f"{a.tag}: {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M params, {len(tr.d)} train snippets, "
          f"{steps} steps, warm-up {warm}, val every {val_every}", flush=True)
    t0, run, best, best_step, hist, first = time.time(), [], np.inf, 0, {}, 1
    if state is None:
        f = open(out / "log.csv", "w", newline=""); log = csv.writer(f)
        log.writerow(["step", "train", "val", *[f"val_{s}" for s in species], "s", "lr"])
    else:
        net.load_state_dict(state["net"]); ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"]); sched.load_state_dict(state["sched"])
        rng.bit_generator.state = state["rng"]; torch.set_rng_state(state["torch"].cpu()); torch.cuda.set_rng_state(state["cuda"].cpu())
        best, best_step, hist, first, t0 = state["best"], state["best_step"], state["hist"], state["step"] + 1, time.time() - state["s"]
        rows = (out / "log.csv").read_text().splitlines()         # a crash can leave rows newer than the state
        (out / "log.csv").write_text("\n".join(rows[:1] + [r for r in rows[1:] if int(r.split(",")[0]) <= state["step"]]) + "\n")
        f = open(out / "log.csv", "a", newline=""); log = csv.writer(f)
        print(f"  {a.tag}: resumed after step {state['step']}", flush=True)
    if a.init and state is None:                                  # the start counts: fine-tuning can only keep or beat it
        v = validate(ema, va, a.batch, dev)
        best = v[a.species]                                       # one species: its loss is the overall loss
        log.writerow([0, "", best, best, 0, 0]); f.flush()
        torch.save(dict(ema=ema.state_dict(), step=0, val=best, **meta), out / "best.pt")
        hist[0] = best
    for step in range(first, steps + 1):
        x, (sp, ct, dur, voice) = tr.batch(a.batch, rng, dev)
        drop = torch.rand(len(sp), device=dev) < 0.1
        attr = torch.rand(len(sp), device=dev) < a.attr_dropout if a.attr_dropout else None
        with torch.autocast("cuda", torch.bfloat16):
            l = M.loss(fwd, x, net.cond(sp, ct, dur, voice, drop, attr))
        opt.zero_grad(set_to_none=True); l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        decay = min(0.999, (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.lerp_(pn, 1 - decay)
        run.append(l.item())
        if step % val_every == 0 or step == steps:
            v = validate(ema, va, a.batch, dev)
            vm = float(np.dot(w, [v[s] for s in species]))
            log.writerow([step, np.mean(run), vm, *[v[s] for s in species], round(time.time() - t0), sched.get_last_lr()[0]]); f.flush()
            print(f"  {a.tag} {step:6d} train {np.mean(run):.4f} val {vm:.4f} {time.time() - t0:6.0f}s", flush=True)
            run = []
            if vm < best:
                best, best_step = vm, step
                torch.save(dict(ema=ema.state_dict(), step=step, val=vm, **meta), out / "best.pt")
            hist[step] = vm
            if a.resume:
                torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                                rng=rng.bit_generator.state, torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
                                step=step, best=best, best_step=best_step, hist=hist, s=time.time() - t0), f"{state_path}.tmp")
                os.replace(f"{state_path}.tmp", state_path)
            flat = a.plateau and (step - a.patience) in hist and vm > (1 - a.plateau) * hist[step - a.patience]
            if a.patience and step >= a.min_steps and (step - best_step >= a.patience or flat):
                print(f"  {a.tag}: early stop at {step}, best {best_step}", flush=True)
                break
    torch.save(dict(ema=ema.state_dict(), step=step, **meta), out / "last.pt")
    (out / "DONE").write_text(f"best_step {best_step} val {best:.5f} last_step {step} s {time.time() - t0:.0f}\n")
    state_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
