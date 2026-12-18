#!/usr/bin/env python3
"""Train one learned generator on the train snippets of all eight species.

    CUDA_VISIBLE_DEVICES=0 $PY train.py ddpm|cfm [--steps 30000]   -> data/data_gen/models/<kind>/{ema.pt,log.csv}
    CUDA_VISIBLE_DEVICES=0 $PY train.py cfm --ind                  -> data/data_gen/models/cfm_ind/ (WP-S-02: + a learned
                                                                   vector per train recording with >= 5 calls; ema.pt also
                                                                   holds the per-species Gaussian over those vectors, from
                                                                   which new individuals are drawn)
    CUDA_VISIBLE_DEVICES=0 $PY train.py cfm --ref                  -> data/data_gen/models/cfm_ref/ (WP-S-09: the vector is
                                                                   projected from the mean PERCH embedding of 1-4 other calls of
                                                                   the same recording, reference.py; + a contrastive loss)

Species are drawn proportional to sqrt(count) so quelea (1.4k) is not drowned by flamingo (12k).
"""
from __future__ import annotations
import argparse, copy, csv, time
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
import config as C, model as M, spec as S, reference as R

CONTRAST_W, CONTRAST_T = 0.1, 0.1


class Data:
    """snippet table + GPU batches; voice z-scored per species with train statistics"""
    def __init__(self, split: str, stats: dict | None = None):
        d = pd.read_parquet(C.WORK / "snippets.parquet").reset_index(drop=True)
        self.all = d
        self.waves = np.load(C.WORK / "waves.npy", mmap_mode="r")
        tr = d[d.split == "train"]
        self.stats = stats or {sp: (np.log(g.voice_f).mean(), np.log(g.voice_f).std(), np.log(g.voice_bw).mean(),
                                    np.log(g.voice_bw).std()) for sp, g in tr.groupby("species")}
        self.d = d[d.split == split]
        n = self.d.species.map(self.d.species.value_counts())
        self.p = (n ** -0.5 / (n ** -0.5).sum()).to_numpy()

    def voice(self, d: pd.DataFrame) -> np.ndarray:
        st = np.array([self.stats[s] for s in d.species])
        return np.stack([(np.log(d.voice_f) - st[:, 0]) / st[:, 1], (np.log(d.voice_bw) - st[:, 2]) / st[:, 3]], 1)

    def batch(self, n: int, rng: np.random.Generator, dev, rows: bool = False):
        r = self.d.iloc[np.sort(rng.choice(len(self.d), n, p=self.p))]
        x = torch.from_numpy(self.waves[r.index.to_numpy()].astype(np.float32) / 32767).to(dev)
        out = (S.to_spec(x), cond_tensors(r, self.voice(r), dev))
        return out + (r,) if rows else out


SP_ID = {s: i for i, s in enumerate(C.SPECIES)}


def cond_tensors(r: pd.DataFrame, voice: np.ndarray, dev):
    sp = torch.tensor([SP_ID[s] for s in r.species], device=dev)
    ct = sp * C.N_TYPES + torch.tensor(r.call_type.to_numpy(), device=dev)
    dur = torch.tensor(np.minimum(r.duration.to_numpy() * C.SR / C.HOP, C.T_FRAMES), device=dev).float()
    return sp, ct, dur, torch.tensor(voice, device=dev).float()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["ddpm", "cfm"])
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--ind", action="store_true")
    ap.add_argument("--ref", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(0); rng = np.random.default_rng(0); dev = torch.device("cuda")
    tr = Data("train"); va = Data("val", tr.stats)
    rec = {}
    if a.ind:
        n = tr.d.recording.value_counts()
        rec = {r: i for i, r in enumerate(sorted(n[n >= 5].index))}
    if a.ref:
        emb = torch.from_numpy(R.load_emb()).to(dev)
        refs = {"train": R.Refs(tr.d), "val": R.Refs(va.d)}
    net = M.UNet(n_ind=len(rec), ref_dim=1536 if a.ref else 0).to(dev); ema = copy.deepcopy(net).eval()

    def ind_args(m, rows, train: bool, rng):
        """individual vectors of a batch (+ the contrastive loss for --ref); 20 % dropped in training so the model
        also works without one"""
        if a.ref:
            idx, mask, on = refs["train" if train else "val"].draw(rows, rng)
            idx, mask, on = torch.from_numpy(idx).to(dev), torch.from_numpy(mask).to(dev), torch.from_numpy(on).to(dev)
            z = m.ref_enc(R.mean_ref(emb, idx.flatten(0, 1), mask.flatten(0, 1))).float().view(2, len(rows), -1)
            # two disjoint reference sets of one recording should land close, other recordings far: identity, not content
            za, zb = F.normalize(z[0][on], dim=1), F.normalize(z[1][on], dim=1)
            r = rows.recording.to_numpy()[on.cpu().numpy()]
            other_same = torch.from_numpy((r[:, None] == r[None]) & ~np.eye(len(r), dtype=bool)).to(dev)
            lg = (za @ zb.T / CONTRAST_T).masked_fill(other_same, -1e4)
            tgt = torch.arange(len(r), device=dev)
            aux = (F.cross_entropy(lg, tgt) + F.cross_entropy(lg.T, tgt)) / 2
            if train:
                on = on & (torch.rand(len(on), device=dev) >= 0.2)
            return dict(ind=z[0], ind_on=on), aux
        if not rec:
            return {}, None
        idx = torch.tensor([rec.get(r, 0) for r in rows.recording], device=dev)
        on = torch.tensor([r in rec for r in rows.recording], device=dev)
        if train:
            on &= torch.rand(len(on), device=dev) >= 0.2
        return dict(ind=m.ind_table(idx), ind_on=on), None
    # the reference path without weight decay: S-02's table was pulled back to its initialisation
    no_wd = [p for n, p in net.named_parameters() if n.startswith(("ref_enc.", "ind_proj."))] if a.ref else []
    rest = [p for p in net.parameters() if all(p is not q for q in no_wd)]
    opt = torch.optim.AdamW([{"params": rest}, {"params": no_wd, "weight_decay": 0.0}], lr=2e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 1000) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * s / a.steps))))
    out = C.WORK / "models" / (a.kind + ("_ind" if a.ind else "_ref" if a.ref else "")); out.mkdir(parents=True, exist_ok=True)
    print(f"{a.kind}: {sum(p.numel() for p in net.parameters()) / 1e6:.1f} M params, {len(tr.d)} train snippets", flush=True)
    log = csv.writer(open(out / "log.csv", "w", newline="")); log.writerow(["step", "train", "val", "s", "contrast", "val_noref"])
    t0, run, run_aux = time.time(), [], []
    for step in range(1, a.steps + 1):
        x, (sp, ct, dur, voice), rows = tr.batch(a.batch, rng, dev, rows=True)
        drop = torch.rand(len(sp), device=dev) < 0.1
        with torch.autocast("cuda", torch.bfloat16):
            kw, aux = ind_args(net, rows, True, rng)
            l = M.loss(net, a.kind, x, net.cond(sp, ct, dur, voice, drop, **kw))
            if aux is not None:
                run_aux.append(aux.item()); l = l + CONTRAST_W * aux
        opt.zero_grad(set_to_none=True); l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.lerp_(pn, 1 - 0.999)
        run.append(l.item() - (CONTRAST_W * run_aux[-1] if run_aux else 0))
        if step % 1000 == 0 or step == a.steps:
            vr = np.random.default_rng(1); vl, vn = [], []
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                for _ in range(8):
                    x, (sp, ct, dur, voice), rows = va.batch(a.batch, vr, dev, rows=True)
                    kw, _ = ind_args(ema, rows, False, vr)
                    off = torch.zeros_like(sp, dtype=bool)
                    torch.manual_seed(len(vl))
                    vl.append(M.loss(ema, a.kind, x, ema.cond(sp, ct, dur, voice, off, **kw)).item())
                    if a.ref:   # same noise and t without the reference: what the reference is worth in loss
                        torch.manual_seed(len(vn))
                        vn.append(M.loss(ema, a.kind, x, ema.cond(sp, ct, dur, voice, off, ind=kw["ind"], ind_on=off)).item())
            ca, vno = np.mean(run_aux) if run_aux else np.nan, np.mean(vn) if vn else np.nan
            log.writerow([step, np.mean(run), np.mean(vl), round(time.time() - t0), ca, vno])
            print(f"  {a.kind} {step:6d} train {np.mean(run):.4f} val {np.mean(vl):.4f} contrast {ca:.3f} "
                  f"val_noref {vno:.4f} {time.time() - t0:6.0f}s", flush=True)
            run, run_aux = [], []
            ck = {"ema": ema.state_dict(), "stats": tr.stats, "step": step}
            if rec:   # per species: mean and covariance of its recordings' vectors -> new individuals are draws from it
                tab, ck["recordings"] = ema.ind_table.weight.detach().float().cpu().numpy(), rec
                sp_of = tr.d.drop_duplicates("recording").set_index("recording").species
                ck["ind_gauss"] = {sp: (tab[ix].mean(0), np.cov(tab[ix], rowvar=False))
                                   for sp in tr.stats if len(ix := [rec[r] for r in rec if sp_of[r] == sp]) > 2}
            if a.ref:  # the same per species over projected references (4 calls) of the train recordings with >= 2 calls
                ck["ref_dim"], ck["ind_gauss"] = 1536, ref_gauss(ema, tr.d, refs["train"], emb, dev)
            torch.save(ck, out / "ema.pt")


@torch.no_grad()
def ref_gauss(net, d: pd.DataFrame, refs, emb, dev) -> dict:
    """reference per recording = its first 4 calls (as the callbank's voice clones); recordings with >= 2 calls"""
    recs = [r for r, c in refs.calls.items() if len(c) > 1]
    idx = np.zeros((len(recs), R.MAX_REF), np.int64); mask = np.zeros_like(idx, bool)
    for b, r in enumerate(recs):
        o = np.sort(refs.calls[r])[:R.MAX_REF]
        idx[b, :len(o)], mask[b, :len(o)] = o, True
    z = net.ref_enc(R.mean_ref(emb, torch.from_numpy(idx).to(dev), torch.from_numpy(mask).to(dev))).float().cpu().numpy()
    sp = d.loc[idx[:, 0], "species"].to_numpy()
    return {s: (z[sp == s].mean(0), np.cov(z[sp == s], rowvar=False)) for s in np.unique(sp) if (sp == s).sum() > 2}


if __name__ == "__main__":
    main()
