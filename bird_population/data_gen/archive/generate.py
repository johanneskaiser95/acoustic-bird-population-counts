#!/usr/bin/env python3
"""Generate call snippets per generator version for given conditions ("texts").

    CUDA_VISIBLE_DEVICES=0 $PY generate.py test [--versions ...]        conditions = real test snippets of the
                                                                       target species (paired, as the WING paper
                                                                       synthesises the test transcripts)
    CUDA_VISIBLE_DEVICES=0 $PY generate.py train --n 2000 [--versions]  conditions drawn from the train snippets,
                                                                       for the downstream counter (downstream.py)

-> data/data_gen/gen/<set>/<version>/<species>/<i>.wav + conditions.csv

Versions (the "different versions" of the generator):
    real      the real snippet itself (reference)
    copy_gl   real snippet -> magnitude -> Griffin-Lim: what the vocoder alone costs
    pca       statistical-parametric: per call type a linear-Gaussian model (mean + 12 PCA modes) of the
              time-normalised log spectrogram; the HMM/HTS-era TTS role
    ddpm_gX   diffusion U-Net, classifier-free guidance X (Grad-TTS role)
    cfm_gX    flow-matching U-Net, guidance X (Matcha-TTS role)
    cfm_ind_gX  the same with a learned individual vector (WP-S-02), one new individual drawn per call
    cfm_ref_gX  reference-encoder model (WP-S-09, reference.py), one new individual per call: a Gaussian draw in the
                projected space
    cfm_refclone_gX  the same model as a voice clone: reference = up to 4 other calls of the paired call's recording
                (draw if it has none)
    ..._gXiY    extra guidance Y on the individual (condition with vs without it), for '_ind'/'_ref' models
"""
from __future__ import annotations
import argparse
import numpy as np, pandas as pd, soundfile as sf, torch, torch.nn.functional as F
import config as C, model as M, spec as S, reference as R
from train import cond_tensors

VERSIONS = ("real", "copy_gl", "pca", "ddpm_g1", "ddpm_g2", "ddpm_g4", "cfm_g1", "cfm_g2", "cfm_g4")
N_TEST = 300
DEV = torch.device("cuda")


def table() -> pd.DataFrame:
    return pd.read_parquet(C.WORK / "snippets.parquet").reset_index(drop=True)


def waves(idx) -> torch.Tensor:
    w = np.load(C.WORK / "waves.npy", mmap_mode="r")
    return torch.from_numpy(w[np.sort(idx)].astype(np.float32) / 32767)[np.argsort(np.argsort(idx))]


def conditions(kind: str, n: int, seed: int = 0) -> pd.DataFrame:
    """test: real test (and iNat) snippets of the target species; train: n draws from the train snippets"""
    d, rows = table(), []
    for sp in C.TARGET:
        for split in (("test", "inat") if kind == "test" else ("train",)):
            g = d[(d.species == sp) & (d.split == split)]
            if len(g):
                rows.append(g.sample(min(n, len(g)) if kind == "test" else n, replace=kind != "test", random_state=seed))
    c = pd.concat(rows).rename_axis("ref").reset_index()
    return c.assign(i=c.groupby("species").cumcount())


def trim(y: np.ndarray, dur_s: float) -> np.ndarray:
    n = max(int(dur_s * C.SR), C.N_FFT)
    y = y[:n].copy()
    f = min(160, n // 4)
    y[:f] *= np.linspace(0, 1, f); y[-f:] *= np.linspace(1, 0, f)
    return y * (C.REF_RMS / (np.sqrt(np.mean(y ** 2)) + 1e-9))


# ---------------------------------------------------------------- statistical-parametric baseline
class PCA:
    """per (species, call type): log-spectrograms resized to 64 x 32, mean + 12 principal modes, Gaussian scores"""
    FS, TS, K = 64, 32, 12

    def __init__(self):
        d = table(); tr = d[d.split == "train"]
        self.m = {}
        for (sp, ct), g in tr.groupby(["species", "call_type"]):
            if sp not in C.TARGET:
                continue
            g = g.sample(min(len(g), 1500), random_state=0)
            X = []
            for k in range(0, len(g), 256):
                b = g.iloc[k:k + 256]
                s = S.to_spec(waves(b.index.to_numpy()).to(DEV))
                for j, dur in enumerate(frames(b.duration.to_numpy())):
                    X.append(F.interpolate(s[j:j + 1, :, :, :dur], (self.FS, self.TS), mode="bilinear").flatten().cpu())
            X = torch.stack(X)
            mu = X.mean(0); U, Sv, V = torch.linalg.svd(X - mu, full_matrices=False)
            k = min(self.K, len(X) - 1)
            self.m[(sp, int(ct))] = (mu, V[:k], Sv[:k] / np.sqrt(max(len(X) - 1, 1)))

    def __call__(self, c: pd.DataFrame, seed: int) -> torch.Tensor:
        rng = torch.Generator().manual_seed(seed)
        out = torch.full((len(c), 1, C.F_BINS, C.T_FRAMES), -1.0)
        for j, (r, dur) in enumerate(zip(c.itertuples(), frames(c.duration.to_numpy()))):
            mu, V, sd = self.m[(r.species, int(r.call_type))]
            x = mu + (torch.randn(len(sd), generator=rng) * sd) @ V
            out[j, :, :, :dur] = F.interpolate(x.view(1, 1, self.FS, self.TS), (C.F_BINS, dur), mode="bilinear")[0]
        return out.clamp(-1, 1)


def frames(dur_s) -> np.ndarray:
    return np.clip(np.round(np.asarray(dur_s) * C.SR / C.HOP).astype(int), 4, C.T_FRAMES)


# ---------------------------------------------------------------- learned generators
def load_net(kind: str):
    """EMA generator; '<kind>_ind' models (WP-S-02) carry a vector per training recording, '<kind>_ref' (WP-S-09) a
    reference encoder; 'clone' in the name selects the voice-clone use of the '_ref' model"""
    ck = torch.load(C.WORK / "models" / kind.replace("clone", "") / "ema.pt", map_location=DEV, weights_only=False)
    net = M.UNet(n_ind=len(ck.get("recordings", {})), ref_dim=ck.get("ref_dim", 0)).to(DEV)
    net.load_state_dict(ck["ema"]); net.eval()
    return net, ck


def draw_individual(ck: dict, species: str, rng: np.random.Generator) -> np.ndarray:
    """a new individual's vector: a draw from the species' Gaussian over the training recordings' vectors"""
    mu, cov = ck["ind_gauss"][species]
    return rng.multivariate_normal(mu, cov).astype(np.float32)


def parse(version: str) -> tuple[str, float, float]:
    """'cfm_ref_g2i2' -> ('cfm_ref', 2.0, 2.0): model, guidance, guidance on the individual"""
    kind, g = version.split("_g")
    g, _, gi = g.partition("i")
    return kind, float(g), float(gi or 0)


def learned(kind: str, guidance: float, c: pd.DataFrame, seed: int, steps: int = 50, batch: int = 64,
            ind: np.ndarray | None = None, ind_guidance: float = 0.0) -> torch.Tensor:
    """ind (N, IND_DIM): individual vectors for an '_ind'/'_ref' model; None draws one new individual per call
    ('clone': the reference of the paired call's recording, c.ref = its snippet index)"""
    net, ck = load_net(kind)
    if net.uses_ind and ind is None:
        rng = np.random.default_rng(seed)
        ind = np.stack([draw_individual(ck, s, rng) for s in c.species])
        if "clone" in kind:
            sets = R.clone_sets(table(), c.ref.to_numpy(), rng)
            has = np.array([len(s) > 0 for s in sets])
            ind[has] = R.project(net, [s for s in sets if len(s)])
    st = np.array([ck["stats"][s] for s in c.species])
    voice = np.stack([(np.log(c.voice_f) - st[:, 0]) / st[:, 1], (np.log(c.voice_bw) - st[:, 2]) / st[:, 3]], 1)
    out = []
    for k in range(0, len(c), batch):
        sp, ct, dur, v = cond_tensors(c.iloc[k:k + batch], voice[k:k + batch], DEV)
        on = torch.zeros(len(sp), dtype=torch.bool, device=DEV)
        iv = {} if ind is None else dict(ind=torch.from_numpy(ind[k:k + batch]).to(DEV))
        with torch.autocast("cuda", torch.bfloat16):
            out.append(M.sample(net, kind.split("_")[0], net.cond(sp, ct, dur, v, on, **iv),
                                net.cond(sp, ct, dur, v, ~on, **iv), steps=steps, guidance=guidance, seed=seed + k,
                                c_noind=net.cond(sp, ct, dur, v, on) if iv else None, ind_guidance=ind_guidance).float().cpu())
    return torch.cat(out)


def render(version: str, c: pd.DataFrame, seed: int = 0, pca: PCA | None = None) -> list[np.ndarray]:
    if version == "real":
        y = waves(c.ref.to_numpy()).numpy()
        return [trim(a, d) for a, d in zip(y, c.duration)]
    if version == "copy_gl":
        s = torch.cat([S.to_spec(waves(c.ref.to_numpy()[k:k + 64]).to(DEV)).cpu() for k in range(0, len(c), 64)])
    elif version == "pca":
        s = (pca or PCA())(c, seed)
    else:
        kind, g, gi = parse(version)
        s = learned(kind, g, c, seed, ind_guidance=gi)
    y = torch.cat([S.griffin_lim(s[k:k + 64].to(DEV)).cpu() for k in range(0, len(s), 64)]).cpu().numpy()
    return [trim(a, d) for a, d in zip(y, c.duration)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=["test", "train"])
    ap.add_argument("--versions", nargs="+", default=list(VERSIONS))
    ap.add_argument("--n", type=int, default=N_TEST)
    a = ap.parse_args()
    c = conditions(a.set, a.n)
    root = C.WORK / "gen" / a.set
    root.mkdir(parents=True, exist_ok=True)
    c.to_csv(root / "conditions.csv", index=False)
    pca = PCA() if "pca" in a.versions else None
    for v in a.versions:
        ys = render(v, c, pca=pca)
        for r, y in zip(c.itertuples(), ys):
            p = root / v / r.species / f"{r.split}_{r.i:05d}.wav"
            p.parent.mkdir(parents=True, exist_ok=True)
            sf.write(p, y.astype(np.float32), C.SR)
        print(f"  {a.set} {v}: {len(ys)} calls", flush=True)


if __name__ == "__main__":
    main()
