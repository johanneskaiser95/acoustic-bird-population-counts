"""Conditional U-Net on the call spectrogram, shared by the two learned generators.

    diffusion  'ddpm'  v-prediction, cosine schedule, DDIM sampling   (the Grad-TTS role in the WING paper)
    flow       'cfm'   optimal-transport conditional flow matching   (the Matcha-TTS role)

Condition = what a TTS gets from its text and speaker: species, call type (the "phoneme"), duration, and a 2-d voice
(peak frequency, bandwidth, z-scored per species). Dropped together with p = 0.1 for classifier-free guidance.
"""
from __future__ import annotations
import math
import torch, torch.nn as nn, torch.nn.functional as F
import config as C

N_SP = len(C.SPECIES)
IND_DIM = 16


def sinus(x: torch.Tensor, dim: int) -> torch.Tensor:
    f = torch.exp(-math.log(10_000) * torch.arange(dim // 2, device=x.device) / (dim // 2))
    a = x[:, None].float() * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class Res(nn.Module):
    def __init__(self, cin, cout, emb):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(16, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(16, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.film = nn.Linear(emb, 2 * cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.film(e)[:, :, None, None].chunk(2, 1)
        h = self.c2(F.silu(self.n2(h) * (1 + s) + b))
        return h + self.skip(x)


class Attn(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.n, self.qkv, self.o, self.h = nn.GroupNorm(16, c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1), heads

    def forward(self, x):
        B, Cc, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, self.h, Cc // self.h, H * W).transpose(-1, -2).unbind(1)
        o = F.scaled_dot_product_attention(q, k, v).transpose(-1, -2).reshape(B, Cc, H, W)
        return x + self.o(o)


class UNet(nn.Module):
    def __init__(self, ch=(48, 96, 160, 256), emb=256, n_ind: int = 0, ref_dim: int = 0):
        super().__init__()
        self.emb, self.n_ind, self.ref_dim = emb, n_ind, ref_dim
        if n_ind:                                                # WP-S-02: one learned vector per pseudo-individual (XC recording)
            self.ind_table = nn.Embedding(n_ind, IND_DIM)
        if ref_dim:                                              # WP-S-09: vector = projection of a mean PERCH embedding (reference.py)
            self.ref_enc = nn.Sequential(nn.LayerNorm(ref_dim), nn.Linear(ref_dim, emb), nn.SiLU(), nn.Linear(emb, IND_DIM))
        if self.uses_ind:
            self.ind_proj = nn.Sequential(nn.Linear(IND_DIM + 1, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.t_mlp = nn.Sequential(nn.Linear(128, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.sp = nn.Embedding(N_SP + 1, emb)                    # last index = dropped
        self.ct = nn.Embedding(N_SP * C.N_TYPES + 1, emb)
        self.cont = nn.Sequential(nn.Linear(64 + 2 + 1, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.inp = nn.Conv2d(4, ch[0], 3, padding=1)            # 2x2 pixel-unshuffle: 4x less activation memory
        self.down, self.up = nn.ModuleList(), nn.ModuleList()
        skips, c = [ch[0]], ch[0]
        for i, co in enumerate(ch):
            for _ in range(2):
                self.down.append(Res(c, co, emb)); c = co; skips.append(c)
            if i < len(ch) - 1:
                self.down.append(nn.Conv2d(c, c, 3, stride=2, padding=1)); skips.append(c)
        self.mid = nn.ModuleList([Res(c, c, emb), Attn(c), Res(c, c, emb)])
        for i, co in reversed(list(enumerate(ch))):
            for _ in range(3):
                self.up.append(Res(c + skips.pop(), co, emb)); c = co
            if i > 0:
                self.up.append(nn.Upsample(scale_factor=2, mode="nearest"))
        self.out = nn.Sequential(nn.GroupNorm(16, c), nn.SiLU(), nn.Conv2d(c, 4, 3, padding=1), nn.PixelShuffle(2))

    @property
    def uses_ind(self) -> bool:
        return bool(self.n_ind or self.ref_dim)

    def cond(self, sp, ct, dur, voice, drop, ind=None, ind_on=None):
        """dur in frames, voice (B, 2); drop (B,) bool -> unconditional; ind (B, IND_DIM) individual vector or None,
        ind_on (B,) bool: items without an individual (recordings with < 5 calls / no other call, the 20 % dropout)"""
        sp = torch.where(drop, N_SP, sp)
        ct = torch.where(drop, N_SP * C.N_TYPES, ct)
        keep = (~drop).float()[:, None]
        cont = torch.cat([sinus(dur, 64) * keep, voice * keep, keep], 1)
        c = self.sp(sp) + self.ct(ct) + self.cont(cont)
        if self.uses_ind:
            on = keep if ind is not None else torch.zeros_like(keep)
            on = on * ind_on.float()[:, None] if ind_on is not None else on
            v = (ind if ind is not None else torch.zeros(len(sp), IND_DIM, device=sp.device)) * on
            c = c + self.ind_proj(torch.cat([v, on], 1))
        return c

    def forward(self, x, t, c):
        e = self.t_mlp(sinus(t * 1000, 128)) + c
        h = self.inp(F.pixel_unshuffle(x, 2)); hs = [h]
        for m in self.down:
            h = m(h, e) if isinstance(m, Res) else m(h); hs.append(h)
        for m in self.mid:
            h = m(h, e) if isinstance(m, Res) else m(h)
        for m in self.up:
            h = m(torch.cat([h, hs.pop()], 1), e) if isinstance(m, Res) else m(h)
        return self.out(h)


# ---------------------------------------------------------------- the two objectives
def alpha_sigma(t):
    """cosine schedule, t in [0, 1]"""
    return torch.cos(t * math.pi / 2), torch.sin(t * math.pi / 2)


def loss(model, kind, x1, c):
    B = x1.shape[0]
    t = torch.rand(B, device=x1.device)
    n = torch.randn_like(x1)
    tt = t[:, None, None, None]
    if kind == "ddpm":
        a, s = alpha_sigma(tt.clamp(1e-4, 1 - 1e-4))
        xt, target = a * x1 + s * n, a * n - s * x1          # v-prediction
    else:
        smin = 1e-4
        xt, target = (1 - (1 - smin) * tt) * n + tt * x1, x1 - (1 - smin) * n
    return F.mse_loss(model(xt, t if kind == "cfm" else t.clamp(1e-4, 1 - 1e-4), c), target)


@torch.no_grad()
def sample(model, kind, c_cond, c_unc, steps=50, guidance=2.0, seed=0, shape=(1, C.F_BINS, C.T_FRAMES), noise=None,
           c_noind=None, ind_guidance=0.0):
    """noise (B, *shape): the starting noise per item, so an item does not depend on its batch (scene/callbank.py);
    c_noind: the condition without the individual, ind_guidance > 0 pushes away from it (WP-S-09: the individual
    alone moves the output little)"""
    B = c_cond.shape[0]
    if noise is None:
        g = torch.Generator(device=c_cond.device).manual_seed(seed)
        x = torch.randn((B, *shape), generator=g, device=c_cond.device)
    else:
        x = noise.to(c_cond.device)

    three = c_noind is not None and ind_guidance > 0

    def f(x, t):
        tt = torch.full((B,), float(t), device=x.device)
        n = 3 if three else 2
        out = model(torch.cat([x] * n), torch.cat([tt] * n), torch.cat([c_cond, c_unc] + ([c_noind] if three else [])))
        pc, pu = out[:B], out[B:2 * B]
        return pu + guidance * (pc - pu) + (ind_guidance * (pc - out[2 * B:]) if three else 0)

    if kind == "cfm":
        ts = torch.linspace(0, 1, steps + 1)
        for a, b in zip(ts[:-1], ts[1:]):
            x = x + (b - a) * f(x, a)
        return x.clamp(-1, 1)
    ts = torch.linspace(1 - 1e-4, 1e-4, steps + 1)                # DDIM, eta = 0
    for a, b in zip(ts[:-1], ts[1:]):
        al, si = alpha_sigma(a); al2, si2 = alpha_sigma(b)
        v = f(x, a)
        x0, eps = al * x - si * v, si * x + al * v
        x = al2 * x0.clamp(-1, 1) + si2 * eps
    return x.clamp(-1, 1)
