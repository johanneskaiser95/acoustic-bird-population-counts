"""Conditional U-Net on the call spectrogram, trained with optimal-transport conditional flow matching.

The archived model.py without the individual vectors of WP-S-02/S-09 and without the diffusion objective; module names
are kept, so the archived multi-species cfm checkpoint loads into UNet(n_sp=8). A single-species model is the same
network with n_sp = 1: the species embedding becomes a constant, everything else is identical.
Condition = species, call type, duration, 2-d voice; dropped together with p = 0.1 for classifier-free guidance.
WP-F-07 adds a second dropout of the attributes alone. It is nested (no "attributes without species"), because the call-type
embedding is indexed per species and would leak the species.
"""
from __future__ import annotations
import math
import torch, torch.nn as nn, torch.nn.functional as F
import config as C

SMIN = 1e-4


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
    def __init__(self, n_sp: int, ch=(48, 96, 160, 256), emb=256):
        super().__init__()
        self.n_sp = n_sp
        self.t_mlp = nn.Sequential(nn.Linear(128, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.sp = nn.Embedding(n_sp + 1, emb)                    # last index = dropped
        self.ct = nn.Embedding(n_sp * C.N_TYPES + 1, emb)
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

    def cond(self, sp, ct, dur, voice, drop, drop_attr=None):
        """sp = species id within this model, ct = sp * N_TYPES + call type, dur in frames, voice (B, 2) z-scored;
        drop (B,) bool -> unconditional; drop_attr (B,) bool -> species only"""
        attr = drop if drop_attr is None else drop | drop_attr
        sp = torch.where(drop, self.n_sp, sp)
        ct = torch.where(attr, self.n_sp * C.N_TYPES, ct)
        keep = (~attr).float()[:, None]
        cont = torch.cat([sinus(dur, 64) * keep, voice * keep, keep], 1)
        return self.sp(sp) + self.ct(ct) + self.cont(cont)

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


def narrow(state: dict, sid: int, n_sp: int = len(C.SPECIES)) -> dict:
    """the weights of a multi-species model as the single-species network of species id sid (WP-F-03)"""
    s = dict(state)
    s["sp.weight"] = state["sp.weight"][[sid, n_sp]]
    s["ct.weight"] = state["ct.weight"][[*range(sid * C.N_TYPES, (sid + 1) * C.N_TYPES), n_sp * C.N_TYPES]]
    return s


def loss(model, x1, c, per_item: bool = False):
    """OT path x_t = (1 - (1 - smin) t) n + t x1, target velocity x1 - (1 - smin) n"""
    t = torch.rand(x1.shape[0], device=x1.device)
    n = torch.randn_like(x1)
    tt = t[:, None, None, None]
    xt, target = (1 - (1 - SMIN) * tt) * n + tt * x1, x1 - (1 - SMIN) * n
    e = (model(xt, t, c).float() - target) ** 2
    return e.mean((1, 2, 3)) if per_item else e.mean()


@torch.no_grad()
def sample(model, c_cond, c_unc, steps=50, guidance=2.0, seed=0, shape=(1, C.F_BINS, C.T_FRAMES), c_species=None, g_attr=None):
    """Euler from noise (t = 0) to a call (t = 1), v = v_u + g (v_c - v_u).
    With c_species (WP-F-07): v = v_u + g (v_s - v_u) + g_attr (v_c - v_s), which is the line above at g = g_attr."""
    B = c_cond.shape[0]
    g = torch.Generator(device=c_cond.device).manual_seed(seed)
    x = torch.randn((B, *shape), generator=g, device=c_cond.device)
    ts = torch.linspace(0, 1, steps + 1)
    for a, b in zip(ts[:-1], ts[1:]):
        tt = torch.full((B,), float(a), device=x.device)
        if c_species is not None:
            vc, vs, vu = model(torch.cat([x, x, x]), torch.cat([tt, tt, tt]), torch.cat([c_cond, c_species, c_unc])).chunk(3)
            x = x + (b - a) * (vu + guidance * (vs - vu) + g_attr * (vc - vs))
            continue
        out = model(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([c_cond, c_unc]))
        x = x + (b - a) * (out[B:] + guidance * (out[:B] - out[B:]))
    return x.clamp(-1, 1)
