"""Stage 1: per-species call encoder (one call -> voice embedding).
Stage 2: set counter (all embeddings of an aviary -> number of individuals).

Frontend   one log-mel view per band, stacked as channels (B, n_bands, 64, T);
           per-frequency mean over time removed -> stationary channel colour
           (microphone, room EQ) cannot carry identity.
Descriptor peak frequency, centroid, bandwidth (mean+std), FM slope, duration
           from the core band. Amplitude is left out on purpose: it encodes
           distance to the microphone, not the bird.
Encoder    3 conv blocks (C->32->64->128), mean||max over frequency, 2-layer
           BiGRU 128, attentive statistics pooling, Linear -> 192, L2-norm.
Loss       AAM-softmax (default); SupCon and batch-hard triplet as pairwise
           alternatives for few pseudo-individuals (WP-309).
Counter    ISAB x2 (32 inducing points, so 5,000 calls stay cheap) -> PMA with
           one seed -> MLP -> log N. PMA is a weighted mean, so the output does
           not grow with the number of calls: N has to come from how spread the
           voices are, not from how often they call.
"""
from __future__ import annotations
import math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import config as C


class BandFrontend(nn.Module):
    def __init__(self, bands: list[tuple[int, int]], core: tuple[int, int] | None = None):
        """core: descriptor band, default bands[0]; the band ablation (WP-308) pins it to the species core band."""
        super().__init__()
        import librosa
        mels = [librosa.filters.mel(sr=C.SR, n_fft=C.N_FFT, n_mels=C.N_MELS, fmin=lo, fmax=hi) for lo, hi in bands]
        self.register_buffer("mel", torch.tensor(np.array(mels), dtype=torch.float32))          # (C, M, F)
        self.register_buffer("window", torch.hann_window(C.N_FFT))
        lo, hi = core or bands[0]
        f = torch.linspace(0, C.SR / 2, C.N_FFT // 2 + 1)
        self.register_buffer("core", ((f >= lo) & (f <= hi)).float())
        self.register_buffer("freqs", f)

    def spec(self, wav: torch.Tensor) -> torch.Tensor:                                  # (B, L) -> (B, F, T)
        return torch.stft(wav, C.N_FFT, C.HOP, window=self.window, return_complex=True).abs()

    def forward(self, wav: torch.Tensor, augment: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.spec(wav)
        m = torch.einsum("cmf,bft->bcmt", self.mel, s)
        db = 20 * torch.log10(m.clamp_min(1e-5))
        x = db - db.mean(dim=3, keepdim=True)                                         # per-band CMN
        x = x / (x.std(dim=(2, 3), keepdim=True) + 1e-5)
        if augment:                                                                    # SpecAugment, time only:
            B, _, _, T = x.shape                                                       # frequency masks would erase
            for b in range(B):                                                         # the pitch cues we want
                w = int(torch.randint(0, max(1, T // 8), ()))
                t0 = int(torch.randint(0, T - w + 1, ()))
                x[b, :, :, t0:t0 + w] = 0
        return x, self.descriptors(s)

    def descriptors(self, s: torch.Tensor) -> torch.Tensor:                           # (B, F, T) -> (B, 8)
        p = s.pow(2) * self.core[None, :, None]
        e = p.sum(1)                                                                   # band energy per frame
        on = (10 * torch.log10(e / e.amax(1, keepdim=True).clamp_min(1e-12) + 1e-12) > -20).float()
        w = p / p.sum(1, keepdim=True).clamp_min(1e-12)
        f = self.freqs[None, :, None]
        cen = (w * f).sum(1)
        bw = ((w * (f - cen[:, None]) ** 2).sum(1)).sqrt()
        peak = self.freqs[p.argmax(1)]
        n = on.sum(1).clamp_min(1)
        mean = lambda v: (v * on).sum(1) / n
        std = lambda v: (((v - mean(v)[:, None]) ** 2 * on).sum(1) / n).sqrt()
        t = torch.arange(on.shape[1], device=on.device, dtype=torch.float32)[None]
        tc = t - mean(t.expand_as(on))[:, None]
        slope = (tc * (peak - mean(peak)[:, None]) * on).sum(1) / ((tc ** 2 * on).sum(1) + 1e-6)
        dur = n * C.HOP / C.SR
        d = torch.stack([mean(peak), std(peak), mean(cen), mean(bw), std(cen), slope * C.SR / C.HOP, dur,
                         torch.log(n)], 1)
        return d / torch.tensor([1e3, 1e3, 1e3, 1e3, 1e3, 1e4, 1.0, 5.0], device=d.device)


def block(cin: int, cout: int, p: float) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.MaxPool2d((2, 1)), nn.Dropout(p))                          # keep time resolution


class AttentiveStatsPool(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.att = nn.Sequential(nn.Linear(d, 128), nn.Tanh(), nn.Linear(128, 1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:                                # (B, T, d) -> (B, 2d)
        a = torch.softmax(self.att(h), dim=1)
        mu = (a * h).sum(1)
        sd = ((a * (h - mu[:, None]) ** 2).sum(1)).clamp_min(1e-6).sqrt()
        return torch.cat([mu, sd], 1)


class CallEncoder(nn.Module):
    def __init__(self, bands: list[tuple[int, int]], use_descriptors: bool = True, p: float = 0.1,
                 core: tuple[int, int] | None = None):
        super().__init__()
        self.frontend = BandFrontend(bands, core)
        self.use_descriptors = use_descriptors
        self.cnn = nn.Sequential(block(len(bands), 32, p), block(32, 64, p), block(64, 128, p))
        self.gru = nn.GRU(256, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25)
        self.pool = AttentiveStatsPool(256)
        self.proj = nn.Sequential(nn.Linear(512 + 8 * use_descriptors, 256), nn.ReLU(inplace=True),
                                  nn.Linear(256, C.EMB_DIM))

    def forward(self, wav: torch.Tensor, augment: bool = False) -> torch.Tensor:
        x, d = self.frontend(wav, augment)
        h = self.cnn(x)                                                                # (B, 128, M/8, T)
        h = torch.cat([h.mean(2), h.amax(2)], 1).transpose(1, 2)                       # (B, T, 256)
        z = self.pool(self.gru(h)[0])
        if self.use_descriptors:
            z = torch.cat([z, d], 1)
        return F.normalize(self.proj(z), dim=1)


class AAMSoftmax(nn.Module):
    """Additive angular margin over pseudo-individuals (speaker-verification loss)."""
    def __init__(self, n_classes: int, m: float = 0.2, s: float = 30.0):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_classes, C.EMB_DIM) * 0.01)
        self.m, self.s = m, s

    def forward(self, e: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        cos = e @ F.normalize(self.w, dim=1).T
        theta = torch.acos(cos.clamp(-1 + 1e-7, 1 - 1e-7))
        logits = torch.where(F.one_hot(y, cos.shape[1]).bool(), torch.cos(theta + self.m), cos)
        return F.cross_entropy(self.s * logits, y)


class SupConLoss(nn.Module):
    """Supervised contrastive loss (Khosla et al. 2020) within the P x K batch: every other call of the
    same pseudo-individual is a positive. No weight per class, so few classes do not starve it (WP-309)."""
    def __init__(self, tau: float = 0.1):
        super().__init__()
        self.tau = tau

    def forward(self, e: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(len(y), dtype=torch.bool, device=e.device)
        s = (e @ e.T / self.tau).masked_fill(eye, -1e4)
        logp = s - torch.logsumexp(s, dim=1, keepdim=True)
        pos = (y[:, None] == y[None]) & ~eye
        return -((logp * pos).sum(1) / pos.sum(1).clamp_min(1)).mean()


class BatchHardTriplet(nn.Module):
    """Triplet loss with batch-hard mining (Hermans et al. 2017): per anchor the farthest positive and
    the nearest negative, Euclidean distance on the unit sphere (WP-309)."""
    def __init__(self, margin: float = 0.3):
        super().__init__()
        self.margin = margin

    def forward(self, e: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        d = (2 - 2 * e @ e.T).clamp_min(1e-8).sqrt()
        same = y[:, None] == y[None]
        hp = d.masked_fill(~same, 0).amax(1)                                           # diagonal ~0, never the max
        hn = d.masked_fill(same, 4.0).amin(1)
        return F.relu(hp - hn + self.margin).mean()


LOSSES = {"aam": AAMSoftmax, "supcon": SupConLoss, "triplet": BatchHardTriplet}


class MAB(nn.Module):
    def __init__(self, d: int, heads: int = 4):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(inplace=True), nn.Linear(2 * d, d))

    def forward(self, q, k, mask=None):
        h = self.ln1(q + self.att(q, k, k, key_padding_mask=mask)[0])
        return self.ln2(h + self.ff(h))


class ISAB(nn.Module):
    def __init__(self, d: int, m: int = 32):
        super().__init__()
        self.ind = nn.Parameter(torch.randn(1, m, d) / math.sqrt(d))
        self.mab1, self.mab2 = MAB(d), MAB(d)

    def forward(self, x, mask=None):
        h = self.mab1(self.ind.expand(x.shape[0], -1, -1), x, mask)
        return self.mab2(x, h)


class SetCounter(nn.Module):
    def __init__(self, d: int = 128):
        super().__init__()
        self.inp = nn.Linear(C.EMB_DIM, d)
        self.enc = nn.ModuleList([ISAB(d), ISAB(d)])
        self.seed = nn.Parameter(torch.randn(1, 1, d) / math.sqrt(d))
        self.pma = MAB(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(inplace=True), nn.Linear(d, 1))

    def forward(self, e: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """e (B, n, EMB_DIM), mask True = padding -> log N (B,)"""
        h = self.inp(e)
        for blk in self.enc:
            h = blk(h, mask)
        return self.head(self.pma(self.seed.expand(e.shape[0], -1, -1), h, mask)[:, 0]).squeeze(1)
