"""Waveform <-> normalised log-magnitude spectrogram (F_BINS x T_FRAMES) and Griffin-Lim, batched on the GPU.

The models generate magnitudes only; Griffin-Lim is the vocoder. Why not a neural vocoder: the speech HiFi-GANs the
TTS papers use are trained on voices below 8 kHz, and the detector reads spectrograms anyway. 'copy_gl' in
generate.py measures what Griffin-Lim alone costs. Copied unchanged from archive/spec.py.
"""
from __future__ import annotations
import numpy as np, torch
import config as C


def _win(dev):
    return torch.hann_window(C.N_FFT, device=dev)


def to_spec(wav: torch.Tensor) -> torch.Tensor:
    """(B, CANVAS) float -> (B, 1, F_BINS, T_FRAMES) in [-1, 1]"""
    S = torch.stft(wav, C.N_FFT, C.HOP, window=_win(wav.device), center=True, return_complex=True)[:, 1:C.F_BINS + 1]
    s = torch.log(S.abs().clamp_min(float(np.exp(C.LOG_FLOOR))))
    return ((s - C.LOG_MID) / C.LOG_HALF).clamp(-1, 1).unsqueeze(1)


def to_mag(spec: torch.Tensor) -> torch.Tensor:
    """inverse of to_spec without phase: (B, 1, F, T) -> (B, N_FFT//2+1, T), DC and Nyquist zero"""
    m = torch.exp(spec.squeeze(1).clamp(-1, 1) * C.LOG_HALF + C.LOG_MID)
    m = torch.where(spec.squeeze(1) <= (C.LOG_FLOOR - C.LOG_MID) / C.LOG_HALF + 1e-3, torch.zeros_like(m), m)
    z = torch.zeros(m.shape[0], 1, m.shape[2], device=m.device)
    full = torch.cat([z, m, z], 1)
    return full[:, :C.N_FFT // 2 + 1]


def griffin_lim(spec: torch.Tensor, n_iter: int = 64, momentum: float = 0.99, phase0: torch.Tensor | None = None) -> torch.Tensor:
    """fast Griffin-Lim (Perraudin et al. 2013) -> (B, CANVAS); phase0 in [0, 1) per item makes an item batch-independent"""
    mag = to_mag(spec)
    w = _win(spec.device)
    if phase0 is None:
        g = torch.Generator(device=spec.device).manual_seed(0)
        phase0 = torch.rand(mag.shape, generator=g, device=spec.device)
    ang = torch.exp(2j * torch.pi * phase0.to(spec.device))
    prev = torch.zeros_like(ang)
    for _ in range(n_iter):
        y = torch.istft(mag * ang, C.N_FFT, C.HOP, window=w, center=True, length=C.CANVAS)
        reb = torch.stft(y, C.N_FFT, C.HOP, window=w, center=True, return_complex=True)
        ang_new = reb - momentum / (1 + momentum) * prev
        prev = reb
        ang = ang_new / ang_new.abs().clamp_min(1e-8)
    return torch.istft(mag * ang, C.N_FFT, C.HOP, window=w, center=True, length=C.CANVAS)
