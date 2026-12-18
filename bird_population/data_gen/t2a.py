#!/usr/bin/env python3
"""WP-E-08: a general text-to-audio model (Stable Audio 3 medium) as the state-of-the-art comparison, through the same
clip and detector protocol as our generators. Runs in its own venv (work/t2a/stable-audio-3/.venv: torch cu128 + flash-attn),
the shared venv stays untouched.

    SA=work/t2a/stable-audio-3/.venv/bin/python
    CUDA_VISIBLE_DEVICES=0 $SA t2a.py [--prompts a b]     -> work/gen/t2a_<p>/<species>/<source>_<i>.wav
    then: $PY generate.py clips --versions t2a_a t2a_b

One generation per test condition (results/conditions.csv), 3 s at 44.1 kHz stereo -> mono 32 kHz; kept is the window of
the paired real call's duration with the most energy, faded and normalised like every other version (generate.trim).
Prompts are fixed before looking at any output: a = common + scientific name, b = common name only.
"""
from __future__ import annotations
import argparse
import numpy as np, pandas as pd, soundfile as sf, torch, torchaudio
import config as C

PROMPTS = {"a": "{name} ({sci}) call, single bird, close recording, no background",
           "b": "{name} call, single bird, close recording, no background"}
GEN_S = 3.0
BATCH = 16


def trim(y: np.ndarray, dur_s: float) -> np.ndarray:
    """generate.trim on the loudest window of the paired duration"""
    n = max(int(dur_s * C.SR), C.N_FFT)
    cs = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
    k = int((cs[n:] - cs[:-n]).argmax()) if len(y) > n else 0
    y = y[k:k + n].copy()
    f = min(160, n // 4)
    y[:f] *= np.linspace(0, 1, f); y[-f:] *= np.linspace(1, 0, f)
    return y * (C.REF_RMS / (np.sqrt(np.mean(y ** 2)) + 1e-9))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", nargs="+", default=list(PROMPTS))
    ap.add_argument("--species", nargs="+", default=list(C.SPECIES))
    a = ap.parse_args()
    from stable_audio_3 import StableAudioModel
    model = StableAudioModel.from_pretrained("medium")
    c = pd.read_csv(C.RESULTS / "conditions.csv")
    for p in a.prompts:
        v = f"t2a_{p}"
        if (C.WORK / "gen" / v / "DONE").exists():
            print(f"[skip] {v}", flush=True); continue
        for sp in a.species:
            g = c[c.species == sp]
            o = C.WORK / "gen" / v / sp; o.mkdir(parents=True, exist_ok=True)
            text = PROMPTS[p].format(name=C.SPECIES[sp], sci=C.SCI[sp])
            for k in range(0, len(g), BATCH):
                r = g.iloc[k:k + BATCH]
                seed = list(C.SPECIES).index(sp) * 100_000 + k
                y = model.generate(prompt=text, duration=GEN_S, batch_size=len(r), seed=seed)
                y = torch.as_tensor(y).float().cpu()
                y = y if y.ndim == 3 else y[None]
                y = torchaudio.functional.resample(y.mean(1), model.model.sample_rate, C.SR)
                for name, dur, yy in zip(r.name, r.duration, y.numpy()):
                    sf.write(o / f"{name.split('__')[1]}.wav", trim(yy, dur), C.SR)
            print(f"  {v} {sp}: {len(g)}  “{text}”", flush=True)
        (C.WORK / "gen" / v / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
