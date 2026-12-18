#!/usr/bin/env python3
"""WP-E-04, fourth detector: BirdSet ConvNeXt-Base trained on XCL (9 736 Xeno-Canto species, DBD-research-group).
Needs transformers + torchaudio, so it runs in the Stable Audio venv; output format as detect.py.

    SA=work/t2a/stable-audio-3/.venv/bin/python
    CUDA_VISIBLE_DEVICES=0 $SA detect_birdset.py [--versions ...]   -> work/det/birdset/<cond>__<version>.npz

Preprocessing as the model card: 5 s at 32 kHz (our 2.75 s clips zero-padded), power spectrogram n_fft 1024 / hop 320,
128 HTK mel bands, dB with top_db 80, normalised with mean -4.268 / std 4.569. top_db is applied per clip (the card's
code takes the max over the whole batch, which would make a clip's score depend on its batch).
"""
from __future__ import annotations
import argparse
import numpy as np, soundfile as sf, torch, torchaudio
import config as C
from detect import SP, save, todo

REPO = "DBD-research-group/ConvNeXT-Base-BirdSet-XCL"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", nargs="+", default=None)
    a = ap.parse_args()
    from transformers import ConvNextForImageClassification
    dev = torch.device("cuda")
    net = ConvNextForImageClassification.from_pretrained(REPO, cache_dir=C.WORK / "hf").to(dev).eval()
    labels = [net.config.id2label[i] for i in range(len(net.config.id2label))]
    idx = [labels.index(C.EBIRD[s]) for s in SP]
    spec = torchaudio.transforms.Spectrogram(n_fft=1024, hop_length=320, power=2.0).to(dev)
    mel = torchaudio.transforms.MelScale(n_mels=128, n_stft=513, sample_rate=C.SR).to(dev)

    def prep(x: torch.Tensor) -> torch.Tensor:
        db = 10 * torch.log10(mel(spec(x)).clamp_min(1e-10))
        db = torch.maximum(db, db.amax((1, 2), keepdim=True) - 80)
        return ((db - -4.268) / 4.569).unsqueeze(1)

    for c, v, d in todo("birdset", a.versions):
        files = sorted(d.glob("*.wav"))
        S, T = [], []
        for k in range(0, len(files), 64):
            x = np.stack([np.pad(sf.read(f, dtype="float32")[0], (0, 5 * C.SR))[:5 * C.SR] for f in files[k:k + 64]])
            with torch.no_grad():
                lg = net(prep(torch.from_numpy(x).to(dev))).logits.float()
            S.append(torch.sigmoid(lg[:, idx]).cpu().numpy()); T += [labels[i] for i in lg.argmax(1).tolist()]
        save("birdset", c, v, [f.name for f in files], np.concatenate(S), T)
        print(f"birdset {c}/{v}", flush=True)


if __name__ == "__main__":
    main()
