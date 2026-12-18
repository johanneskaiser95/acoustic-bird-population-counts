#!/usr/bin/env python3
"""WP-V-01/04/05: render saved spectrograms (generate.py specs) with one vocoder, so that every vocoder gets exactly the
same input. Runs in the vocoder venv (vocos, BigVGAN).

    SA=work/t2a/stable-audio-3/.venv/bin/python
    CUDA_VISIBLE_DEVICES=0 $SA vocode.py --vocoder vocos --versions copy multi_s0_g2 ...
        -> work/gen/<version>+<vocoder>/<species>/<source>_<i>.wav   ('copy' = the real calls' spectrograms)
    then as for every version: $PY generate.py clips --versions ..., detect.py, metrics.py

Vocoders: vocos2 (WP-F-01, Vocos trained on; any other vocos* name = its folder under work/vocoder), gl64 (the Griffin-Lim of all earlier versions; regenerating the spectrograms reproduces those WAVs exactly, so the
existing results serve as the gl64 baseline), gl256 (more iterations), vocos (vocoder_vocos.py), bigvgan0 (BigVGAN-v2
zero-shot), bigvganft (fine-tuned, vocoder_bigvgan.py).
"""
from __future__ import annotations
import argparse
import numpy as np, soundfile as sf, torch
import config as C, spec as S
from generate import conditions, trim

DEV = torch.device("cuda")
BATCH = 32


def renderer(name: str):
    if name in ("gl64", "gl256"):
        n = int(name[2:])
        return lambda s: S.griffin_lim(s.to(DEV), n_iter=n)
    if name.startswith("vocos") or name.startswith("smokevocos"):
        import vocoder_vocos as V
        net = V.load(C.WORK / "vocoder" / name / "best.pt")
        def f(s):
            with torch.no_grad():
                return net(s.to(DEV)[:, 0].float()).clamp(-1, 1)
        return f
    if name in ("bigvgan0", "bigvganft"):
        import vocoder_bigvgan as B
        net = B.load(fine_tuned=name == "bigvganft")
        return lambda s: B.render(s, net)
    raise ValueError(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocoder", required=True, help="gl64, gl256, vocos, vocos2, bigvgan0, bigvganft")
    ap.add_argument("--versions", nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=0, help="first calls per species (smoke tests)")
    a = ap.parse_args()
    c = conditions()
    render = renderer(a.vocoder)
    for v in a.versions:
        out = C.WORK / "gen" / f"{v}+{a.vocoder}"
        if (out / "DONE").exists():
            print(f"[skip] {out.name}", flush=True); continue
        for sp, g in c.groupby("species", sort=False):
            spec = np.load(C.WORK / "spec" / v / f"{sp}.npy")
            assert len(spec) == len(g), (v, sp)
            if a.limit:
                spec, g = spec[:a.limit], g.head(a.limit)
            y = torch.cat([render(torch.from_numpy(spec[k:k + BATCH].astype(np.float32))[:, None]).cpu()
                           for k in range(0, len(spec), BATCH)]).numpy()
            (out / sp).mkdir(parents=True, exist_ok=True)
            for name, dur, yy in zip(g.name, g.duration, y):
                sf.write(out / sp / f"{name.split('__')[1]}.wav", trim(yy, dur), C.SR)
        (out / "DONE").write_text("ok\n")
        print(f"  {out.name}", flush=True)


if __name__ == "__main__":
    main()
