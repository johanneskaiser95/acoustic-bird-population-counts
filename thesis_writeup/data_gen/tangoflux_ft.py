#!/usr/bin/env python3
"""TangoFlux auf den Trainingsrufen des eigenen Generators nachtrainieren (Fine-Tuning), als Gegenstück zu Deng et al.

Warum eigene Schleife statt tangoflux/train.py: Die Rufe liegen als waves.npy vor, nicht als Dateien, und gezogen wird
wie beim eigenen Generator (Arten proportional zur Wurzel der Rufzahl, train.Data im alten Repo). Sonst wie das
Originaltraining: Audio 44,1 kHz Stereo, mit Stille auf 30 s aufgefüllt, VAE und Text-Encoder eingefroren, trainiert
werden Transformer und fc, AdamW 3e-5. Text je Ruf: Prompt a oder b aus fremdmodelle.py (je zur Hälfte), Dauer = Rufdauer.
Erzeugt wird danach mit fremdmodelle.py tangofluxft.

    .venv_tflux/bin/python data_gen/tangoflux_ft.py --steps 20000 [--batch 8]
"""
import argparse, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torchaudio
from fremdmodelle import NAME, SCI, PROMPTS, SR, HERE

INPUT = Path.home() / "projects/bird_population/data/data_gen"      # snippets.parquet, waves.npy
OUT = HERE / "work/models/tangoflux_ft"
SR_TF, PAD_S = 44_100, 30


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20_000); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--save", type=int, default=2_000)
    a = ap.parse_args()
    from tangoflux import TangoFluxInference
    tf = TangoFluxInference(name="declare-lab/TangoFlux")
    model, vae = tf.model, tf.vae.eval().requires_grad_(False)
    model.text_encoder.eval().requires_grad_(False)
    params = [*model.transformer.parameters(), *model.fc.parameters()]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=1e-8, eps=1e-8)
    OUT.mkdir(parents=True, exist_ok=True)
    step, ck = 0, OUT / "last.pt"
    if ck.exists():
        s = torch.load(ck, map_location="cuda")
        model.transformer.load_state_dict(s["transformer"]); model.fc.load_state_dict(s["fc"]); opt.load_state_dict(s["opt"]); step = s["step"]
        print("weiter ab Schritt", step, flush=True)

    d = pd.read_parquet(INPUT / "snippets.parquet").reset_index(drop=True)
    d = d[d.split == "train"]
    n = d.species.map(d.species.value_counts())
    p = (n ** -0.5 / (n ** -0.5).sum()).to_numpy()
    waves = np.load(INPUT / "waves.npy", mmap_mode="r")
    rng = np.random.default_rng(step)                                   # nach einer Wiederaufnahme andere Ziehungen
    print(len(d), "Trainingsrufe", d.species.value_counts().to_dict(), flush=True)

    def save():
        torch.save({"transformer": model.transformer.state_dict(), "fc": model.fc.state_dict(), "opt": opt.state_dict(), "step": step}, ck)

    model.train(); model.text_encoder.eval()
    t0, run = time.time(), []
    while step < a.steps:
        r = d.iloc[np.sort(rng.choice(len(d), a.batch, p=p))]
        x = torch.from_numpy(waves[r.index.to_numpy()].astype(np.float32) / 32767).cuda()
        x = torchaudio.functional.resample(x, SR, SR_TF)
        x = torch.nn.functional.pad(x, (0, PAD_S * SR_TF - x.shape[1]))[:, None].repeat(1, 2, 1)
        text = [PROMPTS[k].format(name=NAME[sp], sci=SCI[sp]) for sp, k in zip(r.species, rng.choice(list(PROMPTS), a.batch))]
        dur = torch.tensor(r.duration.to_numpy(), device="cuda", dtype=torch.float32)
        with torch.no_grad():
            lat = torch.cat([vae.encode(x[i:i + 1]).latent_dist.sample() for i in range(len(x))]).transpose(1, 2)   # einzeln: 8 x 30 s sprengen den Speicher
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(lat, text, duration=dur, sft=True)[0]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); step += 1; run.append(loss.item())
        if step % 50 == 0:
            print(f"Schritt {step}  Loss {np.mean(run):.4f}  {(time.time() - t0) / len(run):.2f} s/Schritt", flush=True)
            t0, run = time.time(), []
        if step % a.save == 0 or step == a.steps:
            save()
    (OUT / "DONE").write_text(f"{step}\n")
    print("fertig", step, flush=True)
