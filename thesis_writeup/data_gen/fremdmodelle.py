#!/usr/bin/env python3
"""Rufe aus vortrainierten Text-zu-Audio-Modellen, ohne Training auf unseren Daten (Tabelle "ohne Training").

Warum so: Gleiches Protokoll wie der vorhandene Stable-Audio-Vergleich (bird_population/data_gen/t2a.py, Versionen
t2a_a, t2a_b), damit die Zeilen nebeneinander stehen dürfen: dieselben zwei Prompts (a = Name + wissenschaftlicher Name,
b = nur Name), eine Erzeugung je Zeile von results/conditions.csv, daraus der lauteste Abschnitt in der Dauer des
zugeordneten echten Rufs, ein-/ausgeblendet und auf REF_RMS gebracht wie generate.trim().
Ablage work/gen/<modell>_<prompt>/<art>/<quelle>_<i>.wav (32 kHz); Clips, Detektoren und Metriken laufen danach über
data_gen/ddpm.py. Eigene Umgebungen, weil diffusers im Projekt-venv fehlt und AudioLDM 2 transformers 4.x braucht;
TangoFlux bringt ein eigenes Paket mit (git+https://github.com/declare-lab/TangoFlux) und erzeugt je Aufruf einen Clip.

    .venv_t2a/bin/python data_gen/fremdmodelle.py audioldm [--limit 2]
    .venv_t2a2/bin/python data_gen/fremdmodelle.py audioldm2
    .venv_tflux/bin/python data_gen/fremdmodelle.py tangoflux
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, torch, librosa

HERE = Path(__file__).resolve().parent
SR, REF_RMS, N_FFT, CLIP_S = 32_000, 0.05, 1024, 5.0      # wie bird_population/data_gen/config.py; 5 s ist die Länge der Modellkarten
NAME = {"flamingo": "Greater Flamingo", "quelea": "Red-billed Quelea", "hadada": "Hadada Ibis", "house_sparrow": "House Sparrow",
        "oystercatcher": "Eurasian Oystercatcher", "wigeon": "Eurasian Wigeon", "hoopoe": "Eurasian Hoopoe", "turtle_dove": "European Turtle-Dove"}
SCI = {"flamingo": "Phoenicopterus roseus", "quelea": "Quelea quelea", "hadada": "Bostrychia hagedash", "house_sparrow": "Passer domesticus",
       "oystercatcher": "Haematopus ostralegus", "wigeon": "Mareca penelope", "hoopoe": "Upupa epops", "turtle_dove": "Streptopelia turtur"}
PROMPTS = {"a": "{name} ({sci}) call, single bird, close recording, no background",        # wörtlich aus t2a.py
           "b": "{name} call, single bird, close recording, no background"}
MODELS = {"audioldm": ("cvssp/audioldm-s-full-v2", 16_000, dict(num_inference_steps=100, guidance_scale=2.5)),
          "audioldm2": ("cvssp/audioldm2", 16_000, dict(num_inference_steps=200, guidance_scale=3.5)),
          "tangoflux": ("declare-lab/TangoFlux", 44_100, dict(steps=50, guidance_scale=4.5)),      # Werte der Modellkarte
          "tangofluxft": ("declare-lab/TangoFlux", 44_100, dict(steps=50, guidance_scale=4.5))}    # nach tangoflux_ft.py


def loudest(y: np.ndarray, n: int) -> np.ndarray:
    n = min(max(n, N_FFT), len(y))
    e = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
    k = int(np.argmax(e[n:] - e[:-n]))
    return y[k:k + n]


def finish(y: np.ndarray) -> np.ndarray:
    y = y.copy(); f = min(160, len(y) // 4)
    y[:f] *= np.linspace(0, 1, f); y[-f:] *= np.linspace(1, 0, f)
    return y * (REF_RMS / (np.sqrt(np.mean(y ** 2)) + 1e-9))


def tangoflux(ft: bool, kw: dict):
    """run(text, gen, durs) -> Wellenformen bei 44,1 kHz; auch von zaehler_tangoflux.py benutzt"""
    from tangoflux import TangoFluxInference
    tf = TangoFluxInference(name=MODELS["tangoflux"][0])
    if ft:                                                            # nachtrainiert auf Rufen bis 1,5 s: Dauer des echten Rufs anfordern
        s = torch.load(HERE / "work/models/tangoflux_ft/last.pt", map_location="cuda")
        tf.model.transformer.load_state_dict(s["transformer"]); tf.model.fc.load_state_dict(s["fc"]); tf.model.eval()

    def run(text, gen, durs):
        torch.manual_seed(int(gen.initial_seed()))                    # generate() nimmt keinen Generator
        return [tf.generate(x, duration=float(max(d, 0.25)) if ft else CLIP_S, **kw).float().mean(0).cpu().numpy() for x, d in zip(text, durs)]
    return run


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=list(MODELS)); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    repo, sr, kw = MODELS[a.model]
    out = {p: HERE / "work/gen" / f"{a.model}_{p}" for p in PROMPTS}
    if all((o / "DONE").exists() for o in out.values()):
        raise SystemExit(f"[skip] {a.model}")
    if a.model.startswith("tangoflux"):
        run = tangoflux(a.model == "tangofluxft", kw)
    else:
        from diffusers import AudioLDMPipeline, AudioLDM2Pipeline
        pipe = {"audioldm": AudioLDMPipeline, "audioldm2": AudioLDM2Pipeline}[a.model].from_pretrained(repo, torch_dtype=torch.float16).to("cuda")
        pipe.set_progress_bar_config(disable=True)

        def run(text, gen, durs):
            return pipe(text, audio_length_in_s=CLIP_S, generator=gen, **kw).audios
    c = pd.read_csv(HERE / "results/conditions.csv")
    if a.limit:
        c = c.groupby(["species", "source"], sort=False).head(a.limit)
    for p, o in out.items():
        for k in range(0, len(c), a.batch):
            r = c.iloc[k:k + a.batch]
            files = [o / sp / f"{n.split('__')[1]}.wav" for sp, n in zip(r.species, r.name)]
            if all(f.exists() for f in files):
                continue                                              # Wiederaufnahme nach Abbruch
            gen = torch.Generator("cuda").manual_seed(int(r.index[0]))
            text = [PROMPTS[p].format(name=NAME[sp], sci=SCI[sp]) for sp in r.species]
            for y, f, dur in zip(run(text, gen, r.duration), files, r.duration):
                y = librosa.resample(np.asarray(y, dtype=np.float32), orig_sr=sr, target_sr=SR)
                f.parent.mkdir(parents=True, exist_ok=True)
                sf.write(f, finish(loudest(y, int(dur * SR))), SR)
            if k % (a.batch * 25) == 0:
                print(f"  {a.model}_{p} {k}/{len(c)}", flush=True)
    if not a.limit:
        for o in out.values():
            (o / "DONE").write_text("ok\n")
    print("fertig", a.model, flush=True)
