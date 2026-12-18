#!/usr/bin/env python3
"""Diffusion-Nachbau: dasselbe U-Net, dieselben Daten und Bedingungen wie der Flow-Matching-Generator, aber als DDPM.

Warum: Der einzige faire Vergleich "Diffusion gegen Flow Matching" hält alles außer Zielgröße und Sampler fest.
Geändert sind nur model.loss (Rauschvorhersage, Cosinus-Plan nach Nichol & Dhariwal 2021) und model.sample
(DDIM, 50 Schritte, Classifier-Free Guidance auf dem Rauschen). Training, Daten, Generierung, Detektoren und
Metriken laufen im unveränderten Code des alten Repos (bird_population/data_gen), der hier nur importiert wird;
alle Ausgaben landen unter data_gen/work und data_gen/results DIESES Repos.

    python data_gen/ddpm.py train --species all --seed 0 --tag multiddpm_s0 --steps 25000 --resume
    python data_gen/ddpm.py generate calls --versions multiddpm_s0_g1
    python data_gen/ddpm.py generate clips --versions multiddpm_s0_g1
    python data_gen/ddpm.py detect aria --versions multiddpm_s0_g1      (ebenso birdnet, perch, score)
    python data_gen/ddpm.py metrics --versions multiddpm_s0_g1
Arme mit 'multi' im Namen laden work/models/<arm>_s<seed> (Regel aus generate.py), deshalb 'multiddpm'.
"""
from __future__ import annotations
import math, os, shutil, sys
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
# Liegt die Datei als Kopie im alten Repo (für den Cluster, dessen Worker nur bird_population kennt), ist HERE schon das alte data_gen.
OLD = HERE if (HERE / "config.py").exists() else Path(os.environ.get("BIRD_POPULATION", "/home/johannes/projects/bird_population")) / "data_gen"
sys.path.insert(0, str(OLD))
import config as C, model as M  # noqa: E402

OLD_WORK, OLD_RESULTS = C.WORK, C.RESULTS
C.WORK, C.RESULTS = HERE / "work", HERE / "results"
S_OFFSET = 0.008


def alpha_bar(s: torch.Tensor) -> torch.Tensor:
    """Anteil des Signals bei Diffusionszeit s (0 = Ruf, 1 = Rauschen)."""
    f = torch.cos((s + S_OFFSET) / (1 + S_OFFSET) * math.pi / 2) ** 2
    return (f / math.cos(S_OFFSET / (1 + S_OFFSET) * math.pi / 2) ** 2).clamp(1e-5, 1.0)


def loss(model, x0, c, per_item: bool = False):
    """x_s = sqrt(ab) x0 + sqrt(1 - ab) eps, Ziel eps. Das Netz erhält t = 1 - s, damit t = 1 wie beim
    Flow Matching 'Ruf' bedeutet und die Zeit-Einbettung dieselbe bleibt."""
    s = torch.rand(x0.shape[0], device=x0.device)
    eps = torch.randn_like(x0)
    ab = alpha_bar(s)[:, None, None, None]
    xs = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
    e = (model(xs, 1 - s, c).float() - eps) ** 2
    return e.mean((1, 2, 3)) if per_item else e.mean()


X0_MEAN = -0.779     # Mittel der Trainingsspektrogramme (4096 Rufe, Ziehung wie im Training, train.Data); fast alles ist Stille bei -1


@torch.no_grad()
def sample(model, c_cond, c_unc, steps=50, guidance=2.0, seed=0, shape=(1, C.F_BINS, C.T_FRAMES), c_species=None, g_attr=None):
    """DDIM (eta = 0) von s = 1 nach s = 0; eps = eps_u + g (eps_c - eps_u). Gleiches Startrauschen wie M.sample.

    Warum der erste Schritt den Datenmittelwert einsetzt: Bei s = 1 trägt x kein Signal, die beste Schätzung des Rufs ist
    das Mittel. Die Rauschvorhersage kann es dort nicht darstellen (x0 = (x - eps) / 0,003 verstärkt jeden Fehler um das
    300-Fache), und weil die Spektrogramme ein Mittel von -0,78 haben, läuft der Pfad sonst in rauschartige Bilder
    (ARIA-Rate 0,09 statt 0,5; gemessen an Seed 0). Ab einem echten verrauschten Ruf entrauscht das Modell richtig."""
    assert c_species is None, "zwei Guidance-Stärken sind im Nachbau nicht umgesetzt"
    B = c_cond.shape[0]
    gen = torch.Generator(device=c_cond.device).manual_seed(seed)
    x = torch.randn((B, *shape), generator=gen, device=c_cond.device)
    ss = torch.linspace(1, 0, steps + 1, device=x.device)
    for i, (a, b) in enumerate(zip(ss[:-1], ss[1:])):
        ab_a, ab_b = alpha_bar(a), alpha_bar(b)
        if i == 0:
            x0 = torch.full_like(x, X0_MEAN)
        else:
            out = model(torch.cat([x, x]), torch.cat([1 - a.expand(B)] * 2), torch.cat([c_cond, c_unc])).float()
            eps = out[B:] + guidance * (out[:B] - out[B:])
            x0 = ((x - (1 - ab_a).sqrt() * eps) / ab_a.sqrt()).clamp(-1, 1)
        eps = (x - ab_a.sqrt() * x0) / (1 - ab_a).sqrt()          # nach dem Begrenzen neu, damit x0 und eps zusammenpassen
        x = ab_b.sqrt() * x0 + (1 - ab_b).sqrt() * eps
    return x0


M.loss, M.sample = loss, sample


def link_shared() -> None:
    """Gleiche Paarung und gleiche echte Bezugsmenge wie im alten Repo: conditions.csv kopieren, die fertigen
    Ausgaben für 'real' und die Hintergrund-Clips nur verlinken (dort wird nichts geschrieben)."""
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    if not (C.RESULTS / "conditions.csv").exists():
        shutil.copy2(OLD_RESULTS / "conditions.csv", C.RESULTS / "conditions.csv")
    for rel in ("gen/real", "clips/clean/real", "clips/aviary/real", "clips/bg_only", "hf"):
        src, dst = OLD_WORK / rel, C.WORK / rel
        if src.exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(src, target_is_directory=True)
    for det in ("aria", "birdnet", "perch", "birdset"):
        for src in [*(OLD_WORK / "det" / det).glob("*__real.*"), *(OLD_WORK / "det" / det).glob("*__bg_only.*")]:
            dst = C.WORK / "det" / det / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                dst.symlink_to(src)


if __name__ == "__main__":
    step = sys.argv.pop(1)
    link_shared()
    if step == "train":
        import train
        train.main()
    elif step in ("generate", "detect", "detect_birdset", "metrics"):      # detect_birdset: im Stable-Audio-venv starten
        if step == "detect" and sys.argv[1] == "perch" and os.environ.get("DATA_GEN_TF_ENV") != "1":
            # detect.py startet sich für TensorFlow selbst neu und verlöre dabei diesen Wrapper: hier vorwegnehmen
            sys.path.insert(0, str(C.BASE))
            from run_baseline import gpu_env
            os.execve(sys.executable, [sys.executable, __file__, step, *sys.argv[1:]], {**gpu_env(), "DATA_GEN_TF_ENV": "1"})
        import runpy                       # die alten Skripte haben kein main(); config und model bleiben die gepatchten Module
        sys.argv[0] = str(OLD / f"{step}.py")
        runpy.run_path(sys.argv[0], run_name="__main__")
    else:
        sys.exit(f"unbekannter Schritt: {step}")
