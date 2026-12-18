#!/usr/bin/env python3
"""Flow-Matching-Rufe (multi_conv, Versionen multibudget_* und match_*) durch neuronale Vocoder statt Griffin-Lim.

Warum eigene Datei: ddpm.py ersetzt beim Import den Sampler durch DDIM; hier bleibt der Flow-Matching-Sampler des
alten Repos. Modelle und Vocoder werden nur verlinkt, alle Ausgaben landen unter data_gen/work dieses Repos.
Clips, Detektoren und Metriken laufen danach über ddpm.py (dort wird nichts mehr erzeugt).

    python data_gen/vocoder_fm.py specs --versions multibudget_s0_g1 ...              (Projekt-venv)
    <Vocoder-venv>/python data_gen/vocoder_fm.py vocode --vocoder vocos2 --versions multibudget_s0_g1 ...
"""
import runpy, shutil, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = Path.home() / "projects/bird_population/data_gen"
sys.path.insert(0, str(OLD))
import config as C  # noqa: E402

OLD_WORK, OLD_RESULTS = C.WORK, C.RESULTS
C.WORK, C.RESULTS = HERE / "work", HERE / "results"

if __name__ == "__main__":
    step = sys.argv.pop(1)
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    if not (C.RESULTS / "conditions.csv").exists():
        shutil.copy2(OLD_RESULTS / "conditions.csv", C.RESULTS / "conditions.csv")
    links = ["vocoder", "hf", *(f"models/{p.name}" for p in (OLD_WORK / "models").iterdir() if p.name.startswith(("multibudget_s", "match_")))]
    for rel in links:
        src, dst = OLD_WORK / rel, C.WORK / rel
        if src.exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(src, target_is_directory=True)
    script = {"specs": "generate.py", "vocode": "vocode.py"}[step]
    sys.argv = [str(OLD / script), *(["specs"] if step == "specs" else []), *sys.argv[1:]]
    runpy.run_path(sys.argv[0], run_name="__main__")
