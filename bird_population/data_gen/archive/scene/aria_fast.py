#!/usr/bin/env python3
"""aria-inference mit BirdNET in eigenen CPU-Prozessen. Warum (WP-A-06): BirdNET rechnet je Clip 39 ms auf einem Kern, Perch 32 ms auf der GPU,
nacheinander im selben Prozess. Der VRAM begrenzt die Prozesszahl, die GPU ist kaum ausgelastet. Rechenweg je Clip bleibt gleich, nur der Ort von BirdNET ändert sich.
    $PY aria_fast.py detect --input D --output O --model-dir M --min-confidence 0.05    Arbeiter: ARIA_BIRDNET_WORKERS (Vorgabe 3)"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

RT = None


def _init(args: tuple, kwargs: dict) -> None:
    global RT
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from aria_inference.birdnet_runtime import BirdNETRuntime
    RT = BirdNETRuntime(*args, **kwargs)


def _analyze(path: str):
    rec = RT.analyze_file(path)
    return None if rec is None else rec.detections


def main() -> None:
    import aria_inference.ensemble as E
    from aria_inference.cli import main as cli
    init, directory, analyze, made, futures = E.BirdNETRuntime.__init__, E.ARIAInference.process_directory, E.BirdNETRuntime.analyze_file, {}, {}

    def capture(self, *a, **k):
        made.update(args=a, kwargs=k)
        init(self, *a, **k)

    def wrapped(self, d, audio_extensions=None):
        exts = audio_extensions or [".wav", ".mp3", ".flac", ".ogg"]       # dieselbe Dateiliste wie process_directory
        files = sorted({str(f) for e in exts for f in [*Path(d).rglob(f"*{e}"), *Path(d).rglob(f"*{e.upper()}")]})
        with ProcessPoolExecutor(int(os.environ.get("ARIA_BIRDNET_WORKERS", 3)), get_context("spawn"), _init, (made["args"], made["kwargs"])) as pool:
            futures.update({f: pool.submit(_analyze, f) for f in files})
            return directory(self, d, audio_extensions)

    def lookup(self, path):
        dets = futures.pop(path).result()
        return None if dets is None else SimpleNamespace(detections=dets)

    E.BirdNETRuntime.__init__, E.ARIAInference.process_directory, E.BirdNETRuntime.analyze_file = capture, wrapped, lookup
    cli()


if __name__ == "__main__":
    main()
