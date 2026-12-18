#!/usr/bin/env python3
"""Re-apply the two RTX-5090 (sm_120) GPU fixes to the installed
``aria_inference`` package.

A clean ``pip install aria-inference`` ships the unpatched package, where:

  1. birdnetlib loads tflite-runtime before TensorFlow initialises the GPU,
     leaving ``tf.config.list_physical_devices("GPU")`` empty for the rest
     of the process — PERCH then silently falls back to its CPU build
     (~25× slower).
  2. ``load_model_by_name("perch_v2")`` auto-detects the device too early
     under aria-inference's import order and picks the CPU variant even
     when a GPU is present.

This script patches both, idempotently. Safe to run repeatedly.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def find_aria_package() -> Path:
    spec = importlib.util.find_spec("aria_inference")
    if spec is None or not spec.submodule_search_locations:
        sys.exit("ERROR: aria_inference is not installed in this environment.")
    return Path(list(spec.submodule_search_locations)[0])


TF_BLOCK = '''
# Eager TF import + GPU device query MUST happen before birdnetlib loads
# tflite-runtime later in the chain; otherwise tf.config.list_physical_devices
# stays empty for the rest of the process and PERCH falls back to its CPU
# build (~25x slower).
try:
    import tensorflow as _tf
    _tf.config.list_physical_devices("GPU")
except Exception:
    pass
'''

GPU_PRESET_BLOCK = '''        import tensorflow as tf
        gpu_available = bool(tf.config.list_physical_devices("GPU"))
        preset = "perch_v2_gpu" if gpu_available else "perch_v2_cpu"
        print(f"[ARIA] Loading PERCH v2 model ({preset}) ...")
        self.model = model_configs.load_model_by_name(preset)'''


def patch_init(pkg: Path) -> str:
    f = pkg / "__init__.py"
    text = f.read_text()
    if "Eager TF import" in text:
        return "patch 1 (__init__.py): already applied"
    anchor = "from .ensemble import run_full_inference"
    if anchor not in text:
        return "patch 1 (__init__.py): WARNING anchor not found, skipped"
    text = text.replace(anchor, TF_BLOCK + "\n" + anchor, 1)
    f.write_text(text)
    return "patch 1 (__init__.py): applied"


def patch_perch(pkg: Path) -> str:
    f = pkg / "perch_runtime.py"
    text = f.read_text()
    if "perch_v2_gpu" in text:
        return "patch 2 (perch_runtime.py): already applied"
    # Replace the simple load call with the GPU-forcing block.
    import re
    pattern = re.compile(
        r'^[ \t]*self\.model\s*=\s*model_configs\.load_model_by_name\(\s*["\']perch_v2["\']\s*\)[ \t]*$',
        re.MULTILINE,
    )
    if not pattern.search(text):
        return "patch 2 (perch_runtime.py): WARNING anchor not found, skipped"
    text = pattern.sub(GPU_PRESET_BLOCK, text, count=1)
    f.write_text(text)
    return "patch 2 (perch_runtime.py): applied"


def main() -> None:
    pkg = find_aria_package()
    print(f"aria_inference package: {pkg}")
    print(" ", patch_init(pkg))
    print(" ", patch_perch(pkg))


if __name__ == "__main__":
    main()
