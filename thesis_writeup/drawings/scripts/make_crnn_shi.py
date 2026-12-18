#!/usr/bin/env python3
"""Figure fig:crnn: Fig. 1 of Shi et al. (CRNN), cut as vector graphic from the paper, caption without "Figure 1.".

Source: bird_sound_analysis/writings/literature/deep_learning/shi2015_crnn_scene_text.pdf (arXiv 1507.05717v1), page 2.
Box in PDF points (left bottom right top), read off with `pdftotext -bbox`.

    python make_crnn_shi.py   -> ../images/crnn_shi2017.pdf
"""
from __future__ import annotations
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path.home() / "projects/bird_sound_analysis/writings/literature/deep_learning/shi2015_crnn_scene_text.pdf"
OUT = HERE.parent / "images" / "crnn_shi2017.pdf"
PAGE, BBOX = 2, "310 397 542 658"

with tempfile.TemporaryDirectory() as tmp:
    page = Path(tmp) / "page.pdf"
    subprocess.run(["pdfseparate", "-f", str(PAGE), "-l", str(PAGE), str(SRC), str(page)], check=True)
    subprocess.run(["pdfcrop", "--bbox", BBOX, str(page), str(OUT)], check=True, stdout=subprocess.DEVNULL)
print(OUT)
