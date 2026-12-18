"""The path redirection: arm A stays at WP-G-10, the new arms go to their own folder, nothing else moves (CPU)."""
import subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
CODE = """
import sys; sys.path.insert(0, %r)
import run, arms as AR
assert AR.clips_dir('flamingo', 'A').parts[-4] == 'synthaug'
assert AR.clips_dir('flamingo', 'B').parts[-4] == 'synthaug_mb'
assert AR.model_dir('ibis', 'A', 1).parts[-3] == 'synthaug'
assert AR.model_dir('ibis', 'C', 1).parts[-3] == 'synthaug_mb'
assert AR.labels('flamingo', 'A').parent.parts[-4] == 'synthaug'
assert AR.GENERATOR == 'multibudget_s0_g1'
import evaluate as E
assert E.WORK.parts[-2] == 'synthaug_mb' and E.DECISION.parent.parent.name == 'synthaug_mb'
""" % str(HERE)


def test_paths():
    subprocess.run([sys.executable, "-c", CODE], check=True)
