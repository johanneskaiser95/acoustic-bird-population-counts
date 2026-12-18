"""The redirection per generator: arm A stays at WP-G-10, multibudget reuses WP-F-12's seeds 0-2 and clips (CPU)."""
import subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
CODE = """
import sys; sys.path.insert(0, %r)
import run, arms as AR
run.point('full_s0_g1')
assert AR.GENERATOR == 'full_s0_g1' and AR.SEEDS['flamingo']['C'] == list(range(10)) and AR.SEEDS['quelea']['C'] == [0, 1, 2]
assert AR.clips_dir('flamingo', 'A').parts[-4] == 'synthaug'
assert AR.model_dir('ibis', 'A', 1).parts[-3] == 'synthaug'
assert AR.clips_dir('flamingo', 'C').parts[-5:-2] == ('synthaug_gen', 'full_s0_g1', 'clips')
assert AR.pool_dir('ibis').parts[-4:-1] == ('synthaug_gen', 'full_s0_g1', 'pools')
assert run.seeds('flamingo', 'full_s0_g1') == list(range(10))
run.point('multibudget_s0_g1')
assert AR.model_dir('flamingo', 'C', 2).parts[-3] == 'synthaug_mb'
assert AR.model_dir('flamingo', 'C', 3).parts[-3:-1] == ('multibudget_s0_g1', 'models')
assert AR.clips_dir('flamingo', 'C').parts[-4] == 'synthaug_mb'
assert run.seeds('flamingo', 'multibudget_s0_g1') == list(range(3, 10)) and run.seeds('ibis', 'multibudget_s0_g1') == []
""" % str(HERE)


def test_paths():
    subprocess.run([sys.executable, "-c", CODE], check=True)
