"""seeds.py: the generators of seeds 1 and 2 get their own folders, all counter seeds, nothing from WP-F-12 (CPU)."""
import subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
CODE = """
import sys; sys.path.insert(0, %r)
import seeds, run, arms as AR
assert len(seeds.NEW) == 8 and 'multibudget_s2_g1' in seeds.NEW
run.point('multibudget_s1_g1')
assert AR.model_dir('flamingo', 'C', 0).parts[-3:-1] == ('multibudget_s1_g1', 'models')
assert AR.clips_dir('quelea', 'C').parts[-5:-2] == ('synthaug_gen', 'multibudget_s1_g1', 'clips')
assert AR.clips_dir('quelea', 'A').parts[-4] == 'synthaug'
assert run.seeds('flamingo', 'multibudget_s1_g1') == list(range(10)) and run.seeds('ibis', 'multibudget_s1_g1') == [0, 1, 2]
""" % str(HERE)


def test_paths():
    subprocess.run([sys.executable, "-c", CODE], check=True)
