"""CPU only (the GPU is shared), custom_1 on sys.path, and a tiny fake call pool so
the tests do not depend on the synthetic data that is still being built."""
import os, sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np, pandas as pd, pytest, soundfile as sf  # noqa: E402
import config as C  # noqa: E402


def write_tone(path: Path, f0: float, dur: float, rng) -> str:
    t = np.arange(int(dur * C.SR)) / C.SR
    x = 0.3 * np.sin(2 * np.pi * f0 * t) + 0.01 * rng.standard_normal(len(t))
    sf.write(path, x.astype(np.float32), C.SR)
    return str(path)


@pytest.fixture
def fake_data(tmp_path, monkeypatch):
    """data/synthetic_dev layout: 60 recordings (2-6 snippets each) + 10 backgrounds, 2 with the target."""
    rng = np.random.default_rng(0)
    sn = tmp_path / "synthetic_dev/snippets/hadada"; sn.mkdir(parents=True)
    bg = tmp_path / "synthetic_dev/background"; bg.mkdir(parents=True)
    rows = []
    for r in range(60):
        f0 = rng.uniform(4500, 9000)
        for i in range(r % 5 + 2):
            write_tone(sn / f"XC{r}_{i}.wav", f0, rng.uniform(0.2, 0.6), rng)
            rows.append(dict(path=f"snippets/hadada/XC{r}_{i}.wav", recording=f"XC{r}", duration=0.4))
    pd.DataFrame(rows).to_csv(sn / "snippets.csv", index=False)
    brows = []
    for i in range(10):
        sf.write(bg / f"b{i}.wav", (0.02 * rng.standard_normal(C.SR)).astype(np.float32), C.SR)
        brows.append(dict(path=f"background/b{i}.wav", aviary="dev_aviary_2", file=f"b{i}.wav",
                          species_present="hadada ibis;house sparrow" if i < 2 else "house sparrow"))
    pd.DataFrame(brows).to_csv(bg / "background.csv", index=False)
    monkeypatch.setattr(C, "DATA", tmp_path)
    return tmp_path
