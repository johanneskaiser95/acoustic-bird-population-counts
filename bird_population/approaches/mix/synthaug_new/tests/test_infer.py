"""infer.py's loader and loop reproduce the stored per-clip counts of the reference counters (GPU). Only at the
original batch of 256: the CRNN's output moves by up to 0.013 calls with the batch size (cuDNN kernel choice)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, pytest, torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arms as AR, infer as I  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA_VISIBLE_DEVICES=0")


@pytest.mark.parametrize("sp,av", [("flamingo", "dev_aviary_2"), ("ibis", "eval_aviary_6")])
def test_counts_match_reference(sp, av):
    m = AR.APPR / "new_approach/models" / f"{sp}_seed0"
    got = I.run({"s0": m / "best.pt"}, av, batch=256, limit=256, workers=4)["s0"]
    ref = pd.read_csv(m / f"clips_{av}.csv").set_index("file")["count"]
    assert len(got) == 256
    assert np.allclose(got["count"].to_numpy(), ref[got.file].to_numpy(), atol=1e-4)
