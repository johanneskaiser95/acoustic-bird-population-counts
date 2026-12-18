import numpy as np, pytest, soundfile as sf
from scipy.signal import resample_poly
import config as C
import cluster
from count import events, isolated_calls

BANDS = {sp: v["bands"][0] for sp, v in C.SPECIES.items()}


def bursts(starts, band, amp, seed=0, dur=0.3, noise_db=-30):
    rng = np.random.default_rng(seed)
    n = int(2.75 * C.SR)
    t = np.arange(int(dur * C.SR)) / C.SR
    x = np.zeros(n)
    for s in starts:
        x[int(s * C.SR):int(s * C.SR) + len(t)] = amp * np.sin(2 * np.pi * np.mean(band) * t)
    return (x + rng.standard_normal(n) * amp * np.sqrt(0.5 * 10 ** (noise_db / 10))).astype(np.float32)


@pytest.mark.parametrize("amp", [0.5, 0.005])                                         # level must not matter
@pytest.mark.parametrize("sp", list(BANDS))
def test_three_bursts(sp, amp):
    for seed in range(5):
        ev = events(bursts([0.3, 1.1, 1.9], BANDS[sp], amp, seed), BANDS[sp], 3.0)
        assert len(ev) == 3, (seed, ev)
        for (s, t), c in zip(ev, [0.45, 1.25, 2.05]):
            assert s <= c * C.SR <= t


@pytest.mark.parametrize("amp", [0.5, 0.005])
@pytest.mark.parametrize("sp", list(BANDS))
def test_gap_50ms_merges(sp, amp):
    for seed in range(5):
        assert len(events(bursts([1.0, 1.35], BANDS[sp], amp, seed), BANDS[sp], 3.0)) == 1


def test_isolated_calls(tmp_path):
    x = bursts([0.3, 1.1, 1.9], BANDS["flamingo"], 0.3)
    y = resample_poly(x, 48_000, C.SR).astype(np.float32)
    sf.write(tmp_path / "a.wav", np.stack([y, y], 1), 48_000)
    win = int(0.6 * C.SR)
    got = isolated_calls(tmp_path / "a.wav", BANDS["flamingo"], win, 3.0, None)
    assert len(got) == 3 and all(len(g) == win for g in got)
    assert len(isolated_calls(tmp_path / "a.wav", BANDS["flamingo"], int(1.5 * C.SR), 3.0, None)) == 0  # windows overlap
    (tmp_path / "bad.wav").write_bytes(b"RIFF\0\0")                                   # eval_4 has such a file
    assert isolated_calls(tmp_path / "bad.wav", BANDS["flamingo"], win, 3.0, None) == []


def test_isolated_calls_trimmed(tmp_path):
    """WP-203: isolation judged on the event +-pad_s, window zero-padded to win."""
    x = bursts([0.3, 1.1, 1.9], BANDS["flamingo"], 0.3)
    y = resample_poly(x, 48_000, C.SR).astype(np.float32)
    sf.write(tmp_path / "a.wav", np.stack([y, y], 1), 48_000)
    win = int(1.5 * C.SR)
    got = isolated_calls(tmp_path / "a.wav", BANDS["flamingo"], win, 3.0, None, pad_s=0.1)
    assert len(got) == 3 and all(len(g) == win for g in got)                           # 0.5 s gaps suffice now
    assert all(not g[:int(0.4 * C.SR)].any() and not g[-int(0.4 * C.SR):].any() for g in got)


def test_cluster_methods_on_separated_voices():
    rng = np.random.default_rng(0)
    centres = np.linalg.qr(rng.standard_normal((C.EMB_DIM, 5)))[0].T                  # 5 orthogonal voices
    e = np.repeat(centres, 8, 0) + 0.02 * rng.standard_normal((40, C.EMB_DIM))
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    assert cluster.agglomerative(e, 0.5) == 5
    assert cluster.hdbscan(e, 3) == 5
    assert cluster.eigengap(e, 0.1) == 5
