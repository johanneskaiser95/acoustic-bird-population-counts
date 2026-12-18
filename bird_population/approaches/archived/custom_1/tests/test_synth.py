import numpy as np, pytest
import config as C
import synth
from synth import Pool, aviary_set, encoder_batch

N = int(0.25 * C.SR)                                                                  # short windows keep it fast


@pytest.fixture
def pools(fake_data):
    return Pool.build("hadada", "train"), Pool.build("hadada", "val")


def spy(monkeypatch):
    drawn, used = [], []
    rc, ac = synth.random_channel, synth.apply_channel
    monkeypatch.setattr(synth, "random_channel", lambda rng: drawn.append(rc(rng)) or drawn[-1])
    monkeypatch.setattr(synth, "apply_channel", lambda x, ch, bg, rng: used.append(ch) or ac(x, ch, bg, rng))
    return drawn, used


def test_build_split_by_recording(pools):
    tr, va = pools
    assert tr.calls and va.calls
    assert not set(tr.calls) & set(va.calls)
    assert not {p for v in tr.calls.values() for p in v} & {p for v in va.calls.values() for p in v}
    assert all(len(v) >= C.MIN_CALLS_PER_IND for v in (*tr.calls.values(), *va.calls.values()))
    assert len(tr.backgrounds) == 8                                                   # target-species backgrounds dropped


def test_build_split_real_pools():
    """Same invariant on whatever pools exist on disk (skipped if none)."""
    tested = 0
    for sp, v in C.SPECIES.items():
        if not (C.DATA / v["pool"] / "snippets.csv").exists():
            continue
        tr, va = Pool.build(sp, "train"), Pool.build(sp, "val")
        assert not set(tr.calls) & set(va.calls), sp
        tested += 1
    if not tested:
        pytest.skip("no snippet pools on disk")


@pytest.mark.parametrize("n_ind,max_calls,seed", [(3, 64, 0), (10, 20, 1), (25, 30, 2), (200, 40, 3)])
def test_aviary_set(pools, monkeypatch, n_ind, max_calls, seed):
    drawn, used = spy(monkeypatch)
    wav, lab, heard = aviary_set(pools[0], n_ind, N, np.random.default_rng(seed), max_calls)
    assert heard == len(set(lab)) <= n_ind
    assert len(wav) == len(lab) <= max_calls and wav.shape[1] == N
    assert len(drawn) == 1 and len(used) == len(wav) and all(ch is drawn[0] for ch in used)


def test_encoder_batch(pools, monkeypatch):
    tr = pools[0]
    drawn, used = spy(monkeypatch)
    P, K = 8, 5                                                                       # K > calls of some recordings
    wav, y = encoder_batch(tr, list(tr.calls), P, K, N, np.random.default_rng(0))
    labels, counts = np.unique(y, return_counts=True)
    assert len(labels) == P and (counts == K).all() and wav.shape == (P * K, N)
    assert len(drawn) == P * K and len({id(c) for c in used}) == P * K               # a fresh channel per call


def test_trim_matches_real_windows(pools):
    """WP-205: trim_s zeroes everything but the call +-trim_s; None leaves the batch unchanged."""
    tr = pools[0]
    n = int(1.5 * C.SR)
    a, _ = encoder_batch(tr, list(tr.calls), 4, 2, n, np.random.default_rng(0))
    b, _ = encoder_batch(tr, list(tr.calls), 4, 2, n, np.random.default_rng(0), trim_s=0.1)
    assert a.shape == b.shape and (b[b != 0] == a[b != 0]).all()
    nz = (b != 0).sum(1) / C.SR
    assert (nz < 0.6 + 0.2 + 1e-3).all() and (nz > 0.2).all()                         # fake calls last 0.2-0.6 s
    w, _, _ = aviary_set(tr, 5, n, np.random.default_rng(1), 20, trim_s=0.1)
    assert ((w != 0).sum(1) / C.SR < 0.8 + 1e-3).all()
