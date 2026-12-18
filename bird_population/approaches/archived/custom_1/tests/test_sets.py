"""WP-401/402/406 and WP-002: fixed sets rebuild bit for bit from JSON, calls are never duplicated,
perturbations change what they claim to change, the cache keeps one channel per set."""
import json
import numpy as np, pytest
import config as C
import sets as S
from cache import Cache, N_CH, NT
from synth import Pool, aviary_set, draw_calls

N = int(0.5 * C.SR)


@pytest.fixture
def val(fake_data):
    return Pool.build("hadada", "val", merge_sessions=True)


def test_no_duplicate_calls(fake_data):
    tr = Pool.build("hadada", "train")
    for seed in range(20):
        items = draw_calls(tr, 8, np.random.default_rng(seed), med=20)                 # med >> available snippets
        paths = [p for _, p in items]
        assert len(paths) == len(set(paths))
        for i in {i for i, _ in items}:
            assert sum(j == i for j, _ in items) <= len(tr.calls[i])
    _, lab, heard = aviary_set(tr, 5, N, np.random.default_rng(0), 64)
    assert heard == len(set(lab)) == 5


def test_sets_rebuild_from_json(val, tmp_path):
    sets = [dict(id=f"t_{n}", **S.compose(val, n, np.random.default_rng([1, n]))) for n in (1, 3, 6)]
    S.write(tmp_path / "s.json", "hadada", "val", sets)
    back = json.load(open(tmp_path / "s.json"))["sets"]
    assert back == json.loads(json.dumps(sets))
    for a, b in zip(sets, back):
        wa, wb = S.render(a, N, 0.1), S.render(b, N, 0.1)
        assert wa.shape == (len(a["items"]), N) and np.array_equal(wa, wb)
        assert a["n_true"] == len({it["ind"] for it in a["items"]}) == min(a["n_ind"], len(val.calls))
    assert not np.array_equal(S.render(sets[2], N, None), S.render(sets[2], N, 0.1))  # trim is part of the render


def test_perturbations(val):
    s = dict(id="t", **S.compose(val, 5, np.random.default_rng(3), med=5))
    m = len(s["items"])
    w = S.perturb(s, val, "none", 0.0, "wp203")
    kinds = [it["kind"] for it in w["items"]]
    assert w["n_true"] == s["n_true"] and kinds.count("call") + kinds.count("overlap") == m
    assert abs(kinds.count("nontarget") - S.NONTARGET_PER_CALL * m) <= 1
    for it in w["items"]:
        if it["kind"] == "overlap":
            assert it["partner"] != it["path"]
    f = S.perturb(s, val, "flock", 1.0, "none")                                       # every label gets a 2nd voice
    assert f["n_true"] == s["n_true"] and len({it["voice"] for it in f["items"]}) > s["n_true"]
    d = S.perturb(s, val, "duplicate", 1.0, "none")
    assert d["n_true"] > s["n_true"] and len({it["voice"] for it in d["items"]}) == s["n_true"]
    assert S.perturb(s, val, "none", 0.0, "wp203") == w                                # deterministic
    assert S.render(w, N, 0.1).shape[0] == len(w["items"])
    assert S.parse(S.cond_key("test", "flock", 0.3, "wp203")) == ("test", "flock", 0.3, "wp203")


def test_cache_one_channel(tmp_path):
    rng = np.random.default_rng(0)
    n, ind = 40, np.repeat([f"r{i}" for i in range(10)], 4)
    emb = rng.standard_normal((n, N_CH, C.EMB_DIM)).astype(np.float16)
    np.savez(tmp_path / "emb_cache.npz", emb=emb, overlap=emb + np.float16(1), nontarget=np.full((N_CH, NT, C.EMB_DIM), 7, np.float16),
             channel_id=np.tile(np.arange(N_CH), (n, 1)), individual=ind, path=np.array([f"p{j}" for j in range(n)]),
             split=np.array(["train"] * n), trim_s=0.1)
    c = Cache(tmp_path)
    for seed in range(5):
        e, heard = c.aviary_set("train", 4, np.random.default_rng(seed), ch=seed)
        assert heard == 4 and np.isin(e, emb[:, seed].astype(np.float32)).all(1).all()
        e, _ = c.aviary_set("train", 4, np.random.default_rng(seed), contam=True, ch=seed)
        assert (e == 7).all(1).any() and len(e) > heard
