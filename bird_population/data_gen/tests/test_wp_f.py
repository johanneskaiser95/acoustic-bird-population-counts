"""WP-F series: the new options change nothing for the old paths and do what they claim (CPU)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd, pytest, torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare as K, config as C, generate as G, model as M, train as T, vocoder_compare as VC   # noqa: E402

CH = dict(ch=(16, 16, 16, 16), emb=32)
SHAPE = (1, 32, 32)


def conds(net, sid=2):
    sp = torch.tensor([sid, sid]); ct = sp * C.N_TYPES + torch.tensor([1, 3])
    return sp, ct, torch.tensor([120., 60.]), torch.tensor([[0.3, -0.2], [-1.0, 0.5]])


def test_version_names():
    assert G.parse("multi_s0_g2") == ("multi", 0, 2.0, None)
    assert G.parse("multi_s2_g1.5") == ("multi", 2, 1.5, None)
    assert G.parse("multisep_s1_g2a4") == ("multisep", 1, 2.0, 4.0)
    assert G.parse("fulln100_s0_g1") == ("fulln100", 0, 1.0, None)


def test_cond_without_attr_dropout_is_the_old_one():
    torch.manual_seed(0)
    net = M.UNet(8, **CH)
    sp, ct, dur, v = conds(net)
    no = torch.zeros(2, dtype=torch.bool)
    assert torch.equal(net.cond(sp, ct, dur, v, no), net.cond(sp, ct, dur, v, no, no))
    assert torch.equal(net.cond(sp, ct, dur, v, ~no), net.cond(sp, ct, dur, v, ~no, no))
    assert torch.equal(net.cond(sp, ct, dur, v, ~no), net.cond(sp, ct, dur, v, no | True, ~no))
    keep_sp = net.cond(sp, ct, dur, v, no, ~no)
    assert not torch.equal(keep_sp, net.cond(sp, ct, dur, v, ~no))          # the species stays
    assert torch.equal(keep_sp, net.cond(sp, ct + 1, dur + 5, v + 1, no, ~no))   # the attributes do not


def test_two_scales_reduce_to_one_at_equal_guidance():
    torch.manual_seed(0)
    net = M.UNet(8, **CH).eval()
    sp, ct, dur, v = conds(net)
    no = torch.zeros(2, dtype=torch.bool)
    c, u, s = net.cond(sp, ct, dur, v, no), net.cond(sp, ct, dur, v, ~no), net.cond(sp, ct, dur, v, no, ~no)
    one = M.sample(net, c, u, steps=2, guidance=3.0, seed=1, shape=SHAPE)
    two = M.sample(net, c, u, steps=2, guidance=3.0, seed=1, shape=SHAPE, c_species=s, g_attr=3.0)
    assert torch.allclose(one, two, atol=1e-5)
    assert not torch.allclose(one, M.sample(net, c, u, steps=2, guidance=3.0, seed=1, shape=SHAPE, c_species=s, g_attr=1.0), atol=1e-3)


def test_narrow_keeps_the_species_output():
    torch.manual_seed(0)
    big = M.UNet(8, **CH).eval()
    one = M.UNet(1, **CH).eval()
    one.load_state_dict(M.narrow(big.state_dict(), 2))
    sp, ct, dur, v = conds(big)
    x, t = torch.randn(2, *SHAPE), torch.tensor([0.2, 0.7])
    no = torch.zeros(2, dtype=torch.bool)
    with torch.no_grad():
        for drop in (no, ~no):
            a = big(x, t, big.cond(sp, ct, dur, v, drop))
            b = one(x, t, one.cond(sp * 0, ct - 2 * C.N_TYPES, dur, v, drop))
            assert torch.equal(a, b)


def test_thin_nested_shared_and_seeded():
    d = T.table()
    a, b = T.thin(d, ["flamingo"], 100, 0), T.thin(d, ["flamingo"], 300, 0)
    tr = lambda x, s="flamingo": set(x.index[(x.species == s) & (x.split == "train")])
    assert len(tr(a)) == 100 and tr(a) < tr(b)
    assert tr(T.thin(d, list(C.THIN), 100, 0)) == tr(a)                     # multi and full at one seed see one subset
    assert tr(T.thin(d, ["flamingo"], 100, 1)) != tr(a)
    assert (a[a.split == "val"].index == d[d.split == "val"].index).all()
    assert tr(a, "quelea") == tr(d, "quelea")
    assert (T.table().loc[a.index].voice_f == a.voice_f).all()               # labels still index waves.npy


def calls(rows: dict, n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame([dict(version=f"{arm}_s{s}_{g}", name=f"c{i}", det=float(rng.random() < p), species="hadada")
                         for (arm, g), p in rows.items() for s in C.SEEDS for i in range(n)])


def test_pair_rule_any_arm_any_guidance():
    d = calls({("multilong", "g1.5"): 0.6, ("multi", "g1.5"): 0.3, ("full", "g2a1"): 0.3})
    r = K.pair_deltas(d, ["species"], ["det"], "multilong", "g1.5", "multi", "g1.5").iloc[0]
    assert r.verdict == "besser" and abs(r.delta - 0.3) < 0.06 and r.seeds_a == 3
    assert K.pair_deltas(d, ["species"], ["det"], "full", "g2a1", "multilong", "g1.5").iloc[0].verdict == "schlechter"


def test_pair_rule_equals_old_rule():
    d = calls({("multi", "g2"): 0.3, ("match", "g2"): 0.6, ("full", "g2"): 0.3})
    old = K.deltas(d, ["species"], ["det"]).set_index("arm").loc["match"]
    new = K.pair_deltas(d, ["species"], ["det"], "match", "g2", "multi", "g2").iloc[0]
    assert (old.delta, old.verdict) == (new.delta, new.verdict)


def test_best_g_takes_each_arms_own_best():
    d = calls({("a", "g1"): 0.2, ("a", "g2"): 0.7, ("b", "g1"): 0.3, ("b", "g2"): 0.1}).assign(detector="aria", cond="aviary", source="xc")
    r = K.best_g(d, "a", "b", ["g1", "g2"]).set_index("species")
    assert (r.loc["hadada", "ga"], r.loc["hadada", "gb"]) == ("g2", "g1") and r.loc["hadada", "verdict"] == "besser"
    assert r.loc["all", "ga"] == "g2" and r.loc["all", "delta"] == pytest.approx(r.loc["hadada", "delta"])


def test_as_vocoder_keeps_vocos_and_vocos2_apart():
    d = pd.DataFrame(dict(version=["multi_s0_g2", "multi_s0_g2+vocos", "multi_s0_g2+vocos2", "copy+vocos2"]))
    assert list(VC.as_vocoder(d, "vocos").version) == ["multi_s0_g2"]
    assert list(VC.as_vocoder(d, "vocos2").version) == ["multi_s0_g2", "copy_gl"]
    assert list(VC.as_vocoder(d, "gl64").version) == ["multi_s0_g2"]


def test_aria_errors_counts_failed_clips(tmp_path):
    import detect as D
    log = tmp_path / "a.log"
    log.write_text("  [1/3] a.wav   ERROR: CUDA error\n  [2/3] b.wav  3 detections\n  [3/3] c.wav   ERROR: CUDA error\n")
    assert D.aria_errors(log) == 2
    assert D.aria_errors(tmp_path / "missing.log") == 0
