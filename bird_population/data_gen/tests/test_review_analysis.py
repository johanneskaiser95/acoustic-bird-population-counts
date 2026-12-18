"""WP-F-10: the statistics of review_analysis.py on data with a known answer."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
from scipy.stats import false_discovery_control

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import review_analysis as R   # noqa: E402

P = [0.01, 0.04, 0.03, 0.005]


def test_holm_by_hand():
    # sorted .005 .01 .03 .04 x 4 3 2 1 = .02 .03 .06 .04, then monotone
    assert R.holm(P) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert R.holm([0.3, 0.9]) == pytest.approx([0.6, 0.9])
    assert R.holm([0.04]) == pytest.approx([0.04])
    assert R.holm([0.6, 0.7, 0.8]).max() == 1.0


def test_bh_by_hand_and_scipy():
    assert R.bh(P) == pytest.approx([0.02, 0.04, 0.04, 0.02])
    p = np.random.default_rng(0).random(32) ** 3
    assert R.bh(p) == pytest.approx(false_discovery_control(p, method="bh"))


def test_order_of_corrections():
    p = np.random.default_rng(1).random(32) ** 4
    assert (p <= R.bh(p) + 1e-12).all() and (R.bh(p) <= R.holm(p) + 1e-12).all()


def test_p_two_sided():
    assert R.p_two_sided(np.ones(999)) == pytest.approx(2 / 1000)
    assert R.p_two_sided(-np.ones(999)) == pytest.approx(2 / 1000)
    assert R.p_two_sided(np.zeros(999)) == 1.0
    assert R.p_two_sided(np.r_[np.ones(500), -np.ones(500)]) == pytest.approx(1.0, abs=0.01)


def test_weights_sum_to_one():
    rng = np.random.default_rng(0)
    assert R.seed_weights(3, 50, rng).sum(1) == pytest.approx(np.ones(50))
    w = R.call_weights(7, 50, rng)
    assert w.shape == (50, 7) and w.sum(1) == pytest.approx(np.ones(50))
    assert R.seed_weights(1, 5, rng) == pytest.approx(np.ones((5, 1)))


def test_constant_difference_has_no_width():
    M = np.random.default_rng(0).random((100, 3)); S = M + 0.2
    h, c = R.two_level(S, M, 500, np.random.default_rng(1), wm=np.full((500, 3), 1 / 3))
    assert c == pytest.approx(np.full(500, 0.2))


def test_equal_seeds_give_the_call_bootstrap():
    x = np.random.default_rng(0).random(200)[:, None].repeat(3, 1)
    y = np.random.default_rng(1).random(200)[:, None].repeat(3, 1)
    h, c = R.two_level(x, y, 500, np.random.default_rng(2))
    assert h == pytest.approx(c)


def test_spread_between_seeds_reaches_only_the_two_level_interval():
    S = np.tile([0.1, 0.2, 0.3], (200, 1)); M = np.zeros((200, 3))
    h, c = R.two_level(S, M, 4000, np.random.default_rng(0))
    assert c == pytest.approx(np.full(4000, 0.2))
    assert h.min() == pytest.approx(0.1) and h.max() == pytest.approx(0.3)
    assert h.mean() == pytest.approx(0.2, abs=0.005)
    assert np.std(h) == pytest.approx(np.std([0.1, 0.2, 0.3]) / np.sqrt(3), abs=0.003)     # SE of a mean of 3 draws


def test_coverage_with_known_delta():
    hit, n = 0, 200
    for k in range(n):
        rng = np.random.default_rng(k)
        M = rng.normal(0, 1, (150, 1)); S = M + 0.3 + rng.normal(0, 1, (150, 1))
        _, c = R.two_level(S, M, 500, rng)
        hit += np.quantile(c, 0.025) <= 0.3 <= np.quantile(c, 0.975)
    assert 0.88 <= hit / n <= 0.99


def frame(p_multi=0.3, p_single=0.6, n=300, g="g2") -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = [dict(detector="aria", cond="aviary", source="xc", species=sp, name=f"{sp}{i}", version=f"{arm}_s{s}_{g}",
                 det=float(rng.random() < p))
            for sp in ("a", "b") for arm, p in (("multi", p_multi), ("full", p_single)) for s in (0, 1, 2) for i in range(n)]
    return R.parsed(pd.DataFrame(rows))


def test_hier_table_verdicts_and_mean_row():
    t = R.hier_table(frame(), ["det"], 1000).set_index("species")
    assert list(t.index) == ["a", "b", R.MEAN]
    assert (t.verdict_call == "besser").all() and (t.verdict_hier == "besser").all()
    assert t.delta["a"] == pytest.approx(0.3, abs=0.05)
    assert t.delta[R.MEAN] == pytest.approx((t.delta["a"] + t.delta["b"]) / 2)
    assert (t.seeds_multi == 3).all() and (t.n[R.MEAN] == 600)
    t = R.hier_table(frame(0.6, 0.3), ["det"], 1000)
    assert (t.verdict_hier == "schlechter").all()


def test_hier_agrees_with_compare():
    import compare as K
    d = frame()
    a = d[d.species == "a"]
    want = K.seed_mean(a, "full", "det").mean() - K.seed_mean(a, "multi", "det").mean()
    t = R.hier_table(d, ["det"], 200).set_index("species")
    assert t.delta["a"] == pytest.approx(want)


def test_parsed_keeps_learned_versions():
    d = R.parsed(pd.DataFrame(dict(version=["real", "t2a_a", "copy+vocos", "multi_s1_g2", "full_s2_g1+vocos"])))
    assert d.version.tolist() == ["multi_s1_g2", "full_s2_g1+vocos"]
    assert d.vocoder.tolist() == ["gl", "vocos"] and d.seed.tolist() == [1, 2] and d.g.tolist() == ["g2", "g1"]


def test_multiplicity_table():
    r = pd.DataFrame(dict(species=["a", "b", "c", "d", R.MEAN], value="det", g="g2", vocoder="gl", arm="full", cond="aviary", source="xc",
                          p_call=[*P, 1e-9], p_hier=[*P, 1e-9], delta=[-0.1, 0.1, -0.1, 0.1, 0.0]))
    m = R.multiplicity_table(r).set_index("species")
    assert R.MEAN not in m.index and (m.m == 4).all()                # the mean over species is no test of the family
    assert m.p_holm_call.tolist() == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert m.v_holm_call.tolist() == ["schlechter", "gleich", "gleich", "besser"]
    assert m.v_bh_hier.tolist() == ["schlechter", "besser", "schlechter", "besser"]


def test_seed_table():
    rows = [dict(detector="aria", cond="aviary", source="xc", species=sp, version=f"{arm}_s{s}_g2", measure="det_rate", value=v + v2 + s * 0.01)
            for sp, v in (("a", 0.5), ("b", 0.7)) for arm, v2 in (("multi", 0.0), ("full", 0.1)) for s in (0, 1, 2)]
    t = R.seed_table(R.parsed(pd.DataFrame(rows)))
    assert set(t.species) == {"a", "b", R.MEAN} and (t.seeds == 3).all() and t.same_sign.all()
    assert t.delta_s0.to_numpy() == pytest.approx(np.full(3, 0.1)) and t.delta_mean.to_numpy() == pytest.approx(np.full(3, 0.1))


def test_steps_to_target():
    lg = pd.DataFrame(dict(step=[1000, 2000, 3000], val_a=[0.3, 0.2, 0.1]))
    assert R.steps_to_target(lg, "val_a", 0.2) == 2000
    assert R.steps_to_target(lg, "val_a", 0.25) == 2000
    assert np.isnan(R.steps_to_target(lg, "val_a", 0.05))


def test_steps_table_and_budget():
    log = lambda vals: pd.DataFrame(dict(step=1000 * np.arange(1, len(vals) + 1), val=vals, val_a=vals, s=np.arange(1, len(vals) + 1) * 3600.0))
    runs = {("multi", None, 0): log([0.5, 0.2]), ("full", "a", 0): log([0.6, 0.3, 0.201, 0.19]), ("match", "a", 0): log([0.4])}
    t = R.steps_table(runs, dict(a=100)).set_index(["arm", "tol"])
    assert t.steps_reach["full", 0.0] == 4000 and t.steps_reach["full", 0.01] == 3000
    assert np.isnan(t.steps_reach["match", 0.0])                     # never reached: censored
    assert t.ratio_reach["full", 0.0] == 4 and t.steps_match["full", 0.0] == 1000 and t.ratio_best["full", 0.0] == 4
    b = R.budget_table(runs).set_index("arm")
    assert b.steps["full"] == 4000 and b.hours["multi"] == 2


def test_mmd_by_hand():
    a, b = np.array([[0.0], [1.0]]), np.array([[0.0], [2.0]])
    s = 1.0
    k = lambda x, y: np.exp(-(x - y) ** 2 / 2)
    want = 2 * k(0, 1) / 2 + 2 * k(0, 2) / 2 - 2 * (k(0, 0) + k(0, 2) + k(1, 0) + k(1, 2)) / 4
    assert R.mmd2u(R.rbf(a, a, s), R.rbf(b, b, s), R.rbf(a, b, s)) == pytest.approx(want)


def test_kad_unbiased_and_sensitive():
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(20):
        x, y = rng.normal(0, 1, (60, 8)), rng.normal(0, 1, (60, 8))
        v, _ = R.kad_one(x, y, R.median_sigma(x), R.block_ids(60))
        vals.append(v)
    se = np.std(vals) / np.sqrt(len(vals))
    assert abs(np.mean(vals)) < 3 * se                                # no bias at small n: the reason for KAD (FD would be > 0)
    x, y = rng.normal(0, 1, (60, 8)), rng.normal(1, 1, (60, 8))
    v, jk = R.kad_one(x, y, R.median_sigma(x), R.block_ids(60))
    assert v > 3 * R.jackknife_se(jk) > 0 and v > max(np.abs(vals))


def test_jackknife_of_a_mean():
    x = np.random.default_rng(0).normal(0, 1, 20)
    loo = (x.sum() - x) / 19
    assert R.jackknife_se(loo) == pytest.approx(x.std(ddof=1) / np.sqrt(20))


def test_covered_calls_match_prdc():
    from quality import prdc_one, unit
    rng = np.random.default_rng(0)
    real, fake = unit(rng.normal(0, 1, (80, 16))), unit(rng.normal(0.2, 1, (70, 16)))
    rec, cov = R.covered_calls(real, fake, 5)
    p = prdc_one(real, fake, 5)
    assert rec.mean() == pytest.approx(p["recall"]) and cov.mean() == pytest.approx(p["coverage"])


def test_recall_tables_known_answer():
    d = pd.DataFrame([dict(space="perch", version=f"{arm}_s{s}_g2", species="a", source="xc", name=f"a{i}", call_type=t,
                           recall=float(rec), coverage=float(rec))
                      for arm, rare in (("multi", False), ("full", True)) for s in (0, 1, 2)
                      for i, t in enumerate([0] * 90 + [1] * 10) for rec in [t == 0 or rare]])
    r, s = R.recall_tables(d, 200)
    q = r.set_index(["arm", "call_type"])
    assert q.recall["multi", 1] == 0 and q.recall["full", 1] == 1 and q.recall["full", 0] == 1
    assert q.n["full", 1] == 10 and q.share["full", 1] == pytest.approx(0.1)
    assert q.delta_recall["full", 1] == 1 and q.verdict_recall["full", 1] == "besser"
    assert q.verdict_recall["full", 0] == "gleich"
    s = s.set_index(["arm", "types"]).recall
    assert s["multi", "common"] == pytest.approx(0.9) and s["full", "common"] == 1     # share 0.1 is not rare (< 0.1)


def test_top1_tables():
    labels = pd.DataFrame(dict(detector="perch", cond="clean", version="t2a_a", species="hadada", source="xc",
                               top1=["Bostrychia hagedash"] * 2 + ["Passer domesticus"] * 5 + ["Parus major"] * 3))
    c, s = R.top1_tables(labels)
    x = s.iloc[0]
    assert x.share_target == pytest.approx(0.2) and x.target_rank == 3 and not x.target_most_frequent
    assert x.top_label == "Passer domesticus" and x.top_share == pytest.approx(0.5) and x.labels == 3
    assert x.share_any_of_8 == pytest.approx(0.7) and x.share_none == 0
    want = -(0.2 * np.log2(0.2) + 0.5 * np.log2(0.5) + 0.3 * np.log2(0.3))
    assert x.entropy_bits == pytest.approx(want)
    assert c["count"].sum() == 10


def test_top1_birdnet_label_and_no_detection():
    labels = pd.DataFrame(dict(detector=["birdnet"] * 2 + ["aria"] * 2, cond="clean", version="t2a_a", species="hadada", source="xc",
                               top1=["Bostrychia hagedash_Hadada Ibis", "Parus major_Great Tit", "", "Hadada Ibis"]))
    _, s = R.top1_tables(labels)
    s = s.set_index("detector")
    assert s.share_target["birdnet"] == pytest.approx(0.5)
    assert s.share_none["aria"] == pytest.approx(0.5) and s.share_target["aria"] == pytest.approx(0.5)


def test_top1_tie_counts_as_most_frequent_and_no_output_is_no_label():
    labels = pd.DataFrame(dict(detector="aria", cond="clean", version="t2a_a", species="hadada", source="xc",
                               top1=[""] * 6 + ["Hadada Ibis"] * 2 + ["Great Tit"] * 2))
    x = R.top1_tables(labels)[1].iloc[0]
    assert x.target_most_frequent and x.top_labels_tied == 2 and x.target_rank == 1
    assert x.top_share == pytest.approx(0.2) and x.labels == 2 and x.share_none == pytest.approx(0.6)
