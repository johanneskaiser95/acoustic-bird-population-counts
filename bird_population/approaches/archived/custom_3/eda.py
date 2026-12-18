#!/usr/bin/env python3
"""Does log N vs log feature allow one slope across species? (WP-C3-03)

    ./eda.py   -> results/slopes.csv, results/eda_scatter.pdf, results/eda_false_detections.pdf,
                  results/false_detections.csv, results/day_repeatability.csv

Only species that occur in >= 2 dev aviaries at different N (flamingo, quelea, hadada,
hoopoe) carry a within-species slope; the ten dev_5/dev_6 twin species (same N, other
recording) carry pure noise and pull the slope towards 0. Everything else identifies its
intercept only, so the fixed-effects fit (species intercepts) is the within-species answer and
the pooled fit (one intercept per group) mixes in the between-species relation that partial
pooling would borrow. The false-detection floor of a label is its rate in the dev aviaries
where the species is not in the inventory.
"""
from __future__ import annotations
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import features as F

RES = F.HERE / "results"
MULTI = {"Greater flamingo": "#2a78d6", "Red-billed quelea": "#eb6834", "Hadada ibis": "#1baf7a",
         "Eurasian hoopoe": "#eda100"}
TWIN, OTHER, INK, MUTED = "#4a3aa7", "#b5b3ad", "#0b0b0b", "#898781"


def ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, int]:
    """-> coef, se, residual SD (df-corrected), df"""
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    rank = np.linalg.matrix_rank(X)
    df = len(y) - rank
    s2 = r @ r / df if df > 0 else np.nan
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(X.T @ X)))
    return b, se, float(np.sqrt(s2)), df


def design(a: pd.DataFrame, x: np.ndarray, fe: bool, group_slopes: bool) -> tuple[np.ndarray, list[str]]:
    cols, names = [], []
    if fe:
        for s in sorted(a.species.unique()):
            cols.append((a.species == s).to_numpy(float)); names.append(f"a[{s}]")
    else:
        for g in ("chorus", "sparse"):
            cols.append((a.group == g).to_numpy(float)); names.append(f"mu[{g}]")
    if group_slopes:
        for g in ("chorus", "sparse"):
            cols.append(x * (a.group == g).to_numpy(float)); names.append(f"beta[{g}]")
    else:
        cols.append(x); names.append("beta")
    return np.column_stack(cols), names


def slopes(a: pd.DataFrame) -> pd.DataFrame:
    y = np.log(a["count"].to_numpy(float))
    rows = []
    for feat in F.FEATS:
        x = F.logf(a, feat)
        for fit, fe, gs in (("fe_common", True, False), ("fe_group", True, True), ("pooled_group", False, True)):
            X, names = design(a, x, fe, gs)
            b, se, s, df = ols(X, y)
            for n, bb, ss in zip(names, b, se):
                if n.startswith("beta"):
                    rows.append(dict(feature=feat, fit=fit, term=n, slope=bb, se=ss, s_resid=s, df=df, n=len(y)))
        # calibration direction: log f = a_s + b log N; sigma_f / b = implied SD of log N from one aviary
        X, names = design(a, y, True, False)
        b, se, s, df = ols(X, x)
        rows.append(dict(feature=feat, fit="inverse_fe", term="b", slope=b[-1], se=se[-1], s_resid=s, df=df, n=len(y),
                         implied_sd_logN=s / b[-1] if b[-1] > 0 else np.nan))
        for sp in MULTI:
            g = a[a.species == sp]
            if g["count"].nunique() >= 2:
                xs, ys = F.logf(g, feat), np.log(g["count"].to_numpy(float))
                bb, ss, s, df = ols(np.column_stack([np.ones(len(g)), xs]), ys)
                rows.append(dict(feature=feat, fit=f"species:{sp}", term="beta", slope=bb[1], se=ss[1] if df > 0 else np.nan,
                                 s_resid=s, df=df, n=len(g)))
    return pd.DataFrame(rows)


def false_detections(a: pd.DataFrame) -> pd.DataFrame:
    """Rate of each label where the species is absent (per dev aviary) vs where it is present."""
    labels = {r.species: r.aria_labels.split(";") for r in a.itertuples()}
    present = {(r.aviary, r.species) for r in a.itertuples()}
    rows = []
    for av in F.DEV:
        seg, det = F.clips(av)
        for sp, lab in labels.items():
            c = F.conf_per_clip(seg, det, lab)
            pos = c[c > 0]
            rows.append(dict(aviary=av, species=sp, present=(av, sp) in present, detection_rate=len(pos) / (len(seg) * 3 / 3600),
                             mean_conf=pos.mean() if len(pos) else np.nan, share_conf_ge_0_7=(pos >= 0.7).mean() if len(pos) else np.nan))
    d = pd.DataFrame(rows)
    ab = d[~d.present].groupby("species").agg(fp_rate_mean=("detection_rate", "mean"), fp_rate_max=("detection_rate", "max"),
                                              fp_mean_conf=("mean_conf", "mean"))
    pr = d[d.present].merge(a[["aviary", "species", "count", "group"]], on=["aviary", "species"]).merge(ab, on="species")
    pr["ratio_to_fp_max"] = pr.detection_rate / pr.fp_rate_max.replace(0, np.nan)
    return pr.sort_values(["count", "species"])


def scatter(a: pd.DataFrame, pdf: PdfPages, sl: pd.DataFrame) -> None:
    y = np.log(a["count"].to_numpy(float))
    twins = set(a[a.aviary == "dev_aviary_5"].species) & set(a[a.aviary == "dev_aviary_6"].species) - set(MULTI)
    for feat in F.FEATS:
        x = F.logf(a, feat)
        fig, ax = plt.subplots(figsize=(9.0, 5.2))
        for sp, g in a.assign(x=x, y=y).groupby("species"):
            col = MULTI.get(sp, TWIN if sp in twins else OTHER)
            g = g.sort_values("x")
            if len(g) > 1:
                ax.plot(g.x, g.y, color=col, lw=1.2 if sp in MULTI else 0.8, alpha=0.9 if sp in MULTI else 0.5, zorder=2)
            for grp, mk in (("chorus", "o"), ("sparse", "^")):
                h = g[g.group == grp]
                ax.scatter(h.x, h.y, s=38 if sp in MULTI else 26, marker=mk, color=col, edgecolor="#fcfcfb", lw=1.0, zorder=3)
            if sp in MULTI:
                ax.annotate(sp, (g.x.iloc[-1], g.y.iloc[-1]), xytext=(6, 0), textcoords="offset points", fontsize=8,
                            color=INK, va="center")
        r = sl[(sl.feature == feat) & (sl.fit == "fe_common")].iloc[0]
        p = sl[(sl.feature == feat) & (sl.fit == "pooled_group")].set_index("term").slope
        ax.set_title(f"log N vs log {feat}   ·   within-species β = {r.slope:.2f} ± {r.se:.2f}, s_w = {r.s_resid:.2f}   ·   "
                     f"pooled β chorus {p['beta[chorus]']:.2f} / sparse {p['beta[sparse]']:.2f}", fontsize=8.5, color=INK, loc="left")
        ax.set_xlim(x.min() - 0.05 * np.ptp(x) - 0.01, x.max() + 0.3 * np.ptp(x) + 0.01)
        ax.set_xlabel(f"log {feat} (floored)", color=MUTED); ax.set_ylabel("log N (ground truth)", color=MUTED)
        ax.grid(color="#e8e7e3", lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        h = [plt.Line2D([], [], color=c, marker="o", lw=1.2, label=s) for s, c in MULTI.items()]
        h += [plt.Line2D([], [], color=TWIN, marker="o", lw=0.8, label="dev_5/dev_6 twin (same N)"),
              plt.Line2D([], [], color=OTHER, marker="o", lw=0, label="single dev aviary"),
              plt.Line2D([], [], color=MUTED, marker="o", lw=0, label="chorus"),
              plt.Line2D([], [], color=MUTED, marker="^", lw=0, label="sparse")]
        ax.legend(handles=h, fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
        fig.tight_layout(rect=(0, 0, 0.8, 1)); pdf.savefig(fig); plt.close(fig)


def fd_plot(fd: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    for grp, mk in (("chorus", "o"), ("sparse", "^")):
        h = fd[fd.group == grp]
        col = np.where(h["count"] <= 2, "#eb6834", "#2a78d6")
        ax.scatter(np.log10(h.fp_rate_max + 0.01), np.log10(h.detection_rate + 0.01), marker=mk, c=col, s=34,
                   edgecolor="#fcfcfb", lw=1.0, zorder=3)
    lim = [-2.1, 3.2]
    ax.plot(lim, lim, color=MUTED, lw=1, ls="--", zorder=1)
    for r in fd[fd["count"] <= 2].itertuples():
        ax.annotate(f"{r.species} ({r.aviary[-1]})", (np.log10(r.fp_rate_max + 0.01), np.log10(r.detection_rate + 0.01)),
                    xytext=(4, 2), textcoords="offset points", fontsize=6.5, color=INK)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("log10 detections/h where the species is ABSENT (max over dev aviaries)", color=MUTED)
    ax.set_ylabel("log10 detections/h where present", color=MUTED)
    ax.set_title("False-detection floor · orange N ≤ 2, blue N ≥ 3 · ○ chorus, △ sparse\n"
                 "below the diagonal: rate where present not above the rate where absent", fontsize=8, color=INK, loc="left")
    ax.grid(color="#e8e7e3", lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def day_repeat(f: pd.DataFrame) -> pd.DataFrame:
    d = f[f.level == "day"]
    rows = []
    for feat in F.FEATS:
        v = d.assign(lx=F.logf(d, feat)).groupby(["aviary", "species"]).lx.std(ddof=1)
        rows.append(dict(feature=feat, day_sd_logf_median=v.median(), day_sd_logf_mean=v.mean()))
    return pd.DataFrame(rows)


def main() -> None:
    f = pd.read_csv(F.HERE / "features_all_species.csv")
    a = f[f.level == "aviary"].reset_index(drop=True)
    sl = slopes(a)
    sl.to_csv(RES / "slopes.csv", index=False)
    with PdfPages(RES / "eda_scatter.pdf") as pdf:
        scatter(a, pdf, sl)
    fd = false_detections(a)
    fd.to_csv(RES / "false_detections.csv", index=False)
    fd_plot(fd, RES / "eda_false_detections.pdf")
    dr = day_repeat(f)
    dr.to_csv(RES / "day_repeatability.csv", index=False)

    pd.set_option("display.width", 200)
    w = sl[sl.fit.isin(["fe_common", "fe_group", "pooled_group", "inverse_fe"])].pivot_table(
        index="feature", columns=["fit", "term"], values="slope")
    s = sl[sl.fit.isin(["fe_common", "inverse_fe"])].pivot_table(index="feature", columns="fit", values="s_resid")
    imp = sl[sl.fit == "inverse_fe"].set_index("feature").implied_sd_logN
    print(pd.concat([w.round(3), s.add_prefix("s_").round(3), imp.rename("implied_sd_logN").round(3),
                     dr.set_index("feature").day_sd_logf_median.round(3)], axis=1).to_string())
    print(sl[sl.fit.str.startswith("species:")].pivot_table(index="feature", columns="fit", values="slope").round(3).to_string())
    fe = sl[(sl.fit == "fe_common")].set_index("feature")
    ok = fe[fe.slope > 0]
    best = ok.s_resid.idxmin()
    pick = "cwr" if ok.loc[best, "s_resid"] > 0.95 * fe.loc["cwr", "s_resid"] else best
    print(f"rule (WP-C3-03): min s_w among beta > 0 -> {best} ({ok.loc[best, 's_resid']:.3f}); "
          f"cwr {fe.loc['cwr', 's_resid']:.3f} -> chosen: {pick}")
    print(fd[fd["count"] <= 2][["aviary", "species", "count", "detection_rate", "fp_rate_mean", "fp_rate_max",
                                "ratio_to_fp_max", "mean_conf", "fp_mean_conf"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
