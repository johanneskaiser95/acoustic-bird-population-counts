#!/usr/bin/env python3
"""Why do absent species get detected, and which present species do they stand
for? (WP-C8-02, dev aviaries only.)

    ./confusions.py evidence     -> results/absent_evidence.csv, results/absent_classes.csv
    ./confusions.py sheets       -> results/spectrograms/<X>__<Y>.png (10 X clips + 5 clean Y clips)
    ./confusions.py blind        -> results/spectrograms/blind_<X>__<Y>.png (10 X + 10 control, shuffled)
    ./confusions.py map          -> confusion_map.json (reads results/spectro_check.csv)

Absent = not in the aviary's own dev inventory (public training information).
Evidence per absent X and present Y: co-occurrence (Y >= 0.3 in the same clip or
within ±3 s of an X >= 0.3 clip) as kappa = (p - base) / (1 - base), where base is
the same rate around a random clip -- in flamingo aviaries flamingo is detected in
64-79 % of all clips, so a raw co-occurrence rate says nothing; the hourly-profile
correlation over (day, hour) bins; and taxonomy.

Rule, set after reading the dev evidence and before any spectrogram:
  V1 congener present and kappa >= 0.05                        -> Verwechslung
  W  X is a European wild / feral species (WILD)               -> Wildvogel
  V2 same family present and kappa >= 0.05                     -> Verwechslung
  V3 a present target species with kappa >= 0.2 and r >= 0.5   -> Verwechslung (acoustic)
  otherwise                                                    -> unklar
The partner is the qualifying Y with the largest kappa. Listening was replaced by
spectrogram sheets inspected by eye (Ersatzverfahren): an open pilot round, then a
blind round that decides -- new X clips mixed with control clips, judged before the
key was read (results/spectro_judgement.csv). A pair is dropped if < 80 % of its X
clips look like Y; the control share says how specific that is. P(Y | X) pools dev aviaries where Y lives and X does not:
the share of X detections in aviaries whose confirmed partner is Y.
"""
from __future__ import annotations
import json, re, sys
from functools import lru_cache
import numpy as np, pandas as pd
import common as C

WILD = {"House Sparrow", "Eurasian Collared Dove", "Common Wood Pigeon", "Rock Pigeon", "Carrion Crow",
        "Eurasian Jackdaw", "Eurasian Magpie", "Common Blackbird", "Eurasian Chaffinch", "Great Tit",
        "Common Chiffchaff", "Common Swift", "Eurasian Moorhen", "Eurasian Coot", "Canada Goose", "White Stork"}
FAMILY = {  # IOC families of the genera in ARIA's vocabulary
    "Phoenicopteridae": "Phoenicopterus", "Ploceidae": "Ploceus Quelea", "Anatidae":
    "Anser Aythya Branta Dendrocygna Mareca Marmaronetta Oxyura Sibirionetta Spatula Tadorna Sarkidiornis Mergus",
    "Ardeidae": "Ardea Bubulcus Egretta", "Threskiornithidae": "Bostrychia Eudocimus Geronticus Platalea Plegadis Threskiornis",
    "Ciconiidae": "Ciconia Leptoptilos", "Pelecanidae": "Pelecanus", "Gruidae": "Anthropoides Balearica",
    "Accipitridae": "Aegypius Gyps Milvus Neophron Necrosyrtes", "Columbidae": "Columba Ducula Gallicolumba Patagioenas Streptopelia",
    "Corvidae": "Corvus Cyanopica Pica", "Sturnidae": "Cinnyricinclus Lamprotornis Leucopsar", "Musophagidae": "Tauraco Musophaga",
    "Rallidae": "Fulica Gallinula", "Phasianidae": "Pternistis Rollulus", "Burhinidae": "Burhinus",
}
GENUS_FAMILY = {g: f for f, gs in FAMILY.items() for g in gs.split()}
KAPPA_TAXO, KAPPA_ACOUSTIC, R_ACOUSTIC, SHARE_MIN = 0.05, 0.2, 0.5, 0.01
BAND = {"Greater Flamingo": 5000, "Red-billed Quelea": 10000, "Hadada Ibis": 4000}
SHEETS = C.RES / "spectrograms"


def tsec(f: str) -> float:
    d, h, m, s = re.match(r"rec_d(\d+)_(\d+)_(\d+)_(\d+(?:\.\d+)?)", f).groups()
    return int(d) * 86400 + int(h) * 3600 + int(m) * 60 + float(s)


@lru_cache(None)
def genus(label: str) -> str:
    voc = pd.read_csv(C.ROOT / "approaches/archived/custom_3/results/aria_vocabulary.csv", keep_default_na=False)
    sci = dict(zip(voc.aria_label, voc.aria_scientific)).get(label, "")
    return sci.split()[0] if sci else ""


def near(tq: np.ndarray, tref: np.ndarray, w: float = 3.0) -> np.ndarray:
    if len(tref) == 0:
        return np.zeros(len(tq), bool)
    i = np.searchsorted(tref, tq)
    return (np.abs(tq - tref[np.clip(i - 1, 0, len(tref) - 1)]) <= w) | (np.abs(tref[np.clip(i, 0, len(tref) - 1)] - tq) <= w)


def evidence() -> pd.DataFrame:
    rows = []
    for av in C.DEV:
        d = C.detections(av).assign(t=lambda x: x.File.map(tsec))
        pres, hi = C.present(av, "oracle"), d[d.Confidence >= C.CONF]
        allt = np.sort(d.t.unique())
        bins = np.unique((allt // 3600).astype(int))
        T = {lab: np.sort(g.t.unique()) for lab, g in hi.groupby("Species")}
        prof = lambda t: pd.Series((t // 3600).astype(int)).value_counts().reindex(bins, fill_value=0).values
        share = hi.Species.value_counts(normalize=True)
        for x in [x for x, s in share.items() if x not in pres and s >= SHARE_MIN]:
            for y in sorted(pres):
                ty = T.get(y, np.array([]))
                p, base = near(T[x], ty).mean(), near(allt, ty).mean()
                gx, gy = genus(x), genus(y)
                taxo = "genus" if gx and gx == gy else "family" if GENUS_FAMILY.get(gx) and GENUS_FAMILY.get(gx) == GENUS_FAMILY.get(gy) else ""
                rows.append(dict(aviary=av, absent=x, n_absent=int((hi.Species == x).sum()), share=round(share[x], 4),
                                 present=y, taxo=taxo, p_near=round(p, 4), base=round(base, 4),
                                 kappa=round((p - base) / (1 - base), 4) if base < 1 else np.nan,
                                 r_hour=round(np.corrcoef(prof(T[x]), prof(ty))[0, 1], 3) if len(ty) > 1 else np.nan))
    ev = pd.DataFrame(rows); ev.to_csv(C.RES / "absent_evidence.csv", index=False)
    return ev


def classify(ev: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (av, x), g in ev.groupby(["aviary", "absent"], sort=False):
        rules = [("V1 genus", g[(g.taxo == "genus") & (g.kappa >= KAPPA_TAXO)]),
                 ("W wild", x in WILD),
                 ("V2 family", g[(g.taxo != "") & (g.kappa >= KAPPA_TAXO)]),
                 ("V3 acoustic", g[g.present.isin(C.TARGETS) & (g.kappa >= KAPPA_ACOUSTIC) & (g.r_hour >= R_ACOUSTIC)])]
        cls, rule, best = "unklar", "", None
        for name, q in rules:
            if q is True:
                cls, rule = "Wildvogel", name; break
            if isinstance(q, pd.DataFrame) and len(q):
                cls, rule, best = "Verwechslung", name, q.sort_values("kappa").iloc[-1]; break
        top = g.sort_values("kappa").iloc[-1]
        out.append(dict(aviary=av, absent=x, n_absent=g.n_absent.iloc[0], share=g.share.iloc[0], cls=cls, rule=rule,
                        partner=best.present if best is not None else "",
                        kappa=best.kappa if best is not None else np.nan, r_hour=best.r_hour if best is not None else np.nan,
                        best_kappa_any=f"{top.present} {top.kappa:.2f}"))
    cl = pd.DataFrame(out); cl.to_csv(C.RES / "absent_classes.csv", index=False)
    return cl


def load_clip(av: str, f: str):
    import soundfile as sf
    path = next((C.DATA / av).glob(f"chunk_*/{f}"))
    x, sr = sf.read(path, frames=int(2.75 * 48000), always_2d=True)
    return x[:, np.argmax((x ** 2).mean(0))], sr        # louder channel: dev_2 has a dead one


def _panel(ax, av, f, fmax, title):
    from scipy.signal import spectrogram
    sig, sr = load_clip(av, f)
    fr, tt, S = spectrogram(sig, sr, nperseg=1024, noverlap=768)
    db = 10 * np.log10(S[fr <= fmax] + 1e-12)
    ax.pcolormesh(tt, fr[fr <= fmax] / 1000, db, shading="auto", cmap="magma", vmin=np.percentile(db, 20))
    ax.set_title(title, fontsize=8)


def sheets(cl: pd.DataFrame, blind: bool = False, n_x: int = 10, n_ref: int = 5) -> None:
    """Round 1 (open): 5 clean Y + 10 X clips, labelled. Round 2 (blind, new seed): 5 clean Y on
    top, then 10 X clips mixed with 10 control clips (neither X nor Y labelled, some other label
    >= 0.3) in random order and numbered only; the key goes to a CSV read after judging."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SHEETS.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1 if blind else 0)
    for (x, y), g in cl[cl.cls == "Verwechslung"].groupby(["absent", "partner"]):
        picks, refs, ctrl = [], [], []
        for av in g.aviary:
            d = C.detections(av)
            lab = d.groupby("File").Species.apply(set)
            hi = d[d.Confidence >= C.CONF].groupby("File").Species.apply(set)
            xf = [f for f in d[(d.Species == x) & (d.Confidence >= C.CONF)].File.unique() if y not in lab[f]]
            picks += [(av, f) for f in rng.choice(xf, min(len(xf), n_x), replace=False)]
            top = d.sort_values("Confidence", ascending=False).drop_duplicates("File")
            clean = [f for f in top[(top.Species == y) & (top.Confidence >= 0.99)].File if lab[f] <= C.present(av, "oracle")]
            refs += [(av, f) for f in rng.choice(clean, min(len(clean), n_ref), replace=False)]
            cf = [f for f in hi.index if x not in lab[f] and y not in lab[f]]
            ctrl += [(av, f) for f in rng.choice(cf, min(len(cf), n_x), replace=False)]
        pick = lambda lst, n: [lst[i] for i in rng.permutation(len(lst))[:n]]
        picks, refs, ctrl = pick(picks, n_x), pick(refs, n_ref), pick(ctrl, n_x if blind else 0)
        test = [(f"X", p) for p in picks] + [("control", c) for c in ctrl]
        order = rng.permutation(len(test)) if blind else np.arange(len(test))
        test = [test[i] for i in order]
        fmax = BAND.get(y, 8000)
        rows = 1 + int(np.ceil(len(test) / 5))
        fig, axes = plt.subplots(rows, 5, figsize=(20, 3 * rows), constrained_layout=True)
        for ax, (av, f) in zip(axes[0], refs):
            _panel(ax, av, f, fmax, f"REF {y}\n{av.replace('_aviary', '')} {f[:22]}")
        for i, (ax, (role, (av, f))) in enumerate(zip(axes[1:].flat, test)):
            _panel(ax, av, f, fmax, f"#{i + 1}" if blind else f"X{i + 1} {x}\n{av.replace('_aviary', '')} {f[:22]}")
        for ax in list(axes[0][len(refs):]) + list(axes[1:].flat[len(test):]):
            ax.axis("off")
        head = (f"BLIND: is #n a {y} call? top row = clean {y}" if blind else
                f"{x} -> {y}: top row = clean {y} (top-1 >= 0.99), rows 2-3 = {x} >= 0.3 without {y} label")
        fig.suptitle(head, fontsize=11)
        name = ("blind_" if blind else "") + f"{x}__{y}".replace(" ", "_").replace("'", "")
        fig.savefig(SHEETS / f"{name}.png", dpi=75); plt.close(fig)
        pd.DataFrame([dict(panel="ref", role="ref", aviary=a, file=f) for a, f in refs] +
                     [dict(panel=f"#{i + 1}" if blind else f"X{i + 1}", role=r, aviary=a, file=f)
                      for i, (r, (a, f)) in enumerate(test)]).to_csv(C.RES / f"spectro_key_{name}.csv", index=False)
        print(f"  sheet {name}: {len(refs)} ref, {len(picks)} X, {len(ctrl)} control")


def build_map(cl: pd.DataFrame) -> dict:
    chk = pd.read_csv(C.RES / "spectro_check.csv")
    ok = {(r.absent, r.partner) for r in chk.itertuples() if r.y_like / r.n_clips >= 0.8}
    txt = {(r.absent, r.partner): f"blind {r.y_like}/{r.n_clips} (control {r.control_y_like}/{r.control_n}), "
                                  f"open {r.open_y_like}/{r.open_n}" for r in chk.itertuples()}
    cl = cl.assign(confirmed=[(r.cls == "Verwechslung") and ((r.absent, r.partner) in ok) for r in cl.itertuples()],
                   spectro=[txt.get((r.absent, r.partner), "") for r in cl.itertuples()])
    cl.to_csv(C.RES / "absent_classes.csv", index=False)
    cmap = {}
    for x in sorted(cl[cl.confirmed].absent.unique()):
        cmap[x] = {}
        for y in sorted(cl[cl.confirmed & (cl.absent == x)].partner.unique()):
            # dev aviaries where Y lives and X does not, with X at >= 1 % (the ones classified)
            g = cl[(cl.absent == x) & cl.aviary.map(lambda a: y in C.present(a, "oracle"))]
            cmap[x][y] = round(float(g[g.confirmed & (g.partner == y)].n_absent.sum() / g.n_absent.sum()), 4)
    (C.HERE / "confusion_map.json").write_text(json.dumps(cmap, indent=2, ensure_ascii=False))
    return cmap


def main(steps: list[str]) -> None:
    C.RES.mkdir(exist_ok=True)
    ev = evidence() if "evidence" in steps or not (C.RES / "absent_evidence.csv").exists() else pd.read_csv(C.RES / "absent_evidence.csv").fillna({"taxo": ""})
    cl = classify(ev)
    print(cl.to_string(index=False))
    if "sheets" in steps:
        sheets(cl)
    if "blind" in steps:
        sheets(cl, blind=True)
    if "map" in steps:
        print(json.dumps(build_map(cl), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:] or ["evidence"])
