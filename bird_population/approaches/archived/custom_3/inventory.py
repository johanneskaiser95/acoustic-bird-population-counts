#!/usr/bin/env python3
"""Species × aviary inventory with ARIA labels and behaviour group (WP-C3-01).

    ./inventory.py            -> aliases.csv, pairs.csv, results/xc_flock.csv (cached)

ARIA's output vocabulary is the 92 common names of the fusion head
(models/architecture_info_public.json), not the 87 ZooCustom labels: three of the
92 (African Spoonbill, Knob-billed Duck, Red-crested Turaco) carry no scientific
name anywhere in the model files, and the inventory uses other common names for
several species (Grey/Gray, Rock dove/Pigeon, genus changes). Matching therefore
runs scientific binomial first, then normalised common name, then MANUAL.

aliases.csv is the one name map for custom_3 and custom_8: one row per inventory
species (dev ground truth ∪ eval ground truth ∪ eval_species_list), with the ARIA
label or empty. Eval pairs are test targets only (split column); nothing here is
fitted.

Group g (chorus vs sparse) comes from Xeno-Canto, not from our data: the share
of a species' XC recordings whose remarks/type mention a flock, colony, chorus
or group. Rule fixed before the query: chorus if share >= 5 % and >= 3 such
recordings; < 20 XC recordings -> sparse, flagged weak. Kept as fixed although
the anchor check half failed (flamingo 13.7 % chorus as expected, hadada 6.8 %
also chorus); the continuous share is in pairs.csv for a covariate instead.
"""
from __future__ import annotations
import json, re, sys, time, unicodedata
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / "approaches/baseline"
META = ROOT / "data/biodcase2026/metadata"
RES = HERE / "results"

# Same species, different name; neither binomial nor common name matches.
MANUAL = {"Musophaga violacea": ("Violet Turaco", "genus change: ARIA uses Tauraco violaceus")}
# Fusion-head labels without a scientific name in the model files.
ARIA_SCI_EXTRA = {"African Spoonbill": "Platalea alba", "Knob-billed Duck": "Sarkidiornis melanotos",
                  "Red-crested Turaco": "Tauraco erythrolophus"}
XC_KEYWORDS = re.compile(r"\b(flocks?|colon(y|ies)|chorus|groups?|bandadas?|colonias?|grupos?|coro|troupes?|"
                         r"groupes?|colonies|schwarm|kolonie|gruppe|zwerm|groep|stormo)\b", re.I)
CHORUS_SHARE, CHORUS_MIN, XC_MIN = 0.05, 3, 20


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[’'`]", "", s).replace("-", " ").replace("_", " ")
    s = re.sub(r"\bgrey\b", "gray", s)
    return re.sub(r"\s+", " ", s).strip()


def naive(name: str) -> str:
    """feature_builder.normalize_species_name: the matching the 51-72 % figure used."""
    return name.lower().replace("-", " ").strip()


def binomial(sci: str) -> str:
    return " ".join(sci.split()[:2]).lower()


def aria_vocabulary() -> pd.DataFrame:
    """92 fusion-head labels with a scientific name from the label files."""
    models = BASE / "models"
    fused = json.loads((models / "architecture_info_public.json").read_text())["species_mapping"]["idx_to_species"]
    sci = {}
    for line in (models / "ZooCustom_v1_Labels.txt").read_text().splitlines():
        if "_" in line:
            s, c = line.strip().split("_", 1); sci[norm(c)] = s
    for key in json.loads((models / "perch_v2_zoo_species_mapping.json").read_text()):
        s, c = key.split("_", 1); sci.setdefault(norm(c), s)
    rows = [dict(aria_label=c, aria_scientific=ARIA_SCI_EXTRA.get(c, sci.get(norm(c), ""))) for c in fused.values()]
    return pd.DataFrame(rows).sort_values("aria_label").reset_index(drop=True)


def inventory() -> pd.DataFrame:
    dev = pd.read_csv(META / "ground_truth.csv").assign(split="dev")
    ev = pd.read_csv(BASE / "repo/eval_ground_truth.csv").assign(split="eval")
    lst = pd.read_csv(META / "eval_species_list.csv")
    names = pd.concat([dev[["common_name", "scientific_name"]], ev[["common_name", "scientific_name"]],
                       lst[["common_name", "scientific_name"]]]).drop_duplicates("scientific_name")
    return dev, ev, lst, names.sort_values("common_name").reset_index(drop=True)


def build_aliases(names: pd.DataFrame, vocab: pd.DataFrame, dev, lst) -> pd.DataFrame:
    by_sci = {binomial(s): c for c, s in zip(vocab.aria_label, vocab.aria_scientific) if s}
    by_common = {norm(c): c for c in vocab.aria_label}
    rows = []
    for c, s in zip(names.common_name, names.scientific_name):
        label, how, note = "", "none", "no ARIA label"
        if s in MANUAL:
            (label, note), how = MANUAL[s], "manual"
        elif binomial(s) in by_sci:
            label, how = by_sci[binomial(s)], "scientific"
            note = "" if norm(label) == norm(c) else "common names differ"
        elif norm(c) in by_common:
            label, how, note = by_common[norm(c)], "common", "binomial not in model files"
        rows.append(dict(common_name=c, scientific_name=s, aria_label=label, match=how,
                         naive_match=int(naive(c) in {naive(x) for x in vocab.aria_label}),
                         in_dev=int(s in set(dev.scientific_name)), in_eval_list=int(s in set(lst.scientific_name)),
                         note=note))
    return pd.DataFrame(rows)


def xc_flock(species: pd.DataFrame) -> pd.DataFrame:
    """Per species: XC recordings total and with a flock/colony/chorus/group mention (cached)."""
    cache = RES / "xc_flock.csv"
    done = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["scientific_name"])
    todo = species[~species.scientific_name.isin(done.scientific_name)]
    if len(todo):
        import requests
        key = next(l.split("=", 1)[1].strip() for l in (ROOT / "configs/.env").read_text().splitlines()
                   if l.startswith("xeno_api_key"))
        rows = []
        for c, s in zip(todo.common_name, todo.scientific_name):
            gen, sp = s.split()[:2]
            recs, query = [], f'gen:{gen} sp:{sp}'
            for attempt in (query, f'en:"{c}"'):
                page, recs = 1, []
                while True:
                    r = requests.get("https://xeno-canto.org/api/3/recordings",
                                     params=dict(query=attempt, per_page=500, page=page, key=key), timeout=60).json()
                    recs += r.get("recordings", [])
                    if page >= int(r.get("numPages", 1)):
                        break
                    page += 1; time.sleep(0.3)
                if recs:
                    query = attempt; break
            k = sum(bool(XC_KEYWORDS.search(f"{x.get('rmk', '')} {x.get('type', '')}")) for x in recs)
            rows.append(dict(scientific_name=s, xc_query=query, xc_n=len(recs), xc_flock=k))
            print(f"  XC {s:32s} n={len(recs):5d} flock={k:4d}", flush=True)
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        RES.mkdir(exist_ok=True); done.to_csv(cache, index=False)
    return done


def group_of(n: int, k: int) -> tuple[str, str]:
    share = k / n if n else 0.0
    src = f"XC API v3 2026-09-30: {k}/{n} recordings mention flock/colony/chorus/group ({100 * share:.1f} %)"
    if n < XC_MIN:
        return "sparse", src + f"; < {XC_MIN} recordings, default sparse (weak)"
    return ("chorus" if share >= CHORUS_SHARE and k >= CHORUS_MIN else "sparse"), src


def main() -> None:
    vocab = aria_vocabulary()
    det_vocab = set()
    for f in (BASE / "detections").glob("*_detections.csv"):
        det_vocab |= set(pd.read_csv(f, usecols=["Species"]).Species.unique())
    assert det_vocab <= set(vocab.aria_label), det_vocab - set(vocab.aria_label)
    dev, ev, lst, names = inventory()
    aliases = build_aliases(names, vocab, dev, lst)
    aliases.to_csv(HERE / "aliases.csv", index=False)
    RES.mkdir(exist_ok=True); vocab.to_csv(RES / "aria_vocabulary.csv", index=False)

    inv = pd.concat([dev, ev], ignore_index=True).merge(aliases[["scientific_name", "aria_label", "match"]],
                                                         on="scientific_name", how="left")
    inv["naive_label"] = [int(naive(c) in {naive(x) for x in vocab.aria_label}) for c in inv.common_name]
    pairs = inv[inv.aria_label.fillna("") != ""].copy()
    xc = xc_flock(pairs.drop_duplicates("scientific_name")[["common_name", "scientific_name"]])
    grp = {s: group_of(int(n), int(k)) for s, n, k in zip(xc.scientific_name, xc.xc_n, xc.xc_flock)}
    pairs["group"] = pairs.scientific_name.map(lambda s: grp[s][0])
    pairs["group_source"] = pairs.scientific_name.map(lambda s: grp[s][1])
    share = dict(zip(xc.scientific_name, xc.xc_flock / xc.xc_n.clip(lower=1)))
    pairs["xc_flock_share"] = pairs.scientific_name.map(share).round(4)
    have_det = {f.name.replace("_detections.csv", "") for f in (BASE / "detections").glob("*_detections.csv")}
    pairs["has_detections"] = pairs.aviary_id.isin(have_det).astype(int)
    # Eval aviaries that repeat a dev aviary's population (task text: "continuations"): not independent tests.
    sig = {a: frozenset(zip(g.scientific_name, g["count"])) for a, g in pd.concat([dev, ev]).groupby("aviary_id")}
    twin = {a: next((d for d in sorted(sig) if d.startswith("dev") and sig[d] == sig[a]), "") for a in sig
            if a.startswith("eval")}
    pairs["dev_twin"] = pairs.aviary_id.map(twin).fillna("")
    out = pairs.rename(columns={"aviary_id": "aviary", "common_name": "species", "scientific_name": "scientific"})
    out = out[["aviary", "species", "scientific", "aria_label", "count", "split", "group", "is_target",
               "has_detections", "dev_twin", "match", "xc_flock_share", "group_source"]]
    out.to_csv(HERE / "pairs.csv", index=False)

    print(f"ARIA vocabulary: {len(vocab)} labels; inventory species: {len(names)} "
          f"(matched {int((aliases.aria_label != '').sum())}: "
          f"{aliases.match.value_counts().to_dict()})")
    print(f"pairs: naive common-name match {int(inv.naive_label.sum())} "
          f"(dev {int(inv[inv.split == 'dev'].naive_label.sum())}, eval {int(inv[inv.split == 'eval'].naive_label.sum())})"
          f" -> after aliases {len(out)} (dev {(out.split == 'dev').sum()}, eval {(out.split == 'eval').sum()})")
    print(out.groupby(["split", "group"]).size().unstack(fill_value=0))
    print("unmatched inventory rows:", inv[inv.aria_label.fillna("") == ""][["aviary_id", "common_name"]]
          .to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
