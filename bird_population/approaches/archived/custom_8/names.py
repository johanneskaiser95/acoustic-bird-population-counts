#!/usr/bin/env python3
"""Share of ARIA detections (conf >= 0.3) from species absent from the inventory,
before and after the name cleanup (WP-C8-01).

    ./names.py      -> results/absent_share.csv, results/frequent_labels.csv

"before" compares ARIA common names with inventory common names the way
feature_builder does (lowercase, hyphen -> space) -- the basis of the 51-72 %
quoted in the README. "after" maps both sides to ARIA labels via aliases.csv.
Eval aviaries only under the legal protocol (global list); the per-aviary eval
inventory is not used here.
"""
from __future__ import annotations
import pandas as pd
import common as C


def main() -> None:
    rows, freq = [], {}
    for av in C.DEV + C.EVAL:
        d = C.detections(av)
        d = d[d.Confidence >= C.CONF]
        for lab, n in d.Species.value_counts().items():
            freq[lab] = max(freq.get(lab, 0), n)
        protocols = ["oracle", "legal"] if av.startswith("dev") else ["legal"]
        for prot in protocols:
            before = None
            if prot == "oracle":
                before = 1 - d.Species.str.lower().str.replace("-", " ").isin(C.naive_present(av)).mean()
            pres = C.present(av, prot)
            absent = ~d.Species.isin(pres)
            top = d[absent].Species.value_counts().head(3)
            rows.append(dict(aviary=av, protocol=prot, n_det=len(d), n_present_labels=len(pres),
                             absent_before=None if before is None else round(before, 4),
                             absent_after=round(absent.mean(), 4),
                             top_absent="; ".join(f"{k} {v}" for k, v in top.items())))
    out = pd.DataFrame(rows)
    C.RES.mkdir(exist_ok=True); out.to_csv(C.RES / "absent_share.csv", index=False)
    print(out.to_string(index=False))

    al = C.aliases()
    lab2inv = al[al.aria_label != ""].set_index("aria_label")
    fl = pd.DataFrame([dict(aria_label=k, max_det_per_aviary=v,
                            inventory_name=lab2inv.common_name.get(k, ""),
                            match=lab2inv["match"].get(k, "none"))
                       for k, v in sorted(freq.items(), key=lambda t: -t[1]) if v >= 100])
    fl.to_csv(C.RES / "frequent_labels.csv", index=False)
    print(f"\n{len(fl)} labels with >= 100 detections >= {C.CONF} in some aviary; "
          f"{(fl.match != 'none').sum()} match an inventory species, {(fl.match == 'none').sum()} none")
    print(fl.to_string(index=False))


if __name__ == "__main__":
    main()
