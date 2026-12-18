#!/usr/bin/env python3
"""Schema of approaches/<name>/summary.yaml and of predictions.csv (WP-V-02, WP-V-01).

The summary notebook reads these files and never parses README prose, so the
fields have to be complete, short and point at files that exist.

    ./summary_schema.py              validate every approaches/[archived/]*/summary.yaml, exit 1 on an error
    ./summary_schema.py --strict     also fail for approach folders without summary.yaml

`diagram_status: geplant` allows a diagram that does not exist yet (WP-V-03, WP-70x).
Predictions may be missing only while rank_or_status starts with "nicht gerechnet"
or "entfällt". Stages: WP-V-02 names data/clip/aviary/estimator; "detector" is
added because WP-K-02 needs it (r2, r3, custom_8 change the detection step).
"""
from __future__ import annotations
import re, sys
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
APPR = HERE.parent
ROOT = APPR.parent
NOT_APPROACHES = ("experiments", "__pycache__", "archived", "scripts_tmp_results", "ablation", "mix")   # ablation: analysis of new_approach, no predictions of its own
MIX = APPR / "mix"                       # MCM variants mix/<name>_new; registered only once they carry a summary.yaml
COLS = ["aviary_id", "species", "split", "level", "day", "predicted_count", "lo95", "hi95", "seed", "variant", "method"]
STAGES = {"data", "detector", "clip", "aviary", "estimator"}
FIELDS = {"name": str, "title": str, "rank_or_status": str, "one_liner": str, "description": str, "unique": list,
          "stages_changed": list, "diagram": dict, "diagram_status": str, "predictions": str, "caveats": list}
LIMITS = {"one_liner": 25, "description": 120}                                       # words
OPTIONAL = {"idee": 40, "abweichung": 40}                                             # logbook short texts (logbuch.ipynb)
ITEM_WORDS, MAX_UNIQUE = 30, 3
NO_PRED = ("nicht gerechnet", "entfällt")

words = lambda s: len(str(s).split())


def approach_dirs() -> list[Path]:
    """Every approach folder, active (approaches/<name>), archived (approaches/archived/<name>) and finished MCM
    variants (approaches/mix/<name>_new with a summary.yaml), sorted by name."""
    ds = [d for base in (APPR, APPR / "archived") if base.is_dir() for d in base.iterdir()
          if d.is_dir() and d.name not in NOT_APPROACHES]
    ds += [d for d in MIX.glob("*_new") if (d / "summary.yaml").is_file()] if MIX.is_dir() else []
    return sorted(ds, key=lambda d: d.name)


def approach_dir(name: str) -> Path:
    """approaches/<name>, approaches/mix/<name> for an MCM variant, or approaches/archived/<name> once it was archived."""
    if (APPR / name).is_dir():
        return APPR / name
    return MIX / name if name.endswith("_new") and (MIX / name).is_dir() else APPR / "archived" / name


def pages(drawio: Path) -> list[str]:
    return re.findall(r'<diagram[^>]*\bname="([^"]*)"', drawio.read_text(encoding="utf-8"))


def validate(path: Path) -> tuple[list[str], list[str]]:
    """-> (errors, warnings) for one summary.yaml"""
    err, warn = [], []
    try:
        s = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        return [f"YAML: {e}"], []
    if not isinstance(s, dict):
        return ["not a mapping"], []
    for k, t in FIELDS.items():
        if k not in s:
            err.append(f"missing field {k}")
        elif not isinstance(s[k], t):
            err.append(f"{k}: expected {t.__name__}")
    if err:
        return err, warn
    if s["name"] != path.parent.name:
        err.append(f"name {s['name']!r} != folder {path.parent.name!r}")
    for k, n in {**LIMITS, **{k: n for k, n in OPTIONAL.items() if k in s}}.items():
        if words(s[k]) > n:
            err.append(f"{k}: {words(s[k])} words > {n}")
    if not 1 <= len(s["unique"]) <= MAX_UNIQUE:
        err.append(f"unique: {len(s['unique'])} points, need 1..{MAX_UNIQUE}")
    err += [f"unique/caveats item > {ITEM_WORDS} words: {x[:40]}…" for x in s["unique"] + s["caveats"] if words(x) > ITEM_WORDS]
    if not set(s["stages_changed"]) <= STAGES:
        err.append(f"stages_changed: unknown {sorted(set(s['stages_changed']) - STAGES)}")
    d = s["diagram"]
    if not {"path", "page"} <= set(d):
        err.append("diagram needs path and page")
    elif s["diagram_status"] not in ("vorhanden", "geplant"):
        err.append("diagram_status must be vorhanden or geplant")
    else:
        f = ROOT / d["path"]
        found = f.exists() and d["page"] in pages(f)
        if s["diagram_status"] == "vorhanden" and not found:
            err.append(f"diagram {d['path']} / page {d['page']!r} not found")
        if s["diagram_status"] == "geplant" and found:
            warn.append("diagram exists now -> set diagram_status: vorhanden")
    p = ROOT / s["predictions"]
    if p.exists():
        head = p.read_text(encoding="utf-8").splitlines()[0].split(",")
        if set(COLS) - set(head):
            err.append(f"predictions: missing columns {sorted(set(COLS) - set(head))}")
        elif s.get("main_variant") is not None:
            import pandas as pd
            if s["main_variant"] not in set(pd.read_csv(p, dtype={"variant": str}).variant.fillna("main")):
                err.append(f"main_variant {s['main_variant']!r} not in {s['predictions']}")
    elif not s["rank_or_status"].startswith(NO_PRED):
        err.append(f"predictions {s['predictions']} missing, but status is {s['rank_or_status']!r}")
    return err, warn


def main():
    strict = "--strict" in sys.argv
    bad = 0
    for d in approach_dirs():
        y = d / "summary.yaml"
        if not y.exists():
            print(f"{d.name:<26} fehlt")
            bad += strict
            continue
        err, warn = validate(y)
        print(f"{d.name:<26} {'ok' if not err else 'FEHLER'}" + "".join(f"\n    - {e}" for e in err)
              + "".join(f"\n    ~ {w}" for w in warn))
        bad += bool(err)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
