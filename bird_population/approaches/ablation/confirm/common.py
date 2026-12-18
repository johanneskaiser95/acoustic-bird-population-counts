"""Shared by the confirm/ checks (PAPER_ASSESSMENT.md, WP-P-01..05): the frozen rule of a check, flamingo features, output folder."""
from __future__ import annotations
import datetime, hashlib, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import config as C, s2_aviary as S2, s3_estimate as S3  # noqa: E402

RES = Path(os.environ.get("CONFIRM_RES", C.RESULTS))      # another folder only for smoke tests, prereg files included
PREREG_DIR = Path(os.environ["CONFIRM_RES"]) if "CONFIRM_RES" in os.environ else HERE
SP = "flamingo"
TRUE = C.DEV[SP] | C.EVAL[SP]
SYNTHAUG = C.ROOT / "data/mix/synthaug"


def freeze(script: str, rule: dict) -> None:
    """<check>_prereg.json: the rule and the code's hash, before the evaluation exists"""
    p = PREREG_DIR / f"{Path(script).stem}_prereg.json"
    code = hashlib.sha256(Path(script).read_bytes()).hexdigest()
    if p.exists():
        if json.loads(p.read_text())["code_sha256"] != code:
            raise SystemExit(f"{p} exists for other code; a frozen rule is not rewritten")
        return
    p.write_text(json.dumps(dict(rule=rule, frozen=datetime.datetime.now().isoformat(timespec="seconds"), code_sha256=code), indent=1))
    print(p.read_text())


def frozen(script: str) -> dict:
    d = json.loads((PREREG_DIR / f"{Path(script).stem}_prereg.json").read_text())
    if d["code_sha256"] != hashlib.sha256(Path(script).read_bytes()).hexdigest():
        raise SystemExit(f"{script} changed after its rule was frozen")
    return d["rule"]


def flock_table() -> pd.DataFrame:
    """occupancy and flock index of the flamingo aviaries, read from the baseline's features (nothing recomputed)"""
    f = S2.baseline_features()
    return pd.DataFrame([dict(aviary=a, split=a.split("_")[0], true_count=n, occ=float(f.loc[(a, C.SPECIES[SP])].positive_audio_fraction),
                              fi=float(f.loc[(a, C.SPECIES[SP])].flock_index)) for a, n in TRUE.items()])


def p99_of(models: Path, seed_dir: str, av: str) -> float:
    return S2.TAILF[C.TAIL[SP]](pd.read_csv(models / seed_dir / f"clips_{av}.csv")["count"].to_numpy())


def errors(t: pd.DataFrame, feature) -> pd.DataFrame:
    e = S3.estimate(t.assign(feature=feature)[["aviary", "split", "true_count", "feature"]])
    return e.assign(err=(e.predicted_count - e.true_count).abs())
