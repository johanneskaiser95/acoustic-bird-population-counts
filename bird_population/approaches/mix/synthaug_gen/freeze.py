#!/usr/bin/env python3
"""Freeze the contrasts of WP-F-13 before the first training: $PY freeze.py -> prereg.json, refuses to overwrite."""
import datetime as dt, hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "prereg.json"
if OUT.exists():
    raise SystemExit(f"{OUT} exists")
OUT.write_text(json.dumps(dict(
    created=dt.datetime.now().isoformat(timespec="seconds"), wp="WP-F-13",
    question="what produced the arm C gain of multibudget_g1 over cfm_g2 in WP-F-12: generator version, guidance, budget, or one model for all species?",
    arm="C: every training call replaced by its twin, recipe of WP-G-10; config per species as in WP-G-10 (crnn+tail+plain, ibis +days)",
    seeds="flamingo 0-9, quelea and ibis 0-2; multibudget_s0_g1 seeds 0-2 from WP-F-12 (their clip counts are reused)",
    contrasts=dict(
        real_vs_synth=["multibudget_s0_g1", "real"],
        one_vs_eight=["multibudget_s0_g1", "full_s0_g1"],
        budget=["multibudget_s0_g1", "multi_s0_g1"],
        guidance=["multi_s0_g1", "multi_s0_g2"],
        version=["multi_s0_g2", "cfm_g2"]),
    rule="a better than b: mean MAE lower AND strictly lower on more than half of the seeds a and b share, per species, on dev and on eval separately. "
         "A finding needs dev and eval to agree. With 2 to 4 aviaries per split this describes, it does not test. Nothing is selected, so dev and eval are computed together.",
    code={f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in ("run.py", "gen_twins.py", "score.py")},
), indent=1))
print(OUT)
