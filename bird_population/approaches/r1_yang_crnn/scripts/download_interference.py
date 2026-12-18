#!/usr/bin/env python3
"""Fetch Xeno-Canto recordings of the non-target species living in the dev
aviaries, as sources for the synthetic set's interference calls.

Yang et al. only say "non-target species recordings from Xeno-Canto"; which
species is not stated. Taking the aviaries' own co-resident species is the
choice that keeps the synthetic mixture closest to the real recordings. Up to
MAX_PER_SPECIES recordings each, quality A/B first, any quality when scarce.
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data/synthetic_flamingo/xeno_canto_interference"
CANDIDATES = ROOT / "data/synthetic_flamingo/xeno_canto/interference_candidates.json"
MAX_PER_SPECIES = 15
KEY = next(l.split("=", 1)[1].strip().strip('"\'') for l in (ROOT / "configs/.env").read_text().splitlines()
           if l.startswith("xeno_api_key="))


def query(q: str) -> list[dict]:
    r = requests.get("https://xeno-canto.org/api/3/recordings",
                     params={"query": q, "key": KEY, "page": 1}, timeout=60)
    r.raise_for_status()
    return r.json().get("recordings", [])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cands = json.loads(CANDIDATES.read_text())
    chosen = {}
    for sci, info in cands.items():
        gen, sp = sci.split(" ", 1)
        recs = info["recordings"]
        if len(recs) < 5:  # scarce species: accept any quality
            recs = query(f'gen:{gen} sp:"{sp}"'); time.sleep(0.4)
        recs = [r for r in recs if r.get("file")][:MAX_PER_SPECIES]
        chosen[sci] = recs
        print(f"{sci:35s} {len(recs):2d} recordings", flush=True)
    (OUT / "recordings.json").write_text(json.dumps(chosen, indent=1))
    for sci, recs in chosen.items():
        d = OUT / sci.replace(" ", "_"); d.mkdir(exist_ok=True)
        for r in recs:
            ext = Path(r["file-name"]).suffix.lower() or ".mp3"
            dst = d / f"XC{r['id']}{ext}"
            if dst.exists() and dst.stat().st_size > 0:
                continue
            url = r["file"] if r["file"].startswith("http") else "https:" + r["file"]
            try:
                resp = requests.get(url, params={"key": KEY}, timeout=300)
                if resp.status_code == 200:
                    dst.write_bytes(resp.content)
                else:
                    print(f"  {dst.name}: http {resp.status_code}", flush=True)
            except requests.RequestException as e:
                print(f"  {dst.name}: {e}", flush=True)
            time.sleep(0.5)
        print(f"  {sci}: {sum(1 for _ in d.iterdir())} files", flush=True)


if __name__ == "__main__":
    sys.exit(main())
