#!/usr/bin/env python3
"""Fetch every Xeno-Canto recording of a species into data/synthetic_flamingo/xeno_canto/.

Yang et al. built their synthetic set from 429 Greater-flamingo recordings; the
archive has grown since, so recordings.json freezes the exact list this run saw.
Sequential with a pause -- XC throttles parallel downloaders. Idempotent.
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data/synthetic_flamingo/xeno_canto"
SPECIES = 'sp:"Phoenicopterus roseus"'
KEY = next(l.split("=", 1)[1].strip().strip('"\'') for l in (ROOT / "configs/.env").read_text().splitlines()
           if l.startswith("xeno_api_key="))


def fetch_metadata() -> list[dict]:
    recs, page, pages = [], 1, 1
    while page <= pages:
        r = requests.get("https://xeno-canto.org/api/3/recordings",
                         params={"query": SPECIES, "key": KEY, "page": page}, timeout=60)
        r.raise_for_status()
        d = r.json(); pages = int(d["numPages"]); recs += d["recordings"]; page += 1
    return recs


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = OUT / "recordings.json"
    recs = json.loads(meta.read_text()) if meta.exists() else fetch_metadata()
    meta.write_text(json.dumps(recs, indent=1))
    print(f"{len(recs)} recordings listed", flush=True)
    for i, r in enumerate(recs, 1):
        ext = Path(r["file-name"]).suffix.lower() or ".mp3"
        dst = OUT / f"XC{r['id']}{ext}"
        if dst.exists() and dst.stat().st_size > 0:
            continue
        url = r["file"] if r["file"].startswith("http") else "https:" + r["file"]
        for attempt in range(3):
            try:
                resp = requests.get(url, params={"key": KEY}, timeout=300, stream=True)
                if resp.status_code == 200:
                    tmp = dst.with_suffix(dst.suffix + ".part")
                    with open(tmp, "wb") as f:
                        for chunk in resp.iter_content(1 << 16):
                            f.write(chunk)
                    os.replace(tmp, dst); break
                print(f"  XC{r['id']}: http {resp.status_code}", flush=True)
            except requests.RequestException as e:
                print(f"  XC{r['id']}: {e}", flush=True)
            time.sleep(5)
        print(f"[{i}/{len(recs)}] {dst.name} {dst.stat().st_size // 1024 if dst.exists() else 0} KB", flush=True)
        time.sleep(0.5)


if __name__ == "__main__":
    sys.exit(main())
