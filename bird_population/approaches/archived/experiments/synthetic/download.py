#!/usr/bin/env python3
"""Download call recordings of one species from one portal.

    ./download.py <split|all> [species ...]     split ∈ dev (Xeno-Canto) · eval (iNaturalist) · test (Observation.org)

Every portal writes <data>/raw/<species>/metadata.csv with the same columns
(source, source_id, recordist, date, lat, lon, place, license, quality, url, file),
so the later recordist/date/place duplicate check works across portals.

Xeno-Canto     API v3 with the key from configs/.env; quality A before B before the rest.
iNaturalist    native API (GBIF only carries research-grade); research grade first;
               sound files on static.inaturalist.org need no login.
Observation.org the site's /sounds/ URLs sit behind a bot check, but the observation
               API returns /media/sound/ URLs that download directly. Which
               observations carry sound comes from GBIF's copy of the dataset.
"""
from __future__ import annotations
import csv, json, os, sys, time
from pathlib import Path

import requests

from config import DATA, MAX_RECORDINGS, SPECIES, SPLITS, env_key

UA = {"User-Agent": "bird_population-synthetic/0.1 (research; contact via GitHub)"}
FIELDS = ["source", "source_id", "recordist", "date", "lat", "lon", "place", "license", "quality", "url", "file"]
OBS_DATASET = "8a863029-f435-446a-821e-275f4f641165"     # Observation.org on GBIF


def _get(url, **kw):
    for i in range(4):
        try:
            r = requests.get(url, headers=UA, timeout=120, **kw)
            if r.status_code == 429:
                time.sleep(20 * (i + 1)); continue
            if 400 <= r.status_code < 500:          # gone / private: no point retrying
                return None
            r.raise_for_status(); return r
        except requests.RequestException as e:
            print(f"    retry {i+1}: {str(e)[:80]}", flush=True); time.sleep(5 * (i + 1))
    return None


def _fetch(url, dst: Path, params=None) -> bool:
    if dst.exists() and dst.stat().st_size > 0:
        return True
    r = _get(url, params=params, stream=True)
    if r is None or not r.content[:4]:
        return False
    if r.headers.get("content-type", "").startswith("text/html"):
        return False
    tmp = dst.with_suffix(dst.suffix + ".part")
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(1 << 16):
            f.write(chunk)
    os.replace(tmp, dst); return True


def _write(rows, out: Path):
    with open(out / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)


# ---------------------------------------------------------------- Xeno-Canto
def xc(cfg, out: Path):
    key = env_key("xeno_api_key")
    recs, page, pages = [], 1, 1
    while page <= pages:
        r = _get("https://xeno-canto.org/api/3/recordings",
                 params={"query": f'gen:{cfg["gen"]} sp:{cfg["sp"]}', "key": key, "page": page})
        d = r.json(); pages = int(d["numPages"]); recs += d["recordings"]; page += 1; time.sleep(1)
    (out / "recordings.json").write_text(json.dumps(recs, indent=1))
    order = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "": 5}
    recs.sort(key=lambda r: (order.get(r.get("q", ""), 5), -int(r["id"])))
    rows = []
    for rec in recs[:MAX_RECORDINGS]:
        ext = Path(rec["file-name"]).suffix.lower() or ".mp3"
        dst = out / f"XC{rec['id']}{ext}"
        url = rec["file"] if rec["file"].startswith("http") else "https:" + rec["file"]
        if _fetch(url, dst, params={"key": key}):
            rows.append(dict(source="xc", source_id=rec["id"], recordist=rec.get("rec", ""), date=rec.get("date", ""),
                             lat=rec.get("lat", ""), lon=rec.get("lon", ""), place=f'{rec.get("loc","")}, {rec.get("cnt","")}',
                             license=rec.get("lic", ""), quality=rec.get("q", ""), url=rec.get("url", ""), file=dst.name))
        time.sleep(0.4)
    return rows


# ---------------------------------------------------------------- iNaturalist
def inat(cfg, out: Path):
    obs, id_above = [], 0
    for grade in ("research", "needs_id,casual"):
        id_above = 0
        while len(obs) < 3 * MAX_RECORDINGS:
            r = _get("https://api.inaturalist.org/v1/observations",
                     params={"taxon_name": cfg["sci"], "sounds": "true", "quality_grade": grade,
                             "per_page": 200, "order_by": "id", "order": "asc", "id_above": id_above})
            res = r.json().get("results", [])
            if not res:
                break
            obs += res; id_above = res[-1]["id"]; time.sleep(1.2)
        if len(obs) >= MAX_RECORDINGS:
            break
    (out / "observations.json").write_text(json.dumps(obs, indent=1))
    rows = []
    for o in obs:
        for s in o.get("sounds", []):
            if len(rows) >= MAX_RECORDINGS:
                break
            url = s.get("file_url")
            if not url:
                continue
            ext = Path(url.split("?")[0]).suffix.lower() or ".mp3"
            dst = out / f"iNat{s['id']}{ext}"
            if _fetch(url, dst):
                loc = (o.get("geojson") or {}).get("coordinates") or [None, None]
                rows.append(dict(source="inat", source_id=s["id"], recordist=(o.get("user") or {}).get("login", ""),
                                 date=o.get("observed_on", ""), lat=loc[1], lon=loc[0], place=o.get("place_guess", ""),
                                 license=s.get("license_code") or "", quality=o.get("quality_grade", ""),
                                 url=o.get("uri", ""), file=dst.name))
            time.sleep(0.3)
    return rows


# ---------------------------------------------------------------- Observation.org
def obs(cfg, out: Path):
    m = _get("https://api.gbif.org/v1/species/match", params={"name": cfg["sci"]}).json()
    key = m["usageKey"]
    occ, off = [], 0
    while True:
        r = _get("https://api.gbif.org/v1/occurrence/search",
                 params={"taxonKey": key, "datasetKey": OBS_DATASET, "mediaType": "Sound", "limit": 300, "offset": off})
        d = r.json(); occ += d["results"]; off += 300
        if d.get("endOfRecords", True) or off >= 3000:
            break
        time.sleep(0.5)
    rows = []
    for o in occ:
        oid = (o.get("occurrenceID") or "").rstrip("/").split("/")[-1]
        if not oid.isdigit() or len(rows) >= MAX_RECORDINGS:
            continue
        r = _get(f"https://observation.org/api/v1/observations/{oid}/")
        if r is None:
            continue
        det = r.json(); time.sleep(0.5)
        for url in det.get("sounds", []):
            ext = Path(url).suffix.lower() or ".mp3"
            dst = out / f"OBS{Path(url).stem}{ext}"
            if _fetch(url, dst):
                pt = (det.get("point") or {}).get("coordinates") or [None, None]
                rows.append(dict(source="obs", source_id=Path(url).stem, recordist=str(det.get("user", o.get("recordedBy", ""))),
                                 date=det.get("date", ""), lat=pt[1], lon=pt[0], place=o.get("country", ""),
                                 license=next((mm.get("license", "") for mm in o.get("media", []) if mm.get("type") == "Sound"), ""),
                                 quality="", url=o.get("occurrenceID", ""), file=dst.name))
    return rows


PORTAL = {"xc": xc, "inat": inat, "obs": obs}

if __name__ == "__main__":
    splits = list(SPLITS) if sys.argv[1] == "all" else [sys.argv[1]]
    names = sys.argv[2:] or list(SPECIES)
    for split in splits:
        for name in names:
            out = DATA[split] / "raw" / name; out.mkdir(parents=True, exist_ok=True)
            if (out / "metadata.csv").exists() and not os.environ.get("REDO"):
                print(f"[skip] {split}/{name}", flush=True); continue
            print(f"--- {split} · {SPLITS[split]} · {name} ---", flush=True)
            rows = PORTAL[SPLITS[split]](SPECIES[name], out)
            _write(rows, out)
            print(f"    {len(rows)} Dateien", flush=True)
