"""Liest die WP-Ordner aus repos.json. Ein WP führt entweder eine Phase im Kopf oder Aufwand und Status."""
import collections
import re

import taskqueue as J

WP_ID = re.compile(r"^WP-(?:[A-Za-z]+-)?\d+")
PHASE = re.compile(r"^- Phase: (\w+)(?: \(seit ([0-9T:-]+)\))?", re.M)
EFFORT = re.compile(r"\*\*Aufwand:\*\*\s*([^·\n]*)")
STATUS = re.compile(r"\*\*Status:\*\*\s*([^·\n]*)")
TITLE_HEAD = re.compile(r"^#\s*WP-\S+\s*[·:]?\s*")


def wp_id(filename: str) -> str:
    m = WP_ID.match(filename)
    return m.group(0) if m else filename.rsplit(".", 1)[0]


def _natural(text: str) -> list:
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", text)]


def phase_status(cache: dict) -> list[dict]:
    """Die Karte „Angefangene Work-Packages“: nur WPs mit Phase-Zeile, Tasks zählen ab Beginn der Phase."""
    rows = []
    for repo in J.active_repos():
        wps = {}
        for area in repo.cfg.get("work_packages", []):
            for f in sorted((repo.root / area["path"] / "open").glob("WP-*.md")):
                text = f.read_text()
                m = PHASE.search(text)
                if m:
                    title = text.split("\n", 1)[0].lstrip("# ")
                    name = wp_id(f.name)
                    wps[name] = {"wp": name, "repo": repo.name, "title": title.split(":", 1)[-1].strip(), "phase": m.group(1),
                                 "since": m.group(2) or "", "open": 0, "running": 0, "done": 0, "failed": 0}
        if not wps:
            continue
        for state in J.STATES:
            for path in repo.dir(state).glob("*.json"):
                cache_key = (repo.name, state, path.name)
                if cache_key not in cache:
                    j = J.read_json(path, {})
                    cache[cache_key] = (j.get("work_package"), j.get("finished_at") or "")
                wp, finished = cache[cache_key]
                w = wps.get(wp)
                if w and (state in ("open", "running") or finished >= w["since"]):
                    w[state] += 1
        for w in wps.values():
            if w["phase"] != "lauf":
                w["status"] = {"plan": "Planung (Claude)", "review": "Review (Claude)", "owner": "Owner-Blick", "finish": "Finish (Claude)"}.get(w["phase"], w["phase"])
            elif w["open"] or w["running"]:
                w["status"] = "läuft"
            else:
                w["status"] = "Fehler, Review fällig" if w["failed"] else "Review fällig"
        rows += wps.values()
    if len(cache) > 20000:
        cache.clear()
    return rows


def overview(repo_name: str) -> dict:
    """Die Zahlen für den Reiter eines Repos: WPs je Bereich und die Tasks dazu."""
    repo = J.repos()[repo_name]
    tasks = collections.Counter()
    per_wp = collections.defaultdict(collections.Counter)
    gpu_s = 0.0
    for state in J.ALL_STATES:
        for job in J.jobs_in(state, repo_name):
            tasks[state] += 1
            per_wp[job.get("work_package")][state] += 1
            if state in ("done", "failed") and (job.get("resources") or {}).get("vram_gb", 0) > 0:
                gpu_s += job.get("duration_s") or 0
    areas, rows = [], []
    for area in repo.cfg.get("work_packages", []):
        base = repo.root / area["path"]
        files = sorted((base / "open").glob("WP-*.md"))
        areas.append({"label": area["label"], "path": area["path"], "open": len(files), "done": len(list((base / "done").glob("WP-*.md")))})
        for f in files:
            text = f.read_text(errors="replace")
            name = wp_id(f.name)
            effort, status = EFFORT.search(text), STATUS.search(text)
            rows.append({"wp": name, "area": area["label"], "title": TITLE_HEAD.sub("", text.split("\n", 1)[0]).strip(),
                         "effort": effort.group(1).strip() if effort else "", "status": status.group(1).strip() if status else "",
                         "tasks": {s: per_wp[name][s] for s in J.ALL_STATES}})
    rows.sort(key=lambda r: _natural(r["wp"]))
    return {"label": repo.label, "areas": areas, "open": sum(a["open"] for a in areas), "done": sum(a["done"] for a in areas),
            "tasks": {s: tasks[s] for s in J.ALL_STATES}, "gpu_hours": round(gpu_s / 3600, 1), "rows": rows}
