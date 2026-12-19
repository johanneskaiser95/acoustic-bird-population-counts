"""Warteschlange je Repo. Ein Task ist eine JSON-Datei, sein Zustand der Ordner, in dem sie liegt."""
import argparse
import datetime
import functools
import json
import os
import re
import secrets
import subprocess
import sys
import time
from pathlib import Path

HOME = Path(__file__).resolve().parents[1]
CONFIG = Path(os.environ.get("SCHEDULER_CONFIG", HOME / "config"))
STATE = Path(os.environ.get("SCHEDULER_STATE", HOME / "state"))
STATES = ("open", "running", "done", "failed")
ALL_STATES = ("draft",) + STATES
VALID_ID = re.compile(r"^[A-Za-z0-9_.-]+$")
BROKEN_AFTER_S = 10


def now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


class Repo:
    def __init__(self, name: str, cfg: dict):
        self.name, self.cfg = name, cfg
        self.root = Path(cfg["path"]).expanduser()
        self.tasks = self.root / cfg.get("tasks", "compute_tasks")
        self.logs = self.tasks / "logs"
        self.stats = self.tasks / "stats.json"
        self.priority = cfg.get("priority", 0)
        self.auto_release = cfg.get("auto_release", True)
        self.label = cfg.get("label", name)

    def dir(self, state: str) -> Path:
        return self.tasks / state


_stamp, _repos, _known = None, {}, {}


def config() -> dict:
    return read_json(CONFIG / "repos.json", {}) or {}


def repos() -> dict[str, Repo]:
    """Wird wie budget.json im Betrieb neu gelesen; eine halb gespeicherte Datei lässt den letzten guten Stand stehen."""
    global _stamp, _repos
    try:
        stamp = (CONFIG / "repos.json").stat().st_mtime_ns
    except FileNotFoundError:
        return _repos
    if stamp != _stamp:
        data = config()
        if data.get("repos"):
            _repos = {n: Repo(n, c) for n, c in data["repos"].items()}
            _known.update(_repos)
            _stamp = stamp
    return _repos


def active_repos(name: str | None = None) -> list[Repo]:
    """Ein Repo ohne Task-Ordner ist noch nicht angebunden und wird übersprungen, nicht angelegt."""
    return [r for n, r in repos().items() if r.tasks.is_dir() and (name is None or n == name)]


def repo_of(job: dict) -> Repo:
    """Auch aus repos.json entfernte Repos bleiben bekannt, damit ihre laufenden Tasks sauber enden."""
    repos()
    return _known[job["repo"]]


def key(job: dict) -> str:
    return f"{job['repo']}/{job['id']}"


def job_types(repo: str) -> dict:
    return {**read_json(CONFIG / "job_types.json", {}), **read_json(repos()[repo].tasks / "job_types.json", {})}


def find(job_id: str, repo: str | None = None) -> tuple[str, Path] | tuple[None, None]:
    for r in active_repos(repo):
        for state in ALL_STATES:
            p = r.dir(state) / f"{job_id}.json"
            if p.exists():
                return state, p
    return None, None


def _tagged(job: dict, state: str, repo: Repo) -> dict:
    job["state"], job["repo"] = state, repo.name
    return job


def load(job_id: str, repo: str | None = None) -> dict | None:
    for r in active_repos(repo):
        for state in ALL_STATES:
            job = read_json(r.dir(state) / f"{job_id}.json")
            if job is not None:
                return _tagged(job, state, r)
    return None


def jobs_in(state: str, repo: str | None = None) -> list[dict]:
    out = []
    for r in active_repos(repo):
        for p in sorted(r.dir(state).glob("*.json")):
            job = read_json(p)
            if job:
                job.setdefault("id", p.stem)        # von Hand abgelegte Entwürfe tragen noch keine ID
                out.append(_tagged(job, state, r))
    return out


def _clean(job: dict) -> dict:
    return {k: v for k, v in job.items() if k not in ("state", "repo")}


def save(job: dict) -> None:
    write_json(repo_of(job).dir(job["state"]) / f"{job['id']}.json", _clean(job))


def move(job: dict, dst: str) -> None:
    r, src = repo_of(job), job.get("state")
    write_json(r.dir(dst) / f"{job['id']}.json", _clean(job))
    if src and src != dst:
        (r.dir(src) / f"{job['id']}.json").unlink(missing_ok=True)


def stats_key(job_type: str, script: str | None) -> str:
    return f"{job_type}:{Path(script).stem}" if script else job_type


def learned(stats_id: str, repo: str) -> dict:
    s = read_json(repos()[repo].stats, {}).get(stats_id)
    if not s or not s.get("ram_peak_gb"):
        return {}
    return {"ram_gb": round(max(s["ram_peak_gb"]) * 1.15 + 0.5, 1),
            "vram_gb": round(max(s["vram_peak_gb"]) + 0.5, 1) if max(s["vram_peak_gb"]) > 0 else 0}


def build_cmd(template: list[str], script: str | None, command: str | None, args: list[str], repo: Repo) -> list[str]:
    extra = {k: str(Path(v).expanduser()) for k, v in repo.cfg.get("vars", {}).items()}
    values = {**extra, "root": str(repo.root), "script": script or "", "command": command or ""}
    cmd = []
    for part in template:
        if part == "*args":
            cmd += args
        else:
            cmd.append(part.format(**values))
    return cmd


def complete(raw: dict, job_id: str, repo: Repo) -> dict:
    """Macht aus den Feldern in TASKS.md einen startbaren Task: Befehl bauen, Ressourcen zusammenführen."""
    if not VALID_ID.match(job_id):
        raise ValueError(f"Ungültige ID {job_id}, erlaubt sind A-Z a-z 0-9 _ . -")
    types = job_types(repo.name)
    job_type = raw.get("type")
    if job_type not in types:
        raise ValueError(f"Unbekannter Job-Typ {job_type}, verfügbar: {sorted(types)}")
    spec, script = types[job_type], raw.get("script")
    if script and not Path(script).is_absolute():
        script = str(repo.root / script)
    stats_id = stats_key(job_type, script)
    res = {**spec["resources"], **learned(stats_id, repo.name), **(raw.get("resources") or {})}
    if res.get("vram_gb", 0) > 0:
        res["kind"] = "gpu"
    return {
        "id": job_id,
        "type": job_type,
        "title": raw.get("title") or job_type,
        "work_package": raw.get("work_package"),
        "created_by": raw.get("created_by") or os.environ.get("COMPUTE_AGENT", "unknown"),
        "created_at": raw.get("created_at") or now(),
        "cwd": raw.get("cwd", "."),
        "cmd": build_cmd(spec["cmd"], script, raw.get("command"), list(raw.get("args") or []), repo),
        "stats_key": stats_id,
        "resources": res,
        "depends_on": list(raw.get("depends_on") or []),
        "priority": raw.get("priority", 0),
        "outputs": list(raw.get("outputs") or []),
        "retries": 0,
        **({"remote": raw["remote"]} if raw.get("remote") else {}),
    }


def submit(job_type: str, args: list[str] | None = None, script: str | None = None, command: str | None = None,
           title: str = "", work_package: str | None = None, depends_on: list[str] | None = None,
           resources: dict | None = None, priority: int = 0, cwd: str = ".", created_by: str | None = None,
           outputs: list[str] | None = None, start: bool = True, repo: str | None = None) -> str:
    if repo not in repos():
        raise ValueError(f"Unbekanntes Repo {repo}, verfügbar: {sorted(repos())}")
    r = repos()[repo]
    if not r.tasks.is_dir():
        raise ValueError(f"{r.tasks} fehlt, das Repo ist noch nicht angebunden")
    for dep in depends_on or []:
        if not find(dep, repo)[1]:
            raise ValueError(f"Abhängigkeit {dep} existiert nicht")
    job_id = ""
    while not job_id or find(job_id, repo)[1]:
        job_id = f"{datetime.datetime.now():%Y%m%d-%H%M%S}-{job_type}-{secrets.token_hex(3)}"
    job = complete({"type": job_type, "args": args, "script": script, "command": command, "title": title,
                    "work_package": work_package, "depends_on": depends_on, "resources": resources, "priority": priority,
                    "cwd": cwd, "created_by": created_by, "outputs": outputs}, job_id, r)
    state = "open" if r.auto_release else "draft"
    write_json(r.dir(state) / f"{job_id}.json", job)
    if start and state == "open":
        ensure_scheduler()
    return job_id


def _fail_file(path: Path, repo: Repo, error: str, raw: dict | None = None) -> None:
    job_id = path.stem
    job = {**(raw or {}), "id": job_id, "title": (raw or {}).get("title") or job_id, "error": error, "finished_at": now(),
           "resources": (raw or {}).get("resources") or {}, "depends_on": (raw or {}).get("depends_on") or []}
    write_json(repo.dir("failed") / f"{job_id}.json", job)
    path.unlink(missing_ok=True)


def complete_open() -> None:
    """Holt von Hand abgelegte Tasks ab. Unlesbares wartet kurz, es könnte gerade noch geschrieben werden."""
    for r in active_repos():
        for p in sorted(r.dir("open").glob("*.json")):
            raw = read_json(p)
            if raw is None:
                if time.time() - p.stat().st_mtime > BROKEN_AFTER_S:
                    _fail_file(p, r, "kein gültiges JSON")
                continue
            if raw.get("cmd") and raw.get("id") == p.stem:
                continue
            try:
                write_json(p, complete(raw, p.stem, r))
            except (ValueError, KeyError) as e:
                _fail_file(p, r, str(e), raw if isinstance(raw, dict) else None)


def release(repo: str, ids: list[str] | None = None, wp: str | None = None, start: bool = True) -> list[str]:
    """Gibt Entwürfe frei. Eine Abhängigkeit, die noch in draft/ liegt, hält den Task nur zurück, also ist die Reihenfolge egal."""
    r, moved = repos()[repo], []
    for p in sorted(r.dir("draft").glob("*.json")):
        raw = read_json(p)
        if raw is None or not (p.stem in (ids or []) or (wp and raw.get("work_package") == wp)):
            continue
        try:
            job = raw if raw.get("cmd") and raw.get("id") == p.stem else complete(raw, p.stem, r)
        except (ValueError, KeyError) as e:
            _fail_file(p, r, str(e), raw)
            continue
        write_json(r.dir("open") / f"{p.stem}.json", job)
        p.unlink()
        moved.append(p.stem)
    if moved and start:
        ensure_scheduler()
    return moved


def ensure_scheduler() -> None:
    if not os.environ.get("SCHEDULER_NO_AUTOSTART"):
        subprocess.run([str(HOME / "scheduler.sh"), "start", "--quiet"], cwd=HOME, check=False)


def wait(job_ids: list[str], poll: float = 5.0, timeout: float | None = None, repo: str | None = None) -> dict[str, str]:
    t0 = time.time()
    while True:
        states = {j: (find(j, repo)[0] or "missing") for j in job_ids}
        if all(s in ("done", "failed", "missing") for s in states.values()):
            return states
        if timeout and time.time() - t0 > timeout:
            return states
        time.sleep(poll)


def cancel(job_id: str, repo: str | None = None) -> str:
    job = load(job_id, repo)
    if not job:
        return "missing"
    if job["state"] in ("draft", "open"):
        job.update(finished_at=now(), error="cancelled")
        move(job, "failed")
        return "cancelled"
    if job["state"] == "running":
        (repo_of(job).dir("running") / f"{job_id}.cancel").touch()
        return "cancel requested"
    return job["state"]


def fmt_res(r: dict) -> str:
    return f"{r.get('kind', '?')} RAM {r.get('ram_gb', 0):g}G VRAM {r.get('vram_gb', 0):g}G thr {r.get('cpu_threads', 0)}"


def status(limit: int = 8, repo: str | None = None) -> None:
    for state in ALL_STATES:
        jobs = jobs_in(state, repo)
        total = len(jobs)
        if state in ("done", "failed"):
            jobs = sorted(jobs, key=lambda j: j.get("finished_at", ""))[-limit:]
        print(f"== {state} ({total})")
        for j in jobs:
            extra = ""
            res = j.get("resources", {})
            if state == "running":
                extra = f" seit {j.get('started_at', '?')[11:]} peak RAM {j.get('peak_ram_gb', 0):g}G VRAM {j.get('peak_vram_gb', 0):g}G"
            elif state in ("open", "draft"):
                extra = f" wartet auf {j['depends_on']}" if j.get("depends_on") else ""
            elif state == "done":
                extra = f" {j.get('duration_s', 0):.0f}s peak RAM {j.get('peak_ram_gb', 0):g}G VRAM {j.get('peak_vram_gb', 0):g}G"
            else:
                extra = f" {j.get('error', '')[:80]}"
            print(f"  {j['repo'][:12]:12} {j['id']}  {str(j.get('title', ''))[:40]:40} {fmt_res(res)}{extra}")


def bind(name: str) -> dict:
    """Die Queue-API, fest auf ein Repo gesetzt. So bleiben Aufrufer unverändert, die früher ein lokales jobs.py importierten."""
    r = repos()[name]
    bound = {f.__name__: functools.partial(f, repo=name) for f in (find, load, jobs_in, submit, wait, cancel, status, job_types)}
    return {**bound, "ROOT": r.root, "JOBS": r.tasks, "LOGS": r.logs, "STATS": r.stats, "STATES": STATES,
            "learned": lambda stats_id: learned(stats_id, name), "now": now, "read_json": read_json, "write_json": write_json,
            "move": move, "stats_key": stats_key, "fmt_res": fmt_res, "ensure_scheduler": ensure_scheduler}


def main(repo: str | None = None) -> None:
    p = argparse.ArgumentParser(description="Compute-Tasks anlegen, freigeben, beobachten, abbrechen")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit", help="Task anlegen; Argumente für das Skript nach --")
    s.add_argument("type")
    s.add_argument("--repo", default=repo)
    s.add_argument("--script")
    s.add_argument("--command", help="für Typ shell")
    s.add_argument("--title", default="")
    s.add_argument("--wp")
    s.add_argument("--after", nargs="*", default=[], help="Task-IDs, die vorher fertig sein müssen")
    s.add_argument("--ram", type=float)
    s.add_argument("--vram", type=float)
    s.add_argument("--threads", type=int)
    s.add_argument("--timeout", type=int)
    s.add_argument("--priority", type=int, default=0)
    s.add_argument("--output", nargs="*", default=[])
    s.add_argument("--by", help="Wer legt den Task an (Agent/Session)")
    s.add_argument("--no-start", action="store_true")
    r = sub.add_parser("release", help="Entwürfe aus draft/ freigeben")
    r.add_argument("ids", nargs="*")
    r.add_argument("--repo", default=repo)
    r.add_argument("--wp")
    st = sub.add_parser("queue")
    st.add_argument("--repo", default=repo)
    sh = sub.add_parser("show")
    sh.add_argument("id")
    sh.add_argument("--repo", default=repo)
    w = sub.add_parser("wait")
    w.add_argument("ids", nargs="+")
    w.add_argument("--timeout", type=float)
    w.add_argument("--repo", default=repo)
    c = sub.add_parser("cancel")
    c.add_argument("id")
    c.add_argument("--repo", default=repo)
    t = sub.add_parser("types")
    t.add_argument("--repo", default=repo)
    sub.add_parser("backends", help="intern: Dashboard-Dienste der Repos")
    sub.add_parser("dashboard-url", help="intern")
    argv = sys.argv[1:]
    if argv[:1] == ["status"]:
        argv[0] = "queue"
    script_args = []
    if "--" in argv:
        i = argv.index("--")
        argv, script_args = argv[:i], argv[i + 1:]
    a = p.parse_args(argv)

    if a.cmd == "submit":
        if not a.repo:
            p.error("submit braucht --repo")
        res = {k: v for k, v in {"ram_gb": a.ram, "vram_gb": a.vram, "cpu_threads": a.threads,
                                 "timeout_s": a.timeout}.items() if v is not None}
        print(submit(a.type, script_args, a.script, a.command, a.title, a.wp, a.after, res, a.priority,
                     created_by=a.by, outputs=a.output, start=not a.no_start, repo=a.repo))
    elif a.cmd == "release":
        if not a.repo or not (a.ids or a.wp):
            p.error("release braucht --repo und IDs oder --wp")
        print("\n".join(release(a.repo, a.ids, a.wp)) or "nichts freigegeben")
    elif a.cmd == "queue":
        status(repo=a.repo)
    elif a.cmd == "show":
        job = load(a.id, a.repo)
        print(json.dumps(job, indent=2, ensure_ascii=False) if job else "missing")
        log = repo_of(job).logs / f"{a.id}.log" if job else None
        if log and log.exists():
            print("--- log (Ende) ---")
            print(log.read_text(errors="replace")[-3000:])
    elif a.cmd == "wait":
        states = wait(a.ids, timeout=a.timeout, repo=a.repo)
        print(json.dumps(states, indent=2))
        sys.exit(0 if all(s == "done" for s in states.values()) else 1)
    elif a.cmd == "cancel":
        print(cancel(a.id, a.repo))
    elif a.cmd == "types":
        names = [a.repo] if a.repo else list(repos())
        for name in names:
            print(f"== {name}")
            for t_name, t_spec in job_types(name).items():
                print(f"{t_name:20} {fmt_res(t_spec['resources'])}  {t_spec['description']}")
    elif a.cmd == "backends":
        for r_ in repos().values():
            backend = r_.cfg.get("dashboard_backend")
            if backend and backend.get("start") and r_.root.is_dir():
                print(f"{r_.name}\t{r_.root}\t{backend['start']}")
    elif a.cmd == "dashboard-url":
        d = config().get("dashboard", {})
        print(f"http://{d.get('host', '127.0.0.1')}:{d.get('port', 8090)}/")


if __name__ == "__main__":
    main()
