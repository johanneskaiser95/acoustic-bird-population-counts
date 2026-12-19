#!/usr/bin/env python3
"""Task für einen Rechner, der von außen nicht erreichbar ist (hosts.json: mode pull). Der Worker dort holt sich die Arbeit.
Er darf nur outbox/ lesen und nur inbox/ schreiben (worker/gate.sh): Eingaben werden hier hineinverlinkt, Ergebnisse
kommen erst ins Repo, wenn sie zu den Mustern des Tasks passen. Jeder Exit-Code außer 0 schickt den Task zurück auf den PC.
SIGTERM ohne <id>.cancel heißt, der PC fährt herunter: Der Task bleibt beim Worker, der nächste Aufruf hängt sich wieder an.
Aufruf: pull.py <host> <remote-json> <befehl...>; das aktuelle Verzeichnis ist die Wurzel des Repos."""
import fnmatch
import glob
import json
import os
import shlex
import shutil
import signal
import sys
import time
from pathlib import Path
import taskqueue as J

POLL_S = 10
HEARTBEAT_DEAD_S = float(os.environ.get("PULL_DEAD_S", 21600))     # so lange ohne Lebenszeichen, dann gilt der Worker als weg; ein Aussetzer kostet kein Training
CLAIM_S = 900              # so lange darf er brauchen, um den Task anzunehmen


def export(patterns: list[str], dest: Path) -> None:
    for pat in patterns:
        for p in map(Path, glob.glob(pat, recursive=True)):
            for f in ([p] if p.is_file() else [x for x in p.rglob("*") if x.is_file()]):
                t = dest / f
                t.parent.mkdir(parents=True, exist_ok=True)
                if not t.exists():
                    os.link(f, t)


def allowed(rel: str, patterns: list[str]) -> bool:
    return ".." not in Path(rel).parts and any(fnmatch.fnmatch(rel, p) or fnmatch.fnmatch(rel, p.rstrip("/") + "/*") for p in patterns)


def collect(src: Path, patterns: list[str], marker: str | None) -> int:
    """nach Mustern ins Repo, die Fertig-Marke zuletzt; alles andere bleibt liegen und wird gelöscht"""
    files = sorted((f for f in src.rglob("*") if f.is_file() and not f.is_symlink()), key=lambda f: f.name == marker)
    n = 0
    for f in files:
        rel = str(f.relative_to(src))
        if not allowed(rel, patterns):
            print(f"nicht übernommen: {rel}", flush=True)
            continue
        Path(rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(f, rel)
        n += 1
    return n


def main() -> int:
    host, spec, cmd = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3:]
    cfg = J.read_json(J.CONFIG / "hosts.json", {})[host]
    repo = J.repos()[spec["repo"]]
    base = repo.tasks / "pull" / host
    job_id = os.environ["COMPUTE_JOB_ID"]
    box, inbox, pending = base / "outbox" / job_id, base / "inbox" / job_id, base / "outbox/pending" / f"{job_id}.json"
    cancel = base / "outbox/pending" / f"{job_id}.cancel"
    parked = False

    def term(*_) -> None:
        nonlocal parked
        parked = not cancel.exists()
        sys.exit(143)

    signal.signal(signal.SIGTERM, term)

    def clean() -> None:
        pending.unlink(missing_ok=True)
        shutil.rmtree(box, ignore_errors=True)
        shutil.rmtree(inbox, ignore_errors=True)
        cancel.unlink(missing_ok=True)

    attach = pending.exists() or (inbox / "state.json").exists()
    if not attach:
        clean()
    try:
        export(spec.get("push") or [], box / "files")
        line = shlex.join(cmd)
        for local, there in cfg["paths"].items():
            line = line.replace(local, there)
        for old, new in spec.get("sub") or []:   # etwa eine größere Batch auf einer größeren GPU
            line = line.replace(old, new)
        J.write_json(pending, {"id": job_id, "line": line, "pull": spec.get("pull") or [], "env": spec.get("env") or [], "vram_gb": spec.get("vram_gb", 0),
                                 "priority": spec.get("priority", 0), "timeout_s": spec.get("timeout_s")})
        print(f"wartet auf {host}", flush=True)
        t0, seen = time.time(), (inbox / "log.txt").stat().st_size if (inbox / "log.txt").exists() else 0
        while True:
            log = inbox / "log.txt"
            cfg = J.read_json(J.CONFIG / "hosts.json", {}).get(host, {})
            (base / "outbox/pending/_limit.txt").write_text(str(cfg.get("max_jobs", 1)))
            (base / "outbox/pending/_foreign.txt").write_text(str(cfg.get("foreign_jobs", 0)))
            if log.exists():
                data = log.read_bytes()
                sys.stdout.write(data[seen:].decode(errors="replace"))
                sys.stdout.flush()
                seen = max(seen, len(data))
            state = J.read_json(inbox / "state.json", {})
            if "rc" in state:
                break
            hb = base / "inbox/_worker.json"
            seen_at = hb.stat().st_mtime if hb.exists() else 0
            if time.time() - max(seen_at, t0) > HEARTBEAT_DEAD_S:
                print(f"{host} meldet sich nicht mehr", flush=True)
                return 75
            beat = J.read_json(hb, {})
            known = job_id in (beat.get("running") or []) or job_id in (beat.get("queued") or [])
            if seen_at > t0 and not known and "claimed" not in state and time.time() - t0 > CLAIM_S:
                print(f"{host} nimmt den Task nicht an", flush=True)
                return 75
            time.sleep(POLL_S)
        J.write_json(repo.logs / f"{job_id}.peak", {k: state[k] for k in ("ram_gb", "vram_gb") if k in state})
        if state["rc"]:
            return state["rc"]
        n = collect(inbox / "files", spec.get("pull") or [], spec.get("marker"))
        print(f"{n} Dateien übernommen · GPU {state.get('gpu')} · Eingaben {state.get('input_s')} s · Ausgaben {state.get('output_s')} s", flush=True)
        return 0
    finally:
        if not parked:
            clean()


if __name__ == "__main__":
    sys.exit(main())
