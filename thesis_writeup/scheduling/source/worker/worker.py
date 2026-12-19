#!/usr/bin/env python3
"""Läuft im Uni-Container, nur Standardbibliothek. Holt Tasks vom PC, rechnet auf freien GPUs und schickt die Ergebnisse zurück.
Gegenstück auf dem PC: source/pull.py. Der PC darf jederzeit aus sein: Jeder Schritt steht als Datei in box/<id>/ (staged, final.json,
delivered), gerechnet wird, was schon geholt ist, und Ergebnisse warten, bis er wieder da ist."""
import glob
import json
import os
import shlex
import shutil
import signal
import subprocess
import threading
import time
import traceback
from pathlib import Path

C = Path.home() / "compute"
REPO, BOX, PENDING = C / "bird_population", C / "box", C / "pending"
RSYNC = [str(C / "venv/bin/rsync"), "-a", "-e", "ssh -F " + str(Path.home() / ".ssh/config") + " -o ConnectTimeout=20 -o ServerAliveInterval=20 -o ServerAliveCountMax=3"]
PC = "pcworker"
BASE = "projects/bird_population/compute_tasks/pull/uni"
OUT, IN = "", ""      # leer: Anmeldung über gate.sh, dort sind outbox/ und inbox/ die Wurzel; sonst (Tailscale SSH auf dem PC) die vollen Pfade
MAX_GPUS = int(os.environ.get("WORKER_MAX_GPUS", 8))      # Die Grenze setzt max_jobs in hosts.json auf dem PC, ohne Neustart
FREE_MIB, FREE_UTIL = 2048, 10
PER_GPU, MARGIN_MIB, TYPICAL_GB = 2, 10240, 14     # Zweiter Job auf einer GPU nur, wenn Platz bleibt; GPUs anderer Nutzer nur bis foreign_jobs aus hosts.json
TICK_S = float(os.environ.get("WORKER_TICK_S", 15))
CONTROL_S, STAGE_FAILS = 90, 5      # Steuerdateien dürfen den Takt nicht aufhalten, wenn der PC aus ist
running: dict[str, dict] = {}
busy = {"stage": False, "deliver": False}
fails: dict[str, int] = {}
last_error = 0.0
lock = threading.Lock()


def rsync(*args: str, tries: int = 1, limit: float | None = None) -> bool:
    global last_error
    for i in range(tries):
        p = subprocess.Popen([*RSYNC, *args], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, start_new_session=True)
        try:
            err = p.communicate(timeout=limit)[1]
            if p.returncode == 0:
                return True
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            err = p.communicate()[1] + " Zeitüberschreitung"
        if time.time() - last_error > 300:      # eine Nacht ohne PC soll das Log nicht füllen
            last_error = time.time()
            print(time.strftime("%H:%M:%S"), "rsync", p.returncode, " ".join(args)[:120], err.strip()[-300:], flush=True)
        if i + 1 < tries:
            time.sleep(10 * (i + 1))
    return False


def gpus() -> list[dict]:
    f = ["index", "name", "utilization.gpu", "memory.used", "memory.total", "temperature.gpu", "power.draw"]
    out = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(f)}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    rows = []
    for line in out.strip().splitlines():
        v = [x.strip() for x in line.split(",")]
        if len(v) == len(f):
            rows.append({"index": int(v[0]), "name": v[1], "util": float(v[2]), "used": float(v[3]), "total": float(v[4]),
                         "temp": float(v[5]), "power": float(v[6]) if v[6][0].isdigit() else None})
    return rows


def place(rows: list[dict], need_gb: float) -> tuple[int, bool] | None:
    """erst eine leere GPU, sonst eine, auf der nur ein Job von uns läuft und genug Speicher frei bleibt. Der erste Job
    kann noch beim Laden sein, darum zählt mindestens seine Buchung. Zuletzt, falls erlaubt, je ein Job neben fremden Jobs,
    die wenigst ausgelastete GPU zuerst. Rückgabe: GPU und ob sie von anderen belegt ist."""
    with lock:
        jobs = [(j["gpu"], j.get("need", 0.0)) for j in running.values()]
        foreign = {j["gpu"] for j in running.values() if j.get("foreign")}
    for g in rows:
        if g["index"] not in {i for i, _ in jobs} and g["used"] < FREE_MIB and g["util"] < FREE_UTIL:
            return g["index"], False
    for g in rows:
        here = [n for i, n in jobs if i == g["index"]]
        if g["index"] not in foreign and 0 < len(here) < PER_GPU and g["total"] - max(g["used"], sum(here) * 1024) >= need_gb * 1024 + MARGIN_MIB:
            return g["index"], False
    if len(foreign) < foreign_limit():
        for g in sorted(rows, key=lambda g: (g["util"], g["used"])):
            if g["index"] not in {i for i, _ in jobs} and g["total"] - g["used"] >= need_gb * 1024 + MARGIN_MIB:
                return g["index"], True
    return None


def free_slots(rows: list[dict]) -> int:
    with lock:
        counts = [j["gpu"] for j in running.values()]
    n = sum(1 for g in rows if g["index"] not in counts and g["used"] < FREE_MIB and g["util"] < FREE_UTIL)
    with lock:
        needs = {i: sum(j.get("need", 0.0) for j in running.values() if j["gpu"] == i) for i in counts}
    n += sum(1 for g in rows if counts.count(g["index"]) == 1 and g["total"] - max(g["used"], needs[g["index"]] * 1024) >= TYPICAL_GB * 1024 + MARGIN_MIB)
    return n


def ordered() -> list[dict]:
    specs = []
    for p in PENDING.glob("*.json"):
        try:
            specs.append(json.loads(p.read_text()))
        except ValueError:
            pass
    return sorted(specs, key=lambda x: (-x.get("priority", 0), x["id"]))


def finish(job_id: str, **final) -> None:
    (BOX / job_id / "final.json").write_text(json.dumps(final))


def stage_pass() -> None:
    """Eingaben im Voraus holen, damit die Warteschlange auch ohne PC weiterläuft"""
    try:
        for spec in ordered():
            job_id = spec["id"]
            d = BOX / job_id
            if (d / "staged").exists() or (d / "final.json").exists():
                continue
            (d / "files").mkdir(parents=True, exist_ok=True)
            REPO.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            if rsync("--relative", f"{BOX}/./{job_id}/files/", f"{PC}:{IN or '.'}", tries=2) and rsync(f"{PC}:{OUT}{job_id}/files/", f"{REPO}/", tries=2):
                (d / "staged").write_text(str(round(time.time() - t0)))
                fails.pop(job_id, None)
                continue
            fails[job_id] = fails.get(job_id, 0) + 1
            if fails[job_id] >= STAGE_FAILS:
                (d / "log.txt").write_text("Eingaben nicht geholt\n")
                finish(job_id, rc=70, gpu=None)
            return
    except Exception:
        traceback.print_exc()
    finally:
        busy["stage"] = False


def deliver_pass() -> None:
    """Ergebnisse vor dem Zustand: Der PC übernimmt erst, wenn state.json da ist"""
    try:
        for f in sorted(BOX.glob("*/final.json")):
            d, job_id = f.parent, f.parent.name
            if (d / "delivered").exists():
                continue
            final = json.loads(f.read_text())
            t0 = time.time()
            if final["rc"] == 0 and not rsync(f"--files-from={d / 'files.txt'}", f"{REPO}/", f"{PC}:{IN}{job_id}/files/", tries=2):
                return
            if (d / "log.txt").exists() and not rsync("--relative", f"{BOX}/./{job_id}/log.txt", f"{PC}:{IN or '.'}", tries=2):
                return
            (d / "state.json").write_text(json.dumps({**final, "output_s": round(time.time() - t0)}))
            if not rsync("--relative", f"{BOX}/./{job_id}/state.json", f"{PC}:{IN or '.'}", tries=2):
                return
            (d / "delivered").touch()
    except Exception:
        traceback.print_exc()
    finally:
        busy["deliver"] = False


def run_job(spec: dict, gpu: int) -> None:
    job_id = spec["id"]
    d = BOX / job_id
    log = d / "log.txt"
    input_s = int((d / "staged").read_text() or 0)
    line = spec["line"].replace("CUDA_VISIBLE_DEVICES=0", f"CUDA_VISIBLE_DEVICES={gpu}")
    line = " ".join([*spec.get("env", []), line])
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "COMPUTE_JOB_ID": job_id}
    with open(log, "ab") as fh:
        proc = subprocess.Popen(["bash", "-c", line], cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
    (d / "pid").write_text(str(proc.pid))
    base = next((g["used"] for g in gpus() if g["index"] == gpu), 0.0)
    with lock:
        running[job_id].update(proc=proc)
    ram = vram = 0.0
    t0, timeout, timed_out = time.time(), spec.get("timeout_s"), False
    while proc.poll() is None:
        time.sleep(min(5, TICK_S))
        if timeout and not timed_out and time.time() - t0 > timeout:      # die Uhr des PCs zählt auch die Wartezeit in der Schlange mit
            timed_out = True
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            ram = max(ram, int(next(l for l in Path(f"/proc/{proc.pid}/status").read_text().splitlines() if l.startswith("VmHWM")).split()[1]) / 1024 ** 2)
        except (OSError, StopIteration):
            pass
        vram = max(vram, next((g["used"] for g in gpus() if g["index"] == gpu), 0.0) - base)
    rc = 124 if timed_out else proc.returncode
    if rc == 0:
        names = []
        for pat in spec["pull"]:
            for p in map(Path, glob.glob(str(REPO / pat), recursive=True)):
                for f in ([p] if p.is_file() else [x for x in p.rglob("*") if x.is_file()]):
                    names.append(str(f.relative_to(REPO)))
        (d / "files.txt").write_text("\n".join(names))
    finish(job_id, rc=rc, gpu=gpu, ram_gb=round(ram, 2), vram_gb=round(vram / 1024, 2), input_s=input_s)


def job_thread(spec: dict, gpu: int) -> None:
    try:
        run_job(spec, gpu)
    except Exception:
        traceback.print_exc()
        finish(spec["id"], rc=72, gpu=gpu)
    finally:
        with lock:
            running.pop(spec["id"], None)


def limit() -> int:
    try:
        return min(MAX_GPUS, int((PENDING / "_limit.txt").read_text()))
    except (OSError, ValueError):
        return MAX_GPUS


def foreign_limit() -> int:
    try:
        return int((PENDING / "_foreign.txt").read_text())
    except (OSError, ValueError):
        return 0


def start_ready(rows: list[dict]) -> None:
    for spec in ordered():
        job_id = spec["id"]
        d = BOX / job_id
        with lock:
            if job_id in running or len(running) >= limit():
                continue
        if not (d / "staged").exists() or (d / "final.json").exists():
            continue
        need = float(spec.get("vram_gb") or TYPICAL_GB)
        placed = place(rows, need)
        if placed is None:
            continue
        gpu, foreign = placed
        with lock:
            running[job_id] = {"gpu": gpu, "need": need, "foreign": foreign}
        threading.Thread(target=job_thread, args=(spec, gpu), daemon=True).start()


def cleanup() -> None:
    """auf dem PC erledigt oder abgebrochen"""
    known = {p.stem for p in PENDING.glob("*.json")}
    for d in BOX.iterdir():
        with lock:
            active = d.name in running
        if d.is_dir() and d.name not in known and not active:
            shutil.rmtree(d, ignore_errors=True)


def recover() -> None:
    """nach einem Absturz des Workers: Nichts läuft doppelt; final.json und staged gelten weiter"""
    for f in BOX.glob("*/pid"):
        try:
            pid = int(f.read_text())
            if not (f.parent / "final.json").exists() and f"COMPUTE_JOB_ID={f.parent.name}".encode() in Path(f"/proc/{pid}/environ").read_bytes():
                os.killpg(pid, signal.SIGKILL)
        except (OSError, ValueError):
            pass
        f.unlink(missing_ok=True)


def heartbeat(rows: list[dict], prev: list[int]) -> list[int]:
    v = [int(x) for x in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:]]
    cur = [v[3] + v[4], sum(v[:8])]
    cpu = round(100 * (1 - (cur[0] - prev[0]) / (cur[1] - prev[1])), 1) if prev and cur[1] > prev[1] else None

    def cg(name: str) -> str:
        try:
            return Path(f"/sys/fs/cgroup/{name}").read_text().strip()
        except OSError:
            return ""
    mem, top = cg("memory.current"), cg("memory.max")
    with lock:
        ids = list(running)
        logs = [f"{BOX}/./{i}/log.txt" for i, j in running.items() if (BOX / i / "log.txt").exists() and j.get("proc") and j["proc"].poll() is None]
    free = free_slots(rows)
    queued = [p.stem for p in PENDING.glob("*.json") if p.stem not in ids]
    hb = {"ts": time.time(), "gpus": rows, "cpu_pct": cpu, "cpus": os.cpu_count(), "running": ids, "queued": queued, "free": min(free, MAX_GPUS - len(ids)),
          "ram_used_gb": round(int(mem) / 1024 ** 3, 1) if mem.isdigit() else None, "ram_total_gb": round(int(top) / 1024 ** 3, 1) if top.isdigit() else None}
    (BOX / "_worker.json").write_text(json.dumps(hb))
    rsync("--relative", "--no-times", f"{BOX}/./_worker.json", *logs, f"{PC}:{IN or '.'}", limit=CONTROL_S)   # die Uhr drüben geht anders; der PC misst das Alter
    return cur


def stop_gone(specs: dict) -> None:
    """auf dem PC abgebrochen; der Task kann längst fertig sein und räumt nur noch auf"""
    with lock:
        gone = [j["proc"] for i, j in running.items() if i not in specs and j.get("proc") and j["proc"].poll() is None]
    for proc in gone:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def newer_self() -> bool:
    """Neue Fassung vom PC holen. run_worker.sh startet dann neu, nur ohne laufende Tasks"""
    new = C / "worker.new"
    if not rsync(f"{PC}:{OUT}worker.py", str(new), limit=CONTROL_S) or new.read_bytes() == (C / "worker.py").read_bytes():
        return False
    with lock:
        if running:
            return False
    new.replace(C / "worker.py")
    return True


def background(name: str, target) -> None:
    if not busy[name]:
        busy[name] = True
        threading.Thread(target=target, daemon=True).start()


def tick(prev: list[int]) -> tuple[list[int], bool]:
    rows = gpus()
    prev = heartbeat(rows, prev)
    online = rsync("--delete", "--exclude=worker.py", f"{PC}:{OUT}pending/", f"{PENDING}/", limit=CONTROL_S)
    if online:       # ohne Verbindung gilt die letzte Liste; nur eine erfolgreiche Abfrage darf Tasks abbrechen
        stop_gone({p.stem: p for p in PENDING.glob("*.json")})
        cleanup()
        background("stage", stage_pass)
        background("deliver", deliver_pass)
    start_ready(rows)
    return prev, online


def main() -> None:
    for d in (BOX, PENDING, REPO):
        d.mkdir(parents=True, exist_ok=True)
    global OUT, IN
    recover()
    if not rsync(f"{PC}:pending/", f"{PENDING}/", limit=CONTROL_S):
        OUT, IN = f"{BASE}/outbox/", f"{BASE}/inbox/"
    print("Anmeldung", "über gate.sh" if not OUT else "mit vollem Zugriff (Tailscale SSH)", flush=True)
    prev: list[int] = []
    while not (C / "STOP").exists():
        try:
            prev, online = tick(prev)
            if online and newer_self():
                print("neue Fassung, Neustart", flush=True)
                return
        except Exception:     # ein Aussetzer darf den Worker nicht beenden, der PC merkt sonst nur Stille
            traceback.print_exc()
        time.sleep(TICK_S)


if __name__ == "__main__":
    main()
