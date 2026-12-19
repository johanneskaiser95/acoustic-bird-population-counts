import argparse
import collections
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "source"))
import taskqueue as J
import workpackages as WP

GPU_FIELDS = ["name", "utilization.gpu", "utilization.memory", "memory.used", "memory.total", "temperature.gpu",
              "power.draw", "power.limit", "clocks.sm", "fan.speed"]
SCOPE = re.compile(r"compute-job-(.+)-\d+\.scope")
HISTORY = collections.deque(maxlen=1800)
WP_CACHE: dict = {}
SAMPLE_S = 2.0
CPU = {"pct": None}
BACKEND_TIMEOUT_S = 120


def cpu_temp() -> float | None:
    for d in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            if (d / "name").read_text().strip() in ("k10temp", "coretemp"):
                return int((d / "temp1_input").read_text()) / 1000
        except (OSError, ValueError):
            pass
    return None


def cpu_times() -> tuple[int, int]:
    v = [int(x) for x in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:]]
    return v[3] + v[4], sum(v[:8])


def num(v: str):
    try:
        return float(v)
    except ValueError:
        return None


def gpu() -> dict:
    out = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    if not out:
        return {}
    vals = [v.strip() for v in out[0].split(",")]
    if len(vals) != len(GPU_FIELDS):  # Fehlertext von nvidia-smi
        return {}
    g = {k: (vals[i] if k == "name" else num(vals[i])) for i, k in enumerate(GPU_FIELDS)}
    return {"name": g["name"], "util": g["utilization.gpu"], "mem_util": g["utilization.memory"],
            "vram_used_gb": round((g["memory.used"] or 0) / 1024, 2), "vram_total_gb": round((g["memory.total"] or 0) / 1024, 2),
            "temp_c": g["temperature.gpu"], "power_w": g["power.draw"], "power_limit_w": g["power.limit"],
            "sm_mhz": g["clocks.sm"], "fan": g["fan.speed"]}


def job_of(pid: int) -> str | None:
    try:
        m = SCOPE.search(Path(f"/proc/{pid}/cgroup").read_text())
    except OSError:
        return None
    if not m:
        return None
    for name in J.repos():
        if m.group(1).startswith(f"{name}-"):
            return m.group(1)[len(name) + 1:]
    return m.group(1)


def gpu_procs() -> list[dict]:
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    procs = []
    for line in out:
        if line.count(",") < 2:  # Fehlertext von nvidia-smi
            continue
        pid, mem, name = [v.strip() for v in line.split(",", 2)]
        procs.append({"pid": int(pid), "vram_gb": round(float(mem) / 1024, 2), "process": Path(name.split(" ")[0]).name, "job": job_of(int(pid))})
    return procs


def host() -> dict:
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        mem[k] = int(v.split()[0]) / 1024 ** 2
    return {"ram_used_gb": round(mem["MemTotal"] - mem["MemAvailable"], 1), "ram_total_gb": round(mem["MemTotal"], 1),
            "load": [round(x, 2) for x in os.getloadavg()], "cpus": os.cpu_count(), "cpu_pct": CPU["pct"], "cpu_temp_c": cpu_temp()}


REMOTE: dict[str, dict] = {}
REMOTE_HISTORY: dict[str, collections.deque] = {}
REMOTE_SAMPLE_S = 5.0
REMOTE_CMD = (f"nvidia-smi --query-gpu={','.join(GPU_FIELDS)} --format=csv,noheader,nounits; head -1 /proc/stat; "
              "grep -E '^(MemTotal|MemAvailable):' /proc/meminfo; echo load $(cut -d' ' -f1-3 /proc/loadavg); echo cpus $(nproc); "
              "for d in /sys/class/hwmon/hwmon*; do [ \"$(cat $d/name)\" = k10temp ] && echo temp $(cat $d/temp1_input); done; "
              "echo ac $(cat /sys/class/power_supply/*/online 2>/dev/null | sort -r | head -1); "
              "echo bat $(cat /sys/class/power_supply/BAT*/capacity 2>/dev/null)")


def parse_remote(text: str, prev: tuple[int, int] | None) -> tuple[dict, tuple[int, int]]:
    """Ausgabe von REMOTE_CMD -> dieselben Felder wie gpu() und host()"""
    lines = text.strip().splitlines()
    vals = [v.strip() for v in lines[0].split(",")]
    r: dict = {}
    if len(vals) == len(GPU_FIELDS):
        g = {k: (vals[i] if k == "name" else num(vals[i])) for i, k in enumerate(GPU_FIELDS)}
        r["gpu"] = {"name": g["name"], "util": g["utilization.gpu"], "vram_used_gb": round((g["memory.used"] or 0) / 1024, 2),
                    "vram_total_gb": round((g["memory.total"] or 0) / 1024, 2), "temp_c": g["temperature.gpu"], "power_w": g["power.draw"]}
    f = {l.split()[0].rstrip(":"): l.split()[1:] for l in lines[1:] if l.split()}
    v = [int(x) for x in f["cpu"]]
    cur = (v[3] + v[4], sum(v[:8]))
    total, avail = int(f["MemTotal"][0]) / 1024 ** 2, int(f["MemAvailable"][0]) / 1024 ** 2
    r["host"] = {"ram_used_gb": round(total - avail, 1), "ram_total_gb": round(total, 1), "load": [float(x) for x in f["load"]],
                 "cpus": int(f["cpus"][0]), "cpu_temp_c": int(f["temp"][0]) / 1000 if f.get("temp") else None,
                 "cpu_pct": round(100 * (1 - (cur[0] - prev[0]) / (cur[1] - prev[1])), 1) if prev and cur[1] > prev[1] else None}
    if f.get("ac"):
        r["power_source"] = "Netz" if f["ac"][0] == "1" else "Akku"
    if f.get("bat"):
        r["battery_pct"] = int(f["bat"][0])
    return r, cur


def remote_sampler() -> None:
    """eigener Faden: ein schlafender Laptop darf /api/state nicht aufhalten"""
    prev: dict[str, tuple[int, int]] = {}
    while True:
        for name, cfg in J.read_json(J.CONFIG / "hosts.json", {}).items():
            if cfg.get("mode") == "pull":
                continue
            ssh = [*cfg["ssh"], "-o", "ControlMaster=auto", "-o", "ControlPath=~/.ssh/cm-%r@%h", "-o", "ControlPersist=60", cfg["dest"], "sh -c " + shlex.quote(REMOTE_CMD)]
            entry = {"id": name, "label": cfg.get("label", name), "enabled": bool(cfg.get("enabled")), "online": False,
                     "seen": REMOTE.get(name, {}).get("seen")}
            try:
                out = subprocess.run(ssh, capture_output=True, text=True, timeout=20)
                if out.returncode == 0:
                    data, prev[name] = parse_remote(out.stdout, prev.get(name))
                    entry.update(data, online=True, seen=time.time())
                    g, h = data.get("gpu", {}), data["host"]
                    REMOTE_HISTORY.setdefault(name, collections.deque(maxlen=800)).append(   # Spalten wie HISTORY
                        [round(time.time()), g.get("util"), g.get("vram_used_gb"), None, None, h["cpu_pct"],
                         round(100 * h["ram_used_gb"] / h["ram_total_gb"], 1)])
            except (subprocess.TimeoutExpired, IndexError, KeyError, ValueError):
                prev.pop(name, None)
            REMOTE[name] = entry
        time.sleep(REMOTE_SAMPLE_S)


def pull_machine(name: str, cfg: dict) -> dict:
    """aus dem Lebenszeichen des Workers; der Rechner ist geteilt, die GPU-Werte enthalten also auch andere Nutzer"""
    entry = {"id": name, "label": cfg.get("label", name), "enabled": bool(cfg.get("enabled")), "online": False}
    p = J.repos()[cfg["repo"]].tasks / "pull" / name / "inbox/_worker.json"
    hb = J.read_json(p, {}) if p.exists() else {}
    if not hb:
        return entry
    entry["seen"] = p.stat().st_mtime
    entry["online"] = time.time() - entry["seen"] < 120
    rows = hb.get("gpus") or []
    if rows:
        entry["gpu"] = {"name": f"{len(rows)} × {rows[0]['name'].split('-')[0].replace('NVIDIA ', '')}", "util": round(sum(g["util"] for g in rows) / len(rows)),
                        "vram_used_gb": round(sum(g["used"] for g in rows) / 1024, 1), "vram_total_gb": round(sum(g["total"] for g in rows) / 1024, 1),
                        "temp_c": max(g["temp"] for g in rows), "power_w": sum(g["power"] or 0 for g in rows)}
    entry["host"] = {"cpu_pct": hb.get("cpu_pct"), "cpus": hb.get("cpus"), "ram_used_gb": hb.get("ram_used_gb"), "ram_total_gb": hb.get("ram_total_gb"), "cpu_temp_c": None}
    entry["free_gpus"] = hb.get("free")
    if "queued" in hb:      # der Worker hält Tasks vor; rechnen tun nur die aus running
        entry["running_ids"], entry["queued"] = hb.get("running") or [], len(hb["queued"])
    return entry


def machines(g: dict, h: dict) -> list[dict]:
    hosts = J.read_json(J.CONFIG / "hosts.json", {})
    b = J.read_json(J.CONFIG / "budget.json", {})
    pc_on = not b.get("pc_off") and not (b.get("pc_off_at", "9") <= J.now() < b.get("pc_off_until", ""))
    return [{"id": "pc", "label": "PC · ubi", "enabled": pc_on, "online": True, "gpu": g, "host": h},
            *({**REMOTE[n], "enabled": bool(hosts[n].get("enabled"))} for n in hosts if n in REMOTE),
            *(pull_machine(n, c) for n, c in hosts.items() if c.get("mode") == "pull")]


def slim(j: dict) -> dict:
    keys = ("id", "type", "title", "work_package", "created_by", "created_at", "started_at", "finished_at", "duration_s",
            "resources", "depends_on", "priority", "peak_ram_gb", "peak_vram_gb", "error", "exit_code", "retries", "repo",
            "on_host", "local_resources")
    return {**{k: j.get(k) for k in keys}, "repo_label": J.repos()[j["repo"]].label if j["repo"] in J.repos() else j["repo"]}


def pipeline() -> dict:
    out = {}
    counts = {s: 0 for s in J.STATES}
    for state in J.STATES:
        jobs = J.jobs_in(state)
        counts[state] = len(jobs)
        if state in ("done", "failed"):
            jobs = sorted(jobs, key=lambda j: j.get("finished_at") or "")[-60:][::-1]
        out[state] = [slim(j) for j in jobs]
    out["counts"] = counts
    out["budget"] = J.read_json(J.CONFIG / "budget.json", {})
    out["sched"] = J.read_json(J.STATE / "state.json", {})
    out["scheduler"] = subprocess.run(["systemctl", "--user", "is-active", "compute-scheduler.service"],
                                      capture_output=True, text=True).stdout.strip()
    return out


def sampler() -> None:
    prev = cpu_times()
    while True:
        cur = cpu_times()
        if cur[1] > prev[1]:
            CPU["pct"] = round(100 * (1 - (cur[0] - prev[0]) / (cur[1] - prev[1])), 1)
        prev = cur
        g = gpu()
        if g:
            h = host()
            HISTORY.append([round(time.time()), g["util"], g["vram_used_gb"], g["power_w"], g["temp_c"], CPU["pct"],
                            round(100 * h["ram_used_gb"] / h["ram_total_gb"], 1)])
        time.sleep(SAMPLE_S)


def backends() -> list[dict]:
    return [r.cfg["dashboard_backend"] for r in J.repos().values() if r.cfg.get("dashboard_backend")]


def tab_repo():
    return next((r for r in J.repos().values() if r.cfg.get("dashboard_tab") and r.tasks.is_dir()), None)


def dashboard_config() -> dict:
    """Sagt dem Rahmen, welche Reiter es gibt. Ein Repo-Reiter ist ein Skript, das sein Dienst selbst ausliefert."""
    repo = tab_repo()
    return {"scripts": [b["tab"] for b in backends() if b.get("tab")], "thesis": repo.label if repo else None}


class Handler(BaseHTTPRequestHandler):
    def send(self, body: bytes, ctype: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def forwarded(self, body: bytes | None = None) -> bool:
        """Adressen eines Repo-Dienstes durchreichen. Ist er aus, bleibt der Rest des Dashboards bedienbar."""
        path = self.path.split("?")[0]
        backend = next((b for b in backends() if any(path.startswith(r) for r in b.get("routes", []))), None)
        if not backend:
            return False
        headers = {"Content-Type": self.headers.get("Content-Type", "application/json")} if body is not None else {}
        req = urllib.request.Request(backend["url"].rstrip("/") + self.path, data=body, headers=headers,
                                     method="POST" if body is not None else "GET")
        try:
            with urllib.request.urlopen(req, timeout=BACKEND_TIMEOUT_S) as r:
                self.send(r.read(), r.headers.get("Content-Type", "application/octet-stream"), r.status)
        except urllib.error.HTTPError as e:
            self.send(e.read(), e.headers.get("Content-Type", "text/plain"), e.code)
        except OSError as e:
            self.send(json.dumps({"error": f"Dienst nicht erreichbar: {e}"}).encode(), "application/json", 502)
        return True

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            self.send((HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/state":
            g, h = gpu(), host()
            state = {"now": time.time(), "gpu": g, "procs": gpu_procs(), "host": h, "pipeline": pipeline(),
                     "history": list(HISTORY), "machines": machines(g, h),
                     "remote_history": {k: list(v) for k, v in REMOTE_HISTORY.items()}}
            self.send(json.dumps(state, ensure_ascii=False).encode(), "application/json")
        elif path == "/api/dashboard":
            self.send(json.dumps(dashboard_config(), ensure_ascii=False).encode(), "application/json")
        elif path == "/api/thesis":
            repo = tab_repo()
            view = WP.overview(repo.name) if repo else {"error": "Kein Repo mit dashboard_tab"}
            self.send(json.dumps(view, ensure_ascii=False).encode(), "application/json")
        elif not self.forwarded():
            self.send_error(404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length)
        if self.forwarded(raw):
            return
        if self.path == "/api/drain":
            try:
                drain = bool(json.loads(raw)["drain"])
            except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                return self.send_error(400)
            budget = J.read_json(J.CONFIG / "budget.json")
            budget["drain"] = drain
            J.write_json(J.CONFIG / "budget.json", budget)
            if not drain:
                J.ensure_scheduler()
            return self.send(json.dumps({"drain": drain}).encode(), "application/json")
        if self.path == "/api/machine":
            try:
                body = json.loads(raw)
                name, on = str(body["id"]), bool(body["on"])
            except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                return self.send_error(400)
            if name == "pc":
                budget = J.read_json(J.CONFIG / "budget.json")
                budget["pc_off"] = not on
                if on:      # start hebt auch eine einmalige Sperre auf
                    for k in ("pc_off_at", "pc_stop_at", "pc_off_until"):
                        budget.pop(k, None)
                J.write_json(J.CONFIG / "budget.json", budget)
            else:
                hosts = J.read_json(J.CONFIG / "hosts.json", {})
                if name not in hosts:
                    return self.send_error(404)
                hosts[name]["enabled"] = on
                J.write_json(J.CONFIG / "hosts.json", hosts)
            if on:
                J.ensure_scheduler()
            return self.send(json.dumps({"id": name, "on": on}).encode(), "application/json")
        if self.path == "/api/host-target":
            try:
                body = json.loads(raw)
                budget = J.read_json(J.CONFIG / "budget.json")
                cpu = int(body.get("cpu", budget.get("target_cpu_util", 85)))
                ram = int(body.get("ram", budget.get("target_ram_util", 80)))
            except (ValueError, TypeError, AttributeError, json.JSONDecodeError):
                return self.send_error(400)
            if not (10 <= cpu <= 100 and 10 <= ram <= 95):
                return self.send_error(400, "cpu 10-100, ram 10-95")
            budget.update(target_cpu_util=cpu, target_ram_util=ram)
            J.write_json(J.CONFIG / "budget.json", budget)
            return self.send(json.dumps({"target_cpu_util": cpu, "target_ram_util": ram}).encode(), "application/json")
        if self.path != "/api/target":
            return self.send_error(404)
        try:
            target = int(json.loads(raw)["target"])
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            return self.send_error(400)
        if not 10 <= target <= 100:
            return self.send_error(400, "target 10-100")
        budget = J.read_json(J.CONFIG / "budget.json")
        budget["target_gpu_util"] = target
        J.write_json(J.CONFIG / "budget.json", budget)
        self.send(json.dumps({"target_gpu_util": target}).encode(), "application/json")

    def log_message(self, *args) -> None:
        pass


def main() -> None:
    d = J.config().get("dashboard", {})
    p = argparse.ArgumentParser(description="GPU- und Queue-Dashboard aller Repos")
    p.add_argument("--host", default=d.get("host", "127.0.0.1"))
    p.add_argument("--port", type=int, default=d.get("port", 8090))
    a = p.parse_args()
    threading.Thread(target=sampler, daemon=True).start()
    threading.Thread(target=remote_sampler, daemon=True).start()
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
