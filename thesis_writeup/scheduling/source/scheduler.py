import collections
import datetime
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import taskqueue as J
import workpackages as WP

LOCK = J.STATE / ".scheduler.lock"
GB = 1024 ** 3
HOST_DOWN_S = 600
HEARTBEAT_S = 120
QUEUE_WAIT_S = 172800     # Pull-Rechner: Die Laufzeit überwacht der Worker, hier zählt auch die Zeit in seiner Warteschlange
REMOTE_RES = {"kind": "cpu", "ram_gb": 0.5, "vram_gb": 0, "cpu_threads": 1}   # hier nur rsync und ssh, gerechnet wird drüben
TEMP_GATES = ("GPU-Ziel", "Startabstand", "CPU-Ziel", "RAM-Ziel", "RAM-Druck")
RAM_GATES = ("RAM-Ziel", "RAM-Druck")
OOM_TEXT = re.compile(r"CUDA out of memory|OutOfMemoryError|MemoryError|std::bad_alloc|Killed", re.I)
VRAM_TEXT = re.compile(r"CUDA out of memory|torch\.OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED", re.I)


def log(msg: str) -> None:
    print(f"{J.now()} {msg}", flush=True)


def mem_available_gb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024 ** 2
    return 0.0


def mem_total_gb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) / 1024 ** 2
    return 0.0


def mem_pressure() -> float:
    for line in Path("/proc/pressure/memory").read_text().splitlines():
        if line.startswith("full"):
            return float(line.split()[1].split("=")[1])
    return 0.0


def gpu_free_gb() -> float:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    try:
        return float(out[0]) / 1024
    except (IndexError, ValueError):  # Treiber nach Update nicht mehr passend: Fehlertext statt Zahl; GPU-Tasks warten
        return 0.0


def cpu_times() -> tuple[int, int]:
    v = [int(x) for x in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:]]
    return v[3] + v[4], sum(v[:8])


def ram_util() -> float:
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        mem[k] = int(v.split()[0])
    return 100 * (1 - mem["MemAvailable"] / mem["MemTotal"])


def kind(res: dict) -> str:
    return "gpu" if res.get("vram_gb", 0) > 0 else "cpu"


def gpu_util() -> float | None:
    out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    try:
        return float(out[0])
    except (IndexError, ValueError):
        return None


def gpu_process_mib() -> dict[int, float]:
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    procs = {}
    for line in out.strip().splitlines():
        pid, _, mib = (x.strip() for x in line.partition(","))
        if pid.isdigit() and mib.replace(".", "", 1).isdigit():
            procs[int(pid)] = float(mib)
    return procs


def unit_props(unit: str) -> dict:
    out = subprocess.run(["systemctl", "--user", "show", f"{unit}.scope", "-p", "MemoryCurrent", "-p", "MemoryPeak",
                          "-p", "ControlGroup", "-p", "ActiveState"], capture_output=True, text=True).stdout
    return dict(line.split("=", 1) for line in out.strip().splitlines() if "=" in line)


def as_gb(value: str | None) -> float:
    return int(value) / GB if value and value.isdigit() else 0.0


def cgroup_pids(cgroup: str) -> list[int]:
    try:
        return [int(p) for p in Path(f"/sys/fs/cgroup{cgroup}/cgroup.procs").read_text().split()]
    except (FileNotFoundError, ValueError):
        return []


def read_rc(job: dict) -> int | None:
    try:
        return int((J.repo_of(job).logs / f"{job['id']}.rc").read_text().strip())
    except (FileNotFoundError, ValueError):
        return None


class Run:
    def __init__(self, job: dict, proc: subprocess.Popen | None, log_fh=None):
        self.job = job
        self.proc = proc
        self.log_fh = log_fh
        self.unit = job["unit"]
        self.started = datetime.datetime.fromisoformat(job["started_at"]).timestamp() if job.get("started_at") else time.time()
        self.peak_ram = 0.0
        self.peak_vram = 0.0
        self.cur_ram = 0.0
        self.cur_vram = 0.0

    @property
    def res(self) -> dict:
        return self.job["resources"]

    def host_peaks(self) -> None:
        """von remote.py gemessen; cur_* bleibt 0, denn die zählen nur für diesen Rechner"""
        p = J.read_json(J.repo_of(self.job).logs / f"{self.job['id']}.peak", {})
        self.peak_ram = max(self.peak_ram, p.get("ram_gb", 0.0))
        self.peak_vram = max(self.peak_vram, p.get("vram_gb", 0.0))

    def sample(self, gpu_procs: dict[int, float]) -> None:
        if self.job.get("on_host"):
            self.host_peaks()
            return
        props = unit_props(self.unit)
        self.cur_ram = as_gb(props.get("MemoryCurrent"))
        self.peak_ram = max(self.peak_ram, self.cur_ram, as_gb(props.get("MemoryPeak")))
        pids = cgroup_pids(props.get("ControlGroup", ""))
        self.cur_vram = sum(gpu_procs.get(p, 0.0) for p in pids) / 1024
        self.peak_vram = max(self.peak_vram, self.cur_vram)

    def active(self) -> bool:
        if self.proc:
            return self.proc.poll() is None
        return unit_props(self.unit).get("ActiveState") in ("active", "activating", "deactivating")


class Scheduler:
    def __init__(self):
        self.budget = J.read_json(J.CONFIG / "budget.json")
        self.runs: dict[str, Run] = {}
        self.waiting_since: dict[str, float] = {}
        self.host_down: dict[str, float] = {}
        self.util = collections.deque(maxlen=20)
        self.last_boost = 0.0
        self.gpu_starts = collections.deque(maxlen=50)
        self.last_gpu_start = 0.0
        self.cpu = collections.deque(maxlen=20)
        self.cpu_prev = cpu_times()
        self.cpu_starts = collections.deque(maxlen=50)
        self.job_wp: dict[str, tuple] = {}
        self.adopt_stale()

    def adopt_stale(self) -> None:
        for job in J.jobs_in("running"):
            unit = job.get("unit")
            if unit and unit_props(unit).get("ActiveState") == "active":
                log(f"übernehme laufenden Job {job['id']} ({unit})")
                self.runs[J.key(job)] = Run(job, None)
            elif unit and read_rc(job) is not None:
                log(f"übernehme beendeten Job {job['id']} (Exit-Code liegt vor)")
                self.runs[J.key(job)] = Run(job, None)
            elif self.is_pull(job):
                self.park(job, "Scheduler war weg")
            else:
                self.requeue_or_fail(job, "Scheduler war weg, Job lief nicht mehr", oom=False)

    def reserved(self, k: str | None = None) -> dict:
        r = {"ram": 0.0, "vram": 0.0, "threads": 0, "ram_pending": 0.0, "vram_pending": 0.0}
        for run in self.runs.values():
            if run.job.get("on_host"):    # wartet nur auf den Rechner und darf dem PC nichts wegnehmen
                continue
            r["ram"] += max(run.res["ram_gb"], run.cur_ram)
            r["vram"] += max(run.res.get("vram_gb", 0), run.cur_vram)
            if k is None or kind(run.res) == k:
                r["threads"] += run.res.get("cpu_threads", 1)
            r["ram_pending"] += max(0.0, run.res["ram_gb"] - run.cur_ram)
            r["vram_pending"] += max(0.0, run.res.get("vram_gb", 0) - run.cur_vram)
        return r

    def count(self, k: str) -> int:
        return sum(1 for r in self.runs.values() if kind(r.res) == k and not r.job.get("on_host"))

    def cpu_now(self) -> float | None:
        return sum(list(self.cpu)[-3:]) / len(list(self.cpu)[-3:]) if self.cpu else None

    def cpu_share(self, res: dict) -> float:
        return 100 * res.get("cpu_threads", 1) / (os.cpu_count() or 1)

    def ram_share(self, res: dict) -> float:
        return 100 * res["ram_gb"] / (mem_total_gb() or 1)

    def host_gate(self, res: dict, cpu_est: float | None, ram_est: float) -> str | None:
        b = self.budget
        if b.get("max_mem_pressure") is not None and self.runs and mem_pressure() > b["max_mem_pressure"]:
            return "RAM-Druck"
        target_ram = b.get("target_ram_util")
        if target_ram is not None and self.runs and ram_est + self.ram_share(res) > target_ram:
            return "RAM-Ziel"
        target_cpu = b.get("target_cpu_util")
        if (kind(res) == "cpu" and target_cpu is not None and cpu_est is not None and self.count("cpu")
                and cpu_est + self.cpu_share(res) > target_cpu):
            return "CPU-Ziel"
        return None

    def util_avg(self) -> float | None:
        return sum(self.util) / len(self.util) if self.util else None

    def could_fit(self, res: dict) -> bool:
        pipeline_vram = sum(r.cur_vram for r in self.runs.values())
        return res.get("vram_gb", 0) <= gpu_free_gb() + pipeline_vram - self.budget["safety_vram_gb"]

    def gpu_slots(self) -> int | None:
        target = self.budget.get("target_gpu_util")
        if target is None or len(self.util) < 3:
            return None
        util = sum(list(self.util)[-3:]) / 3
        n = sum(1 for r in self.runs.values() if r.res.get("vram_gb", 0) > 0)
        if not n:
            return 1
        recent = sum(1 for t in self.gpu_starts if time.time() - t < self.budget.get("start_gap_s", 10))
        return max(0, int((target - util) // max(util / n, 1.0)) - recent)

    def boost_ok(self, res: dict, held: dict | None) -> bool:
        b = self.budget
        target, util = b.get("target_gpu_util"), self.util_avg()
        return (res.get("vram_gb", 0) > 0 and target is not None and util is not None and len(self.util) >= 10
                and util < target and time.time() - self.last_boost >= b.get("boost_step_s", 60)
                and (held is None or held.get("vram_gb", 0) > 0))

    def fits(self, res: dict, held: dict | None = None, boost: bool = False, extra_ram: float = 0.0) -> str | None:
        b = self.budget
        h = held or {}
        held_ram = h.get("ram_gb", 0) + extra_ram
        k = kind(res)
        if res["ram_gb"] > b["ram_gb"] or res.get("vram_gb", 0) > b["vram_gb"]:
            return "größer als das Gesamtbudget"
        cap = (b.get("max_parallel_hard", b["max_parallel"]) if boost else b["max_parallel"]) if k == "gpu" \
            else b.get("max_parallel_cpu", b["max_parallel"])
        if self.count(k) + bool(held) >= cap:
            return "max_parallel erreicht"
        r = self.reserved(k)
        if r["ram"] + held_ram + res["ram_gb"] > b["ram_gb"]:
            return "RAM-Budget"
        if res["ram_gb"] + held_ram > mem_available_gb() - b["safety_ram_gb"] - r["ram_pending"]:
            return "zu wenig freier RAM"
        if boost:
            if os.getloadavg()[0] + h.get("cpu_threads", 0) + res.get("cpu_threads", 1) > b["cpu_threads"]:
                return "CPU-Last"
        elif r["threads"] + h.get("cpu_threads", 0) + res.get("cpu_threads", 1) > b["cpu_threads"]:
            return "Threads"
        vram = res.get("vram_gb", 0)
        if vram > 0:
            if r["vram"] + h.get("vram_gb", 0) + vram > b["vram_gb"]:
                return "VRAM-Budget"
            if vram + h.get("vram_gb", 0) > gpu_free_gb() - b["safety_vram_gb"] - r["vram_pending"]:
                return "zu wenig freier VRAM"
        return None

    def host_takes(self, job: dict) -> bool:
        """nur kleine Tasks: remote.est_h ist die geschätzte Dauer dort; ohne Schätzung bleibt der Task auf dem PC.
        Große Tasks gehören immer auf den PC. Abgeschaltet per enabled: false, wirkt im Betrieb."""
        name = job["remote"]["host"]
        cfg = J.read_json(J.CONFIG / "hosts.json", {}).get(name)
        if not cfg or not cfg.get("enabled") or time.time() < self.host_down.get(name, 0):
            return False
        if job["remote"].get("est_h", 1e9) > cfg.get("max_job_h", 0):
            return False
        if cfg.get("mode") == "pull":
            hb = J.repo_of(job).tasks / "pull" / name / "inbox/_worker.json"
            if not hb.exists() or time.time() - hb.stat().st_mtime > HEARTBEAT_S:
                return False
            ours = sum(r.job.get("on_host") == name for r in self.runs.values())
            if cfg.get("max_queue"):      # der Worker startet höchstens max_jobs, der Rest wartet bei ihm, auch wenn der PC aus ist
                return ours < cfg.get("max_jobs", 1) + cfg["max_queue"]
            return ours < cfg.get("max_jobs", 1) and ours < len(J.read_json(hb, {}).get("running") or []) + J.read_json(hb, {}).get("free", 0)
        if sum(r.job.get("on_host") == name for r in self.runs.values()) >= cfg.get("max_jobs", 1):
            return False
        if subprocess.run([*cfg["ssh"], cfg.get("dest", ""), "true"], capture_output=True).returncode:
            self.host_down[name] = time.time() + HOST_DOWN_S
            log(f"Rechner {name} nicht erreichbar, nächster Versuch in {HOST_DOWN_S} s")
            return False
        return True

    def is_pull(self, job: dict) -> bool:
        return J.read_json(J.CONFIG / "hosts.json", {}).get(job.get("on_host"), {}).get("mode") == "pull"

    def park(self, job: dict, reason: str) -> None:
        """Der Task rechnet beim Worker weiter und wartet hier, bis der wieder erreichbar ist; pull.py hängt sich dann an"""
        log(f"bleibt auf {job['on_host']}: {job['id']} nach {reason}")
        job["resources"] = job.pop("local_resources")
        job.pop("on_host")
        job["remote"]["only"] = True
        for k in ("error", "started_at", "unit", "pid", "finished_at", "exit_code", "rc_file", "duration_s"):
            job.pop(k, None)
        J.move(job, "open")

    def pc_paused(self) -> str | None:
        """einmalige Sperre aus budget.json (pc_off_at, pc_stop_at, pc_off_until): erst keine neuen Tasks, dann auch laufende zurück in die Warteschlange"""
        b, t = self.budget, J.now()
        until = b.get("pc_off_until")
        if not until or t >= until:
            return None
        if b.get("pc_stop_at") and t >= b["pc_stop_at"]:
            return "stop"
        return "off" if b.get("pc_off_at") and t >= b["pc_off_at"] else None

    def to_local(self, job: dict, reason: str) -> None:
        """Ein Rechner, der schläft oder nicht passt, darf keine abhängigen Tasks mitreißen: nochmal auf dem PC."""
        self.host_down[job["on_host"]] = time.time() + HOST_DOWN_S
        log(f"zurück auf den PC: {job['id']} nach {reason} auf {job['on_host']}")
        job["resources"] = job.pop("local_resources")
        job["last_error"] = f"{job.pop('on_host')}: {reason}"
        for k in ("remote", "error", "started_at", "unit", "pid", "finished_at", "exit_code", "rc_file", "duration_s"):
            job.pop(k, None)
        J.move(job, "open")

    def start(self, job: dict, host: str | None = None) -> None:
        if host:
            job["local_resources"] = job["resources"]
            timeout = job["remote"].get("timeout_s", job["resources"]["timeout_s"])
            job["remote"].setdefault("timeout_s", timeout)
            job["on_host"] = host
            job["resources"] = {**REMOTE_RES, "timeout_s": timeout + (QUEUE_WAIT_S if self.is_pull(job) else 0)}
        res = job["resources"]
        repo = J.repo_of(job)
        unit = f"compute-job-{repo.name}-{job['id']}-{job.get('retries', 0)}"
        mem_max = min(self.budget["ram_gb"], res["ram_gb"] * self.budget["memory_limit_factor"] + 2)
        env = {**os.environ, "COMPUTE_JOB_ID": job["id"], "PYTHONUNBUFFERED": "1"}
        if res.get("kind") == "cpu":
            env["OMP_NUM_THREADS"] = str(res.get("cpu_threads", 1))
        repo.logs.mkdir(parents=True, exist_ok=True)
        rc_file = repo.logs / f"{job['id']}.rc"
        rc_file.unlink(missing_ok=True)
        cmd = ["systemd-run", "--user", "--scope", "-q", "--collect", "--expand-environment=no", f"--unit={unit}",
               "-p", f"MemoryMax={mem_max:.1f}G", "-p", "MemorySwapMax=0",
               "/bin/sh", "-c", '"$@"; rc=$?; echo $rc > "$0"; exit $rc', str(rc_file)]
        if host:
            spec = json.dumps({**job["remote"], "repo": repo.name, "vram_gb": job["local_resources"].get("vram_gb", 0), "priority": job.get("priority", 0)})
            mode = J.read_json(J.CONFIG / "hosts.json", {})[host].get("mode")
            cmd += [sys.executable, str(Path(__file__).with_name("pull.py" if mode == "pull" else "remote.py")), host, spec]
        cmd += job["cmd"]
        log_fh = open(repo.logs / f"{job['id']}.log", "ab")
        log_fh.write(f"# {J.now()} {' '.join(job['cmd'])}\n".encode())
        log_fh.flush()
        proc = subprocess.Popen(cmd, cwd=repo.root / job.get("cwd", "."), env=env, stdout=log_fh,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        job.update(started_at=J.now(), unit=unit, pid=proc.pid, memory_max_gb=round(mem_max, 1), rc_file=True)
        J.move(job, "running")
        job["state"] = "running"
        self.runs[J.key(job)] = Run(job, proc, log_fh)
        if res.get("vram_gb", 0) == 0:
            self.cpu_starts.append(time.time())
        if res.get("vram_gb", 0) > 0:
            self.gpu_starts.append(time.time())
            self.last_gpu_start = time.time()
        self.waiting_since.pop(J.key(job), None)
        log(f"start {job['id']} [{J.fmt_res(res)}] MemoryMax {mem_max:.1f}G")

    def log_tail(self, job: dict) -> str:
        p = J.repo_of(job).logs / f"{job['id']}.log"
        return p.read_bytes()[-8000:].decode(errors="replace") if p.exists() else ""

    def finish(self, run: Run, rc: int | None) -> None:
        job = run.job
        if run.log_fh:
            run.log_fh.close()
        duration = time.time() - run.started
        if job.get("on_host"):
            run.host_peaks()
        job.update(finished_at=J.now(), duration_s=round(duration, 1), exit_code=rc,
                   peak_ram_gb=round(run.peak_ram, 2), peak_vram_gb=round(run.peak_vram, 2))
        del self.runs[J.key(job)]
        if job.pop("parked", False):
            log(f"zurück in die Warteschlange: {job['id']} (Sperre des PCs)")
            for k in ("error", "started_at", "unit", "pid", "finished_at", "exit_code", "rc_file", "duration_s"):
                job.pop(k, None)
            J.move(job, "open")
            return
        if rc != 0 and rc in (None, 143, -15, 137, -9) and not job.get("error") and self.is_pull(job):
            self.park(job, f"exit {rc}")
            return
        if rc == 0:
            J.move(job, "done")
            self.record_stats(job)
            log(f"done  {job['id']} {duration:.0f}s RAM {run.peak_ram:.1f}G VRAM {run.peak_vram:.1f}G")
            return
        if job.get("on_host") and job.get("error") != "cancelled":
            self.to_local(job, job.get("error") or f"exit {rc}")
            return
        tail = self.log_tail(job)
        cancelled = job.get("error") in ("cancelled", "timeout")
        oom = not cancelled and (rc in (-9, 137) or bool(OOM_TEXT.search(tail))
                                 or run.peak_ram >= job.get("memory_max_gb", 1e9) * 0.95)
        reason = job.get("error") or ("Speichermangel" if oom else f"exit {rc}")
        self.requeue_or_fail(job, reason, oom, vram=bool(VRAM_TEXT.search(tail)))

    def requeue_or_fail(self, job: dict, reason: str, oom: bool, vram: bool = False) -> None:
        if oom and job.get("retries", 0) < 1:
            res = job["resources"]
            f = self.budget["oom_retry_factor"]
            if vram:
                res["vram_gb"] = round(min(self.budget["vram_gb"], max(res.get("vram_gb", 0), job.get("peak_vram_gb", 0)) * f), 1)
            else:
                hit = max(res["ram_gb"], job.get("peak_ram_gb", 0), job.get("memory_max_gb", 0))
                res["ram_gb"] = round(min(self.budget["ram_gb"], hit * f), 1)
            job["retries"] = job.get("retries", 0) + 1
            job["last_error"] = reason
            for k in ("started_at", "unit", "pid", "finished_at", "exit_code", "rc_file"):
                job.pop(k, None)
            J.move(job, "open")
            log(f"retry {job['id']} nach {reason} mit [{J.fmt_res(res)}]")
            return
        job["error"] = reason
        job.setdefault("finished_at", J.now())
        J.move(job, "failed")
        log(f"FAIL  {job['id']}: {reason}")

    def record_stats(self, job: dict) -> None:
        if job.get("on_host"):   # die Spitzenwerte gelten für den PC
            return
        path = J.repo_of(job).stats
        stats = J.read_json(path, {})
        s = stats.setdefault(job["stats_key"], {"ram_peak_gb": [], "vram_peak_gb": [], "duration_s": []})
        for key, value in (("ram_peak_gb", job["peak_ram_gb"]), ("vram_peak_gb", job["peak_vram_gb"]),
                           ("duration_s", job["duration_s"])):
            s[key] = (s[key] + [value])[-10:]
        J.write_json(path, stats)

    def stop(self, run: Run, reason: str) -> None:
        run.job["error"] = reason
        if self.is_pull(run.job):      # sonst hält pull.py es für ein Herunterfahren und der Worker rechnet weiter
            J.repo_of(run.job).tasks.joinpath("pull", run.job["on_host"], "outbox/pending", f"{run.job['id']}.cancel").touch()
        subprocess.run(["systemctl", "--user", "stop", f"{run.unit}.scope"], capture_output=True)
        log(f"stop  {run.job['id']}: {reason}")

    def tick(self) -> bool:
        self.budget = J.read_json(J.CONFIG / "budget.json") or self.budget
        gpu_procs = gpu_process_mib() if self.runs else {}
        pause = self.pc_paused()
        for run_key, run in list(self.runs.items()):
            job_id = run.job["id"]
            if run.active():
                if pause == "stop" and not run.job.get("on_host") and not run.job.get("parked"):
                    run.job["parked"] = True
                    subprocess.run(["systemctl", "--user", "stop", "--no-block", f"{run.unit}.scope"], capture_output=True)
                    log(f"stop  {job_id}: Sperre des PCs")
                run.sample(gpu_procs)
                flag = J.repo_of(run.job).dir("running") / f"{job_id}.cancel"
                if flag.exists():
                    flag.unlink()
                    self.stop(run, "cancelled")
                elif time.time() - run.started > run.res.get("timeout_s", 1e9):
                    self.stop(run, "timeout")
                else:
                    run.job.update(peak_ram_gb=round(run.peak_ram, 2), peak_vram_gb=round(run.peak_vram, 2))
                    J.save(run.job)
                continue
            rc = run.proc.wait() if run.proc else read_rc(run.job)
            if rc is None and not run.proc and not run.job.get("error") and not run.job.get("rc_file"):
                tail = self.log_tail(run.job)
                rc = 1 if OOM_TEXT.search(tail) or "Traceback (most recent call last)" in tail else 0
                run.job["note"] = "Exit-Code unbekannt (Scheduler-Wechsel), aus dem Log geschätzt"
            self.finish(run, rc)

        J.complete_open()
        ready = []
        for job in J.jobs_in("open"):
            deps = [J.find(d, job["repo"])[0] for d in job["depends_on"]]
            if any(s in ("failed", None) for s in deps):
                bad = [d for d, s in zip(job["depends_on"], deps) if s in ("failed", None)]
                self.requeue_or_fail(job, f"Abhängigkeit fehlgeschlagen: {bad}", oom=False)
            elif all(s == "done" for s in deps):
                ready.append(job)
        now = time.time()
        repo_prio = lambda j: J.repo_of(j).priority
        starving = lambda j: now - self.waiting_since.get(J.key(j), now) > self.budget["starvation_s"]
        ready.sort(key=lambda j: (-repo_prio(j), not starving(j), -j.get("priority", 0), j["created_at"]))
        if self.runs or ready:
            util = gpu_util()
            if util is not None:
                self.util.append(util)
        else:
            self.util.clear()
        cur = cpu_times()
        if cur[1] > self.cpu_prev[1]:
            self.cpu.append(100 * (1 - (cur[0] - self.cpu_prev[0]) / (cur[1] - self.cpu_prev[1])))
        self.cpu_prev = cur

        slots = self.gpu_slots()
        drain = bool(self.budget.get("drain"))
        recent = [t for t in self.cpu_starts if now - t < 6]
        cpu_est = None if self.cpu_now() is None else self.cpu_now() + len(recent) * self.cpu_share({"cpu_threads": 2})
        ram_est = ram_util()
        held = {"gpu": None, "cpu": None}
        gated = {"gpu": None, "cpu": None}
        lowest = repo_prio(ready[-1]) if ready else 0
        for job in ([] if drain else ready):
            res = job["resources"]
            k = kind(res)
            prio = repo_prio(job)
            other = held["cpu" if k == "gpu" else "gpu"]
            hold = held[k]["res"] if held[k] and (held[k]["all"] or prio < held[k]["prio"]) else None
            extra_ram = other["res"]["ram_gb"] if other and prio < other["prio"] else 0.0
            since = self.waiting_since.setdefault(J.key(job), now)
            if job.get("remote") and self.host_takes(job):
                self.start(job, job["remote"]["host"])
                continue
            if job.get("remote", {}).get("only"):   # ergibt nur dort Sinn, etwa eine Datenübertragung; wartet auf den Rechner
                continue
            if self.budget.get("pc_off") or pause:   # finish nur für diesen Rechner; die anderen vergeben weiter
                continue
            if gated[k] is not None and prio < gated[k]:
                continue
            if k == "gpu" and time.time() - self.last_gpu_start < self.budget.get("start_gap_s", 10):
                reason = "Startabstand"
            elif k == "gpu" and slots is not None and slots <= 0:
                reason = "GPU-Ziel"
            else:
                reason = self.host_gate(res, cpu_est, ram_est) or self.fits(res, hold, extra_ram=extra_ram)
            if reason in ("max_parallel erreicht", "Threads") and self.boost_ok(res, hold):
                reason = self.fits(res, hold, boost=True, extra_ram=extra_ram)
                if reason is None:
                    self.last_boost = now
                    log(f"boost {job['id']}: GPU Ø {self.util_avg():.0f} % < Ziel {self.budget['target_gpu_util']} %")
            if reason is None:
                self.start(job)
                ram_est += self.ram_share(res)
                if k == "gpu" and slots is not None:
                    slots -= 1
                if k == "cpu" and cpu_est is not None:
                    cpu_est += self.cpu_share(res)
                continue
            if reason == "größer als das Gesamtbudget":
                self.requeue_or_fail(job, f"passt nicht ins Budget ({J.fmt_res(res)})", oom=False)
                continue
            if reason in TEMP_GATES:
                for g in (("gpu", "cpu") if reason in RAM_GATES else (k,)):
                    gated[g] = prio if gated[g] is None else gated[g]
                continue
            starved = now - since > self.budget["starvation_s"]
            if held[k] is None and (starved or lowest < prio) and self.could_fit(res):
                held[k] = {"res": res, "prio": prio, "all": starved}

        self.write_state(ready)
        if not self.runs and not ready and not drain:
            for job in self.unresolvable(J.jobs_in("open")):
                self.requeue_or_fail(job, "Abhängigkeiten nicht auflösbar (Zyklus?)", oom=False)
        return bool(self.runs) or bool(J.jobs_in("open"))

    def unresolvable(self, pending: list[dict]) -> list[dict]:
        """Wer direkt oder über andere auf einen Entwurf wartet, ist kein Zyklus: Er startet nach der Freigabe."""
        waiting: set[str] = set()
        changed = True
        while changed:
            changed = False
            for job in pending:
                if J.key(job) not in waiting and any(
                        J.find(d, job["repo"])[0] == "draft" or f"{job['repo']}/{d}" in waiting for d in job["depends_on"]):
                    waiting.add(J.key(job))
                    changed = True
        return [j for j in pending if J.key(j) not in waiting]

    def write_state(self, ready: list[dict]) -> None:
        b, util = self.budget, self.util_avg()
        waiting = [j for j in ready if J.key(j) not in self.runs]
        gpu_ready = [j for j in waiting if kind(j["resources"]) == "gpu"]
        cpu_ready = [j for j in waiting if kind(j["resources"]) == "cpu"]
        gpu_runs, cpu_runs = self.count("gpu"), self.count("cpu")
        cpu_now, ram_now = self.cpu_now(), ram_util()
        limits, climits = {}, {}
        if gpu_ready:
            res, r = gpu_ready[0]["resources"], self.reserved("gpu")
            slots = self.gpu_slots()
            if slots is not None:
                limits["GPU-Ziel"] = slots
            limits["Jobs-Obergrenze"] = b.get("max_parallel_hard", b["max_parallel"]) - gpu_runs
            limits["VRAM-Budget"] = int((b["vram_gb"] - r["vram"]) // res["vram_gb"])
            limits["freier VRAM"] = int((gpu_free_gb() - b["safety_vram_gb"] - r["vram_pending"]) // res["vram_gb"])
            limits["RAM-Budget"] = int((b["ram_gb"] - r["ram"]) // max(res["ram_gb"], 0.1))
            if b.get("target_ram_util") is not None:
                limits["RAM-Ziel"] = int((b["target_ram_util"] - ram_now) // max(self.ram_share(res), 0.1))
            limits["startbereite GPU-Jobs"] = len(gpu_ready)
        if cpu_ready:
            res, r = cpu_ready[0]["resources"], self.reserved("cpu")
            if b.get("target_cpu_util") is not None and cpu_now is not None:
                climits["CPU-Ziel"] = int((b["target_cpu_util"] - cpu_now) // max(self.cpu_share(res), 0.1)) if cpu_runs else len(cpu_ready)
            if b.get("target_ram_util") is not None:
                climits["RAM-Ziel"] = int((b["target_ram_util"] - ram_now) // max(self.ram_share(res), 0.1))
            climits["Jobs-Obergrenze"] = b.get("max_parallel_cpu", b["max_parallel"]) - cpu_runs
            climits["Threads"] = int((b["cpu_threads"] - r["threads"]) // max(1, res.get("cpu_threads", 1)))
            climits["RAM-Budget"] = int((b["ram_gb"] - r["ram"]) // max(res["ram_gb"], 0.1))
            climits["startbereite CPU-Jobs"] = len(cpu_ready)
        wps = WP.phase_status(self.job_wp)
        J.write_json(J.STATE / "state.json", {
            "wps": wps, "review_due": [w["wp"] for w in wps if "Review fällig" in w["status"]],
            "ts": time.time(), "host_down": {k: v for k, v in self.host_down.items() if v > time.time()}, "gpu_util_avg": None if util is None else round(util, 1),
            "target_gpu_util": b.get("target_gpu_util"), "running": len(self.runs), "running_gpu": gpu_runs,
            "drain": bool(b.get("drain")), "drained": bool(b.get("drain")) and not self.runs,
            "over_target": util is not None and b.get("target_gpu_util") is not None and util >= b["target_gpu_util"],
            "max_parallel": b["max_parallel"], "max_parallel_hard": b.get("max_parallel_hard", b["max_parallel"]),
            "boosted": max(0, gpu_runs - b["max_parallel"]), "ready_gpu": len(gpu_ready),
            "headroom": max(0, min(limits.values())) if limits else 0,
            "limit": min(limits, key=limits.get) if limits else "keine startbereiten GPU-Jobs", "limits": limits,
            "next_start_in_s": round(max(0.0, b.get("start_gap_s", 10) - (time.time() - self.last_gpu_start))),
            "next_boost_in_s": round(max(0.0, b.get("boost_step_s", 60) - (time.time() - self.last_boost))),
            "cpu": {"util": None if cpu_now is None else round(cpu_now, 1), "ram_util": round(ram_now, 1),
                    "target_cpu_util": b.get("target_cpu_util"), "target_ram_util": b.get("target_ram_util"),
                    "running": cpu_runs, "max_parallel": b.get("max_parallel_cpu", b["max_parallel"]),
                    "ready": len(cpu_ready), "headroom": max(0, min(climits.values())) if climits else 0,
                    "limit": min(climits, key=climits.get) if climits else "keine startbereiten CPU-Jobs",
                    "limits": climits,
                    "over_target": (cpu_now is not None and b.get("target_cpu_util") is not None and cpu_now >= b["target_cpu_util"])
                                   or (b.get("target_ram_util") is not None and ram_now >= b["target_ram_util"])},
        })

    def loop(self) -> None:
        log(f"scheduler gestartet, Budget RAM {self.budget['ram_gb']}G VRAM {self.budget['vram_gb']}G "
            f"Threads {self.budget['cpu_threads']}")
        while True:
            self.tick()
            time.sleep(self.budget["poll_s"])


def main() -> None:
    J.STATE.mkdir(parents=True, exist_ok=True)
    LOCK.touch()
    with open(LOCK) as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("scheduler läuft bereits")
            return
        Scheduler().loop()


if __name__ == "__main__":
    main()
