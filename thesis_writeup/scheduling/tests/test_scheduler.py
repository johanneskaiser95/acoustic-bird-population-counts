"""Zwei Dummy-Repos und kurze sleep-Tasks in echten systemd-Scopes, ohne GPU-Last. Aufruf: python3 -m unittest discover tests"""
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HOME = Path(__file__).resolve().parents[1]
BASE = Path(tempfile.mkdtemp(prefix="scheduler-test-"))
os.environ.update(SCHEDULER_CONFIG=str(BASE / "config"), SCHEDULER_STATE=str(BASE / "state"), SCHEDULER_NO_AUTOSTART="1")
sys.path.insert(0, str(HOME / "source"))
import taskqueue as J  # noqa: E402
import workpackages as WP  # noqa: E402

BUDGET = {"ram_gb": 40, "vram_gb": 20, "cpu_threads": 4, "safety_ram_gb": 0, "safety_vram_gb": 0, "max_mem_pressure": None,
          "max_parallel": 4, "max_parallel_hard": 4, "max_parallel_cpu": 4, "target_gpu_util": None, "target_cpu_util": None,
          "target_ram_util": None, "boost_step_s": 10, "start_gap_s": 0, "poll_s": 0.2, "starvation_s": 600,
          "memory_limit_factor": 1.6, "oom_retry_factor": 1.5, "drain": False}


def tiny(threads: int = 1, ram: float = 0.1, vram: float = 0) -> dict:
    return {"ram_gb": ram, "vram_gb": vram, "cpu_threads": threads, "timeout_s": 60}


class Base(unittest.TestCase):
    def setUp(self):
        for d in ("config", "state", "high", "low"):
            shutil.rmtree(BASE / d, ignore_errors=True)
        (BASE / "config").mkdir()
        (BASE / "state").mkdir()
        shutil.copy(HOME / "config/job_types.json", BASE / "config/job_types.json")
        for name in ("high", "low"):
            (BASE / name / "compute_tasks").mkdir(parents=True)
        self.write_repos()
        self.budget()
        self.proc = None

    def tearDown(self):
        if self.proc:
            self.proc.kill()
            self.proc.wait()
            self.proc.log.close()
        for j in J.jobs_in("running"):
            subprocess.run(["systemctl", "--user", "stop", f"{j.get('unit')}.scope"], capture_output=True)

    def write_repos(self):
        J.write_json(BASE / "config/repos.json", {"repos": {
            "high": {"path": str(BASE / "high"), "priority": 20, "auto_release": False, "vars": {"python": sys.executable}},
            "low": {"path": str(BASE / "low"), "priority": 10, "auto_release": True, "vars": {"python": sys.executable}}}})

    def budget(self, **kw):
        J.write_json(BASE / "config/budget.json", {**BUDGET, **kw})

    def start(self):
        out = open(BASE / "state/scheduler.log", "ab")
        self.proc = subprocess.Popen([sys.executable, str(HOME / "source/scheduler.py")], stdout=out, stderr=subprocess.STDOUT, env=os.environ)
        self.proc.log = out

    def until(self, check, timeout=30.0, what=""):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if check():
                return
            time.sleep(0.1)
        log = (BASE / "state/scheduler.log").read_text(errors="replace")[-1500:]
        self.fail(f"Zeitüberschreitung: {what}\n{log}")

    def done(self, repo, *ids, timeout=30.0):
        self.until(lambda: all(J.find(i, repo)[0] in ("done", "failed") for i in ids), timeout, f"{ids} fertig")
        jobs = [J.load(i, repo) for i in ids]
        for j in jobs:
            self.assertEqual(j["state"], "done", j.get("error"))
        return jobs

    def task(self, repo, name, sec=1.0, state="open", **kw):
        J.write_json(BASE / repo / "compute_tasks" / state / f"{name}.json", {
            "type": "shell", "command": f"sleep {sec}", "title": name, "resources": tiny(), **kw})
        return name


class Order(Base):
    def test_repo_priority_beats_task_priority(self):
        """Ein Task des niedrigeren Repos mit Priorität 99 überholt keinen des höheren mit -5, innerhalb des Repos entscheidet die Task-Priorität."""
        self.budget(max_parallel_cpu=1)
        self.task("low", "l", priority=99, created_at="2020-01-01T00:00:00")
        self.task("high", "h_minus", priority=-5)
        self.task("high", "h_plus", priority=5)
        self.start()
        h_plus, h_minus = self.done("high", "h_plus", "h_minus")
        low = self.done("low", "l")[0]
        self.assertLessEqual(h_plus["finished_at"], h_minus["started_at"])
        self.assertLessEqual(h_minus["finished_at"], low["started_at"])

    def test_waiting_high_task_reserves_immediately(self):
        """Der Low-Task passt allein, aber nicht neben dem wartenden High-Task. Früher wäre er bis 600 s lang durchgerutscht."""
        self.task("high", "blocker", sec=2, resources=tiny(threads=2))
        self.start()
        self.until(lambda: J.find("blocker", "high")[0] == "running", what="blocker läuft")
        self.task("high", "big", sec=1, resources=tiny(threads=4))
        self.task("low", "small", sec=1, resources=tiny(threads=1))
        blocker, big = self.done("high", "blocker", "big")
        small = self.done("low", "small")[0]
        self.assertGreaterEqual(big["started_at"], blocker["finished_at"])
        self.assertGreaterEqual(small["started_at"], blocker["finished_at"])

    def test_gpu_reservation_also_holds_ram_of_low_cpu_task(self):
        """Ein wartender High-GPU-Task hält auch den RAM gegen Low-CPU-Tasks frei."""
        self.budget(ram_gb=10, vram_gb=4)
        self.task("high", "gpu_run", sec=2, resources=tiny(vram=3, ram=1))
        self.start()
        self.until(lambda: J.find("gpu_run", "high")[0] == "running", what="gpu_run läuft")
        self.task("high", "gpu_wait", sec=1, resources=tiny(vram=3, ram=7))
        self.task("low", "cpu_small", sec=1, resources=tiny(ram=4))
        gpu_run, gpu_wait = self.done("high", "gpu_run", "gpu_wait")
        cpu_small = self.done("low", "cpu_small")[0]
        self.assertGreaterEqual(cpu_small["started_at"], gpu_run["finished_at"])

    def test_low_task_runs_when_it_fits_alongside(self):
        """Vorrang heißt nicht Leerlauf: Passt der Low-Task daneben, läuft er."""
        self.task("high", "big", sec=3, resources=tiny(threads=3))
        self.start()
        self.until(lambda: J.find("big", "high")[0] == "running", what="big läuft")
        self.task("low", "small", sec=0.5, resources=tiny(threads=1))
        self.until(lambda: J.find("small", "low")[0] == "done", what="small fertig")
        self.assertEqual(J.find("big", "high")[0], "running")
        self.done("high", "big")

    def test_running_low_task_is_not_stopped(self):
        self.task("low", "long", sec=2, resources=tiny(threads=4))
        self.start()
        self.until(lambda: J.find("long", "low")[0] == "running", what="long läuft")
        self.task("high", "urgent", sec=0.5, resources=tiny(threads=4))
        long, urgent = self.done("low", "long")[0], self.done("high", "urgent")[0]
        self.assertGreaterEqual(urgent["started_at"], long["finished_at"])


class Release(Base):
    def test_draft_waits_for_release_in_any_order(self):
        (BASE / "high/compute_tasks/draft").mkdir()
        self.task("high", "a", sec=0.5, state="draft", work_package="WP-X-01")
        self.task("high", "b", sec=0.2, state="draft", work_package="WP-X-01", depends_on=["a"])
        self.start()
        time.sleep(2)
        self.assertEqual(J.find("a", "high")[0], "draft")
        J.release("high", ["b"], start=False)                # Abhängiger zuerst: darf nicht als Zyklus enden
        time.sleep(1.5)
        self.assertEqual(J.find("b", "high")[0], "open")
        J.release("high", wp="WP-X-01", start=False)
        a, b = self.done("high", "a", "b")
        self.assertGreaterEqual(b["started_at"], a["finished_at"])

    def test_submit_respects_auto_release(self):
        draft = J.submit("shell", command="true", resources=tiny(), repo="high")
        direct = J.submit("shell", command="true", resources=tiny(), repo="low")
        self.assertEqual(J.find(draft, "high")[0], "draft")
        self.assertEqual(J.find(direct, "low")[0], "open")

    def test_real_cycle_fails(self):
        self.task("low", "x", depends_on=["y"])
        self.task("low", "y", depends_on=["x"])
        self.start()
        self.until(lambda: J.find("x", "low")[0] == "failed" and J.find("y", "low")[0] == "failed", what="Zyklus erkannt")
        self.assertIn("Zyklus", J.load("x", "low")["error"])


class Files(Base):
    def test_scheduler_stays_on_and_picks_up_handwritten_task(self):
        self.start()
        time.sleep(1.5)
        self.assertIsNone(self.proc.poll(), "Scheduler darf sich bei leerer Warteschlange nicht beenden")
        (BASE / "low/compute_tasks/open").mkdir(exist_ok=True)
        self.task("low", "hand", sec=0.2, command="echo hallo")
        job = self.done("low", "hand")[0]
        self.assertTrue(job["unit"].startswith("compute-job-low-hand-"))
        self.assertIn("hallo", (BASE / "low/compute_tasks/logs/hand.log").read_text())
        self.assertIn("shell", J.read_json(BASE / "low/compute_tasks/stats.json"))

    def test_bad_files_end_in_failed_and_do_not_block(self):
        self.task("low", "bad_type", type="gibtsnicht")
        broken = BASE / "low/compute_tasks/open/kaputt.json"
        broken.write_text("{ nicht json")
        os.utime(broken, (time.time() - 60, time.time() - 60))
        self.task("low", "good", sec=0.1)
        self.start()
        self.done("low", "good")
        self.until(lambda: J.find("kaputt", "low")[0] == "failed" and J.find("bad_type", "low")[0] == "failed", what="Fehler abgelegt")
        self.assertIn("gibtsnicht", J.load("bad_type", "low")["error"])

    def test_job_survives_scheduler_restart(self):
        self.task("low", "long", sec=3)
        self.start()
        self.until(lambda: J.find("long", "low")[0] == "running", what="long läuft")
        self.proc.send_signal(signal.SIGKILL)
        self.proc.wait()
        self.proc.log.close()
        self.start()
        job = self.done("low", "long")[0]
        self.assertEqual(job["exit_code"], 0)

    def test_failed_dependency_fails_chain(self):
        self.task("low", "boom", command="exit 3")
        self.task("low", "after", depends_on=["boom"])
        self.start()
        self.until(lambda: J.find("after", "low")[0] == "failed", what="Kette fehlgeschlagen")
        self.assertIn("boom", J.load("after", "low")["error"])

    def test_same_id_in_two_repos(self):
        self.task("high", "same", sec=0.3)
        self.task("low", "same", sec=0.3)
        self.start()
        self.done("high", "same")
        self.done("low", "same")


class Bind(Base):
    def test_bound_api_stays_in_its_repo(self):
        self.task("high", "only_high")
        q = J.bind("low")
        self.assertEqual(q["find"]("only_high"), (None, None))
        self.assertEqual(q["STATS"], BASE / "low/compute_tasks/stats.json")
        job_id = q["submit"]("shell", command="true", resources=tiny(), start=False)
        self.assertEqual(q["load"](job_id)["state"], "open")
        self.assertEqual([j["id"] for j in q["jobs_in"]("open")], [job_id])
        self.assertEqual(q["cancel"](job_id), "cancelled")

    def test_repo_without_task_folder_is_skipped_and_not_created(self):
        shutil.rmtree(BASE / "low/compute_tasks")
        self.assertEqual([r.name for r in J.active_repos()], ["high"])
        self.assertFalse((BASE / "low/compute_tasks").exists())
        with self.assertRaises(ValueError):
            J.submit("shell", command="true", repo="low")

    def test_vars_and_repo_types(self):
        J.write_json(BASE / "low/compute_tasks/job_types.json", {"own": {
            "description": "x", "cmd": ["{python}", "{root}/tool.py", "*args"], "resources": tiny()}})
        job_id = J.submit("own", args=["--a"], repo="low", start=False)
        self.assertEqual(J.load(job_id, "low")["cmd"], [sys.executable, str(BASE / "low/tool.py"), "--a"])
        with self.assertRaises(ValueError):
            J.submit("own", repo="high", start=False)


class Remote(Base):
    """ssh ist hier ein Stub, der den Befehl lokal ausführt; ein Exit-Code != 0 steht für einen ausgefallenen Rechner"""

    def host(self, rc=0, **kw):
        stub = BASE / "state/ssh"
        stub.write_text(f'#!/bin/sh\nfor a; do l="$a"; done\n[ "$l" = true ] && exit 0\ncase "$l" in *query-compute-apps*) echo "12 2048 1048576"; exit 0;; esac\nsh -c "$l"; [ -e "{BASE}/state/down" ] && exit 255; exit {rc}\n')
        stub.chmod(0o755)
        J.write_json(BASE / "config/hosts.json", {"lap": {"enabled": True, "max_jobs": 1, "max_job_h": 1, "ssh": [str(stub)], "dest": "x",
                                                         "paths": {str(BASE / "high"): str(BASE / "high")}, **kw}})

    def test_runs_on_host_and_keeps_local_resources(self):
        self.host()
        self.task("high", "r", remote={"host": "lap", "est_h": 0.1}, resources=tiny(vram=0))
        self.start()
        job = self.done("high", "r")[0]
        self.assertEqual(job["on_host"], "lap")
        self.assertEqual(job["local_resources"], tiny(vram=0) | job["local_resources"])

    def test_failure_on_host_runs_locally_and_keeps_dependents(self):
        (BASE / "state/down").touch()
        self.addCleanup(lambda: (BASE / "state/down").unlink(missing_ok=True))
        self.host()
        self.task("high", "r", remote={"host": "lap", "est_h": 0.1})
        self.task("high", "after", depends_on=["r"])
        self.start()
        r, after = self.done("high", "r", "after")
        self.assertNotIn("on_host", r)
        self.assertIn("lap", r["last_error"])

    def test_second_job_stays_local_when_host_is_busy(self):
        self.host()
        self.task("high", "a", sec=2, remote={"host": "lap", "est_h": 0.1})
        self.task("high", "b", sec=2, remote={"host": "lap", "est_h": 0.1})
        self.start()
        a, b = self.done("high", "a", "b")
        self.assertEqual(sum("on_host" in j for j in (a, b)), 1)

    def test_peaks_come_from_the_host(self):
        self.host()
        self.task("high", "r", sec=1.5, remote={"host": "lap", "est_h": 0.1})
        self.start()
        job = self.done("high", "r")[0]
        self.assertEqual((job["peak_vram_gb"], job["peak_ram_gb"]), (2.0, 1.0))

    def test_big_or_unestimated_job_stays_on_the_pc(self):
        self.host()
        self.task("high", "big", remote={"host": "lap", "est_h": 5})
        self.task("high", "unknown", remote={"host": "lap"})
        self.start()
        for j in self.done("high", "big", "unknown"):
            self.assertNotIn("on_host", j)

    def test_finish_on_the_pc_leaves_the_host_running(self):
        self.host()
        self.budget(pc_off=True)
        self.task("high", "rem", remote={"host": "lap", "est_h": 0.1})
        self.task("high", "loc")
        self.start()
        self.done("high", "rem")
        self.assertEqual(J.find("loc", "high")[0], "open")
        self.budget(pc_off=False)
        self.done("high", "loc")

    def test_host_only_job_waits_for_the_host(self):
        self.host(enabled=False)
        self.task("high", "r", remote={"host": "lap", "est_h": 0.1, "only": True})
        self.start()
        time.sleep(2)
        self.assertEqual(J.find("r", "high")[0], "open")
        self.host()
        self.assertEqual(self.done("high", "r")[0]["on_host"], "lap")

    def test_disabled_host_is_not_used(self):
        self.host(enabled=False)
        self.task("high", "r", remote={"host": "lap", "est_h": 0.1})
        self.start()
        self.assertNotIn("on_host", self.done("high", "r")[0])


class Offline(Base):
    """echter worker.py gegen echten pull.py; rsync ist ein Skript, das bei gesetzter Datei OFFLINE wie ein ausgeschalteter PC scheitert"""

    def setUp(self):
        super().setUp()
        self.box = BASE / "high/compute_tasks/pull/uni"
        (self.box / "inbox").mkdir(parents=True)
        (self.box / "outbox/pending").mkdir(parents=True)
        self.home = BASE / "worker_home"
        shutil.rmtree(self.home, ignore_errors=True)
        self.c = self.home / "compute"
        (self.c / "venv/bin").mkdir(parents=True)
        (self.home / "bin").mkdir()
        self.off = self.home / "OFFLINE"
        stub = self.c / "venv/bin/rsync"
        stub.write_text(f"""#!/usr/bin/env python3
import os, sys
if os.path.exists({str(self.off)!r}):
    sys.exit(255)
a, i = [], 1
while i < len(sys.argv):
    if sys.argv[i] == "-e":
        i += 2
        continue
    x = sys.argv[i]
    a.append(x.replace("pcworker:projects/bird_population/compute_tasks/pull/uni/", {str(self.box)!r} + "/") if x.startswith("pcworker:projects") else
             ("/nonexistent/" if x.startswith("pcworker:") else x))
    i += 1
os.execvp("rsync", ["rsync", *a])
""")
        stub.chmod(0o755)
        smi = self.home / "bin/nvidia-smi"
        smi.write_text('#!/bin/sh\necho "0, GPU, 0, 0, 81920, 40, 50"\necho "1, GPU, 0, 0, 81920, 40, 50"\n')
        smi.chmod(0o755)
        shutil.copy(HOME / "source/worker/worker.py", self.c / "worker.py")
        (self.box / "outbox/worker.py").write_text((self.c / "worker.py").read_text())
        J.write_json(BASE / "config/hosts.json", {"uni": {"mode": "pull", "enabled": True, "max_jobs": 1, "max_queue": 3, "max_job_h": 48, "repo": "high",
                                                          "paths": {str(BASE / "high"): str(self.c / "bird_population")}}})
        env = {**os.environ, "HOME": str(self.home), "PATH": f"{self.home / 'bin'}:{os.environ['PATH']}", "WORKER_TICK_S": "0.3"}
        self.wlog = open(self.home / "worker.log", "ab")
        self.worker = subprocess.Popen([sys.executable, str(self.c / "worker.py")], env=env, stdout=self.wlog, stderr=subprocess.STDOUT)
        self.until(lambda: (self.box / "inbox/_worker.json").exists(), what="Worker meldet sich")

    def tearDown(self):
        self.worker.kill()
        self.worker.wait()
        self.wlog.close()
        super().tearDown()

    def job(self, name, sec, **kw):
        (BASE / "high/in.txt").write_text("x")
        self.task("high", name, command=f"sleep {sec}; mkdir -p out; cat in.txt > out/{name}.txt", remote={"host": "uni", "only": True, "est_h": 1, "push": ["in.txt"], "pull": [f"out/{name}.txt"]}, **kw)

    def pc_off(self):
        self.off.touch()
        for j in J.jobs_in("running"):
            subprocess.run(["systemctl", "--user", "stop", f"{j['unit']}.scope"], capture_output=True)
        self.proc.kill()
        self.proc.wait()
        self.proc.log.close()
        self.proc = None

    def test_queue_runs_and_results_wait_while_the_pc_is_off(self):
        self.job("first", 3, priority=5)
        self.job("second", 1)
        self.start()
        self.until(lambda: len(J.jobs_in("running")) == 2, what="beide beim Worker")
        self.until(lambda: (self.c / "bird_population/in.txt").exists() and all((self.c / "box" / n / "staged").exists() for n in ("first", "second")), what="Eingaben geholt")
        self.pc_off()
        self.assertTrue((self.box / "outbox/pending/first.json").exists())
        self.until(lambda: all((self.c / "box" / n / "final.json").exists() for n in ("first", "second")), what="beide fertig, während der PC aus ist")
        self.assertFalse((BASE / "high/out").exists())
        os.utime(self.box / "inbox/_worker.json", (time.time() - 3600, time.time() - 3600))
        self.off.unlink()
        self.start()
        first, second = self.done("high", "first", "second")
        self.assertEqual(first["on_host"], "uni")
        self.assertEqual((BASE / "high/out/first.txt").read_text(), "x")
        self.assertEqual((BASE / "high/out/second.txt").read_text(), "x")
        self.until(lambda: not (self.c / "box/first").exists() and not (self.box / "outbox/pending/first.json").exists(), what="aufgeräumt")

    def test_cancel_stops_the_job_on_the_worker(self):
        self.job("long", 60)
        self.start()
        self.until(lambda: J.find("long", "high")[0] == "running" and (self.c / "box/long/pid").exists(), what="läuft beim Worker")
        pid = int((self.c / "box/long/pid").read_text())
        (BASE / "high/compute_tasks/running/long.cancel").touch()
        self.until(lambda: J.find("long", "high")[0] != "running", what="abgebrochen")
        self.until(lambda: not (self.box / "outbox/pending/long.json").exists(), what="Auftrag weg")
        self.until(lambda: not Path(f"/proc/{pid}").exists() or "Z" in Path(f"/proc/{pid}/stat").read_text().split()[2], what="Prozess beendet")


class OneShot(Base):
    def test_window_parks_running_tasks_and_ends_by_itself(self):
        past, soon = J.now(), (time.time() + 6)
        import datetime
        until = datetime.datetime.fromtimestamp(soon).isoformat(timespec="seconds")
        self.task("high", "running_one", sec=60)
        self.start()
        self.until(lambda: J.find("running_one", "high")[0] == "running", what="läuft")
        self.budget(pc_off_at=past, pc_stop_at=past, pc_off_until=until)
        self.task("high", "new_one", sec=0.2)
        self.until(lambda: J.find("running_one", "high")[0] == "open", what="zurück in der Warteschlange")
        self.assertEqual(J.find("new_one", "high")[0], "open")
        j = J.load("running_one", "high")
        self.assertNotIn("error", j)
        self.done("high", "new_one", timeout=20)


class Pull(Base):
    """Der Worker wird hier durch Dateien in inbox/ gespielt; worker.py selbst läuft nur im Container."""

    def setUp(self):
        super().setUp()
        J.write_json(BASE / "config/hosts.json", {"uni": {"mode": "pull", "enabled": True, "max_jobs": 2, "max_job_h": 48, "repo": "high",
                                                          "paths": {str(BASE / "high"): "/there"}}})
        self.box = BASE / "high/compute_tasks/pull/uni"
        (self.box / "inbox").mkdir(parents=True)

    def beat(self, **kw):
        J.write_json(self.box / "inbox/_worker.json", {"running": [], "free": 2, **kw})

    def answer(self, job, rc=0):
        self.until(lambda: (self.box / f"outbox/pending/{job}.json").exists(), what="Task liegt bereit")
        files = self.box / "inbox" / job / "files"
        (files / "out").mkdir(parents=True)
        (files / "out/a.txt").write_text("ok")
        (files / "evil.txt").write_text("nein")
        J.write_json(self.box / "inbox" / job / "state.json", {"rc": rc, "gpu": 2, "ram_gb": 1.5, "vram_gb": 4.0})

    def test_result_is_collected_by_pattern_only(self):
        self.beat()
        (BASE / "high/in.txt").write_text("x")
        self.task("high", "r", remote={"host": "uni", "est_h": 1, "push": ["in.txt"], "pull": ["out/*"]})
        self.start()
        self.answer("r")
        job = self.done("high", "r")[0]
        self.assertEqual(job["on_host"], "uni")
        self.assertEqual(job["peak_vram_gb"], 4.0)
        self.assertTrue((BASE / "high/out/a.txt").exists())
        self.assertFalse((BASE / "high/evil.txt").exists())
        self.assertFalse((self.box / "outbox/pending/r.json").exists())

    def test_stale_heartbeat_keeps_the_job_on_the_pc(self):
        self.beat()
        old = time.time() - 600
        os.utime(self.box / "inbox/_worker.json", (old, old))
        self.task("high", "r", remote={"host": "uni", "est_h": 1})
        self.start()
        self.assertNotIn("on_host", self.done("high", "r")[0])

    def test_failure_on_the_worker_runs_on_the_pc(self):
        self.beat()
        self.task("high", "r", remote={"host": "uni", "est_h": 1, "pull": ["out/*"]})
        self.task("high", "after", depends_on=["r"])
        self.start()
        self.answer("r", rc=3)
        r, _ = self.done("high", "r", "after")
        self.assertNotIn("on_host", r)
        self.assertIn("uni", r["last_error"])


class WorkPackages(Base):
    def test_ids_of_both_formats(self):
        self.assertEqual(WP.wp_id("WP-A-01 Rahmen und Vorab.md"), "WP-A-01")
        self.assertEqual(WP.wp_id("WP-089-main-cat-chef.md"), "WP-089")

    def test_overview_and_phase(self):
        for sub in ("wp/open", "wp/done"):
            (BASE / "high" / sub).mkdir(parents=True)
        (BASE / "high/wp/open/WP-F-10 Zehn.md").write_text("# WP-F-10 · Zehn\n\n**Abhängig von:** – · **Aufwand:** ~3 h GPU · **Status:** offen\n")
        (BASE / "high/wp/open/WP-F-02 Zwei.md").write_text("# WP-F-02 · Zwei\n\n**Aufwand:** 1 h · **Status:** aufgegangen in WP-F-10\n")
        (BASE / "high/wp/done/WP-F-01 Eins.md").write_text("# WP-F-01 · Eins\n")
        (BASE / "low/wp/open").mkdir(parents=True)
        (BASE / "low/wp/open/WP-089-main.md").write_text("# WP-089: Titel\n- Phase: lauf (seit 2026-01-01T00:00:00)\n")
        data = J.read_json(BASE / "config/repos.json")
        data["repos"]["high"]["work_packages"] = [{"label": "Bereich", "path": "wp"}]
        data["repos"]["low"]["work_packages"] = [{"label": "F", "path": "wp"}]
        J.write_json(BASE / "config/repos.json", data)
        self.task("high", "t", state="draft", work_package="WP-F-10")
        view = WP.overview("high")
        self.assertEqual((view["open"], view["done"]), (2, 1))
        self.assertEqual([r["wp"] for r in view["rows"]], ["WP-F-02", "WP-F-10"])
        self.assertEqual(view["rows"][1]["effort"], "~3 h GPU")
        self.assertEqual(view["rows"][1]["title"], "Zehn")
        self.assertEqual(view["rows"][1]["tasks"]["draft"], 1)
        self.task("low", "x", work_package="WP-089")
        rows = WP.phase_status({})
        self.assertEqual([(r["wp"], r["status"], r["open"]) for r in rows], [("WP-089", "läuft", 1)])


if __name__ == "__main__":
    unittest.main()
