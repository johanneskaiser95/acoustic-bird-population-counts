#!/usr/bin/env python3
"""Ein Task auf einem anderen Rechner: Eingaben hin, rechnen, Ergebnisse zurück. Läuft im Scope des Schedulers.
Jeder Exit-Code außer 0 schickt den Task zurück auf den PC (scheduler.py, to_local); deshalb ist hier nichts abzufangen.
Aufruf: remote.py <host> <remote-json> <befehl...>; das aktuelle Verzeichnis ist die Wurzel des Repos."""
import glob
import json
import os
import shlex
import subprocess
import sys
import threading
import taskqueue as J

PEAK_S = 5
# je GPU-Prozess: PID, VRAM in MiB, höchster RAM in kB. Jede Compute-App zählt zum Task, also max_jobs = 1 lassen.
PEAK_CMD = ("nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | while IFS=', ' read -r p m; "
            "do echo \"$p $m $(awk '/VmHWM/{print $2}' /proc/$p/status)\"; done")


def rsync(cfg: dict, *args: str) -> None:
    subprocess.run(["rsync", "-a", "--relative", "--exclude=__pycache__", "-e", shlex.join(cfg["ssh"]), *args], check=True)


def watch_peaks(cfg: dict, path, stop: threading.Event) -> None:
    """schreibt die Spitzen nach <logs>/<id>.peak; der Scheduler liest sie, ein Aussetzer hier stört den Task nicht"""
    ram = vram = 0.0
    while True:
        out = subprocess.run([*cfg["ssh"], cfg.get("dest", ""), "sh -c " + shlex.quote(PEAK_CMD)], capture_output=True, text=True).stdout
        rows = [l.split() for l in out.splitlines() if len(l.split()) == 3 and l.split()[0].isdigit()]
        vram = max(vram, sum(float(r[1]) for r in rows) / 1024)
        ram = max(ram, sum(float(r[2]) for r in rows) / 1024 ** 2)
        J.write_json(path, {"ram_gb": round(ram, 2), "vram_gb": round(vram, 2)})
        if stop.wait(PEAK_S):
            return


def main() -> int:
    host, spec, cmd = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3:]
    cfg = J.read_json(J.CONFIG / "hosts.json", {})[host]
    root = J.repos()[spec["repo"]].root
    target = cfg["paths"][str(root)]
    dest = cfg.get("dest", "")
    if spec.get("push"):
        files = [f"./{p}" for pat in spec["push"] for p in sorted(glob.glob(pat, recursive=True))]
        subprocess.run([*cfg["ssh"], dest, f"mkdir -p {shlex.quote(target)}"], check=True)
        rsync(cfg, *files, f"{dest}:{target}/")
    line = shlex.join(cmd)
    line = " ".join([*spec.get("env", []), line])     # etwa eine kleinere Batch für weniger VRAM
    for local, there in cfg["paths"].items():
        line = line.replace(local, there)
    stop = threading.Event()
    peak = J.repos()[spec["repo"]].logs / f"{os.environ.get('COMPUTE_JOB_ID', 'unknown')}.peak"
    threading.Thread(target=watch_peaks, args=(cfg, peak, stop), daemon=True).start()
    # -tt: bricht die Verbindung ab, beendet das Hangup auch den Prozess drüben; sh, weil die Login-Shell fish sein kann
    rc = subprocess.run([*cfg["ssh"], "-tt", dest, "sh -c " + shlex.quote(f"cd {shlex.quote(target)} && {line}")]).returncode
    stop.set()
    if rc:
        return rc
    pulls = [f"{dest}:{target}/./{p}" for p in spec.get("pull") or []]
    if pulls:
        # erst alles ohne die Fertig-Marke: reißt die Verbindung ab, gilt der Task nicht als fertig
        if spec.get("marker"):
            rsync(cfg, f"--exclude={spec['marker']}", *pulls, ".")
        rsync(cfg, *pulls, ".")
    return 0


if __name__ == "__main__":
    sys.exit(main())
