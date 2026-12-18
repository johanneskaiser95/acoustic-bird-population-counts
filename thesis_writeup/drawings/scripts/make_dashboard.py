#!/usr/bin/env python3
"""Screenshot des Scheduler-Dashboards mit einem Beispielzustand (PC, Cluster und Laptop eingeschaltet).

Warum: Im Alltag sind Laptop und Cluster selten gleichzeitig an. Das Skript liefert die echte Seite
(scheduler/dashboard/index.html) aus, ersetzt aber die Antwort von /api/state durch dashboard_beispiel.json.
Die Bildunterschrift in der Arbeit nennt das Bild deshalb "Beispielzustand".
    python drawings/scripts/make_dashboard.py  ->  drawings/images/dashboard.png   (braucht firefox)
"""
import json, subprocess, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
INDEX = Path("/home/johannes/projects/scheduler/dashboard/index.html")
FIX = json.loads((HERE / "dashboard_beispiel.json").read_text())
OUT = HERE.parent / "images/dashboard.png"
PORT, SIZE = 8791, "1500,770"   # Rechner, Pipeline und Zielkacheln; mehr passt nicht auf die eine Seite


def state() -> dict:
    """Zeiten relativ zu jetzt, damit Laufzeiten und Verläufe plausibel bleiben."""
    s, now = json.loads(json.dumps(FIX["state"])), time.time()
    s["now"] = now
    s["pipeline"]["sched"]["ts"] = now
    for m in s["machines"]:
        m["seen"] = now - 3
    for j in s["pipeline"]["running"]:
        j["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now - j.pop("_seit_s")))
    for key in ("history",):
        s[key] = [[round(now - 3600 + r[0]), *r[1:]] for r in s[key]]
    s["remote_history"] = {k: [[round(now - 3600 + r[0]), *r[1:]] for r in v] for k, v in s["remote_history"].items()}
    return s


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        p = self.path.split("?")[0]
        body, ctype = {"/": (INDEX.read_bytes(), "text/html; charset=utf-8"),
                       "/api/state": (json.dumps(state()).encode(), "application/json"),
                       "/api/dashboard": (json.dumps(FIX["dashboard"]).encode(), "application/json"),
                       "/api/thesis": (json.dumps(FIX["thesis"]).encode(), "application/json")}.get(p, (b"{}", "application/json"))
        self.send_response(200); self.send_header("Content-Type", ctype); self.end_headers(); self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory(dir=HERE) as prof:   # Snap-Firefox darf nicht nach /tmp
        subprocess.run(["firefox", "--headless", "--profile", prof, f"--window-size={SIZE}", f"--screenshot={OUT}",
                        f"http://127.0.0.1:{PORT}/"], check=True, timeout=120)
    print("wrote", OUT)
