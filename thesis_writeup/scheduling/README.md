# Scheduler für die Rechenaufgaben der Masterarbeit

Kopie des Schedulers aus Abschnitt 4.2: eine Warteschlange auf dem PC, die Tasks auf PC, Laptop und Uni-Cluster
verteilt, dazu das Dashboard. Original: `~/projects/scheduler`. Das Format der Tasks steht in [TASKS.md](TASKS.md).

## PC

```
./scheduler.sh start | stop | status [--repo R]          # Scheduler als systemd-User-Dienst
./dashboard.sh [--stop]                                  # Dashboard starten und öffnen: http://127.0.0.1:8090/
./scheduler.sh submit <typ> --repo R [--script s] [--wp WP] [--after ids] -- args
./scheduler.sh release --repo R (IDs | --wp WP)          # Entwürfe aus draft/ freigeben
./scheduler.sh show <id> | wait <ids> | cancel <id> | types [--repo R]
python3 -m unittest discover tests                       # Dummy-Repos und sleep-Tasks, keine GPU-Last
```

Laufende Tasks leben in eigenen systemd-Scopes. `stop` oder ein Absturz beendet sie nicht, der nächste Start übernimmt
sie. Zum Anhalten dient `drain` in `config/budget.json` (Knopf „finish“ im Dashboard): Laufendes endet, Neues startet nicht.

| Was | Wo |
|---|---|
| Repos, Prioritäten, Python je Repo, WP-Ordner | `config/repos.json` |
| RAM, VRAM, Threads, Auslastungsziele, `drain` | `config/budget.json` |
| Task-Typen (`python_gpu`, `python_cpu`, `shell`) | `config/job_types.json` |
| Laptop und Cluster, Pfadübersetzung | `config/hosts.json` (Platzhalter `<uni-user>`, `<laptop>.<tailnet>` eintragen) |
| Schleife, Reservierung, OOM-Neustart | `source/scheduler.py` |
| CLI und Warteschlange | `source/taskqueue.py` |
| Laptop per SSH | `source/remote.py` |
| Cluster: Aufträge bereitlegen, Ergebnisse abholen | `source/pull.py` |
| Laufzeitstand (nicht im Repo) | `state/` |

## Uni-Cluster

Der Cluster ist von außen nicht erreichbar und holt sich die Aufträge deshalb selbst über Tailscale ab. Der PC legt
sie in `bird_population/compute_tasks/pull/uni/outbox/`, und der Cluster schreibt die Ergebnisse nach `inbox/`.

| Datei | Wo sie läuft | Aufgabe |
|---|---|---|
| `source/worker/setup.sh` | Cluster, einmal | legt `~/compute/` an: SSH-Schlüssel, Python-Umgebung, `worker.py`, `start.sh` |
| `source/worker/worker.py` | Cluster | holt Aufträge, verteilt sie auf freie A100, schickt Ergebnisse zurück |
| `source/worker/requirements.txt` | Cluster | Paketstand der Umgebung, identisch mit dem PC |
| `source/worker/gate.sh` | PC | erzwungener Befehl für den Schlüssel des Clusters: nur `outbox/` lesen und `inbox/` schreiben |

Einrichten auf dem Cluster (`meinpc` ist dort der SSH-Name des PCs):

```
ssh meinpc 'cat ~/projects/scheduler/source/worker/setup.sh' | bash
~/compute/start.sh        # nach jedem Neustart des Pods: Tailscale und Worker starten
touch ~/compute/STOP      # Worker anhalten: keine neuen Aufträge mehr
```

Wie viel der Cluster übernimmt, steht in `config/hosts.json` unter `uni`: `max_jobs`, `max_job_h` (längere Tasks bleiben
auf dem PC) und `foreign_jobs` (eigene Jobs auf GPUs, die andere belegen). Die Skripte erwarten den Scheduler unter
`~/projects/scheduler`. Liegt er woanders, sind die Pfade in `setup.sh` und `gate.sh` anzupassen.
