# Compute-Tasks

Ein Task ist eine JSON-Datei in `<repo>/compute_tasks/`. Der Ordner ist sein Zustand, der Dateiname seine ID (`A-Z a-z 0-9 _ . -`).

```
draft/ → open/ → running/ → done/ | failed/
```

- `draft/`: geschrieben, wartet auf Freigabe. Startet erst nach `./scheduler.sh release --repo R --wp WP-F-01`.
- `open/`: der Scheduler startet ihn, sobald er passt.
- Alles ab `running/` verwaltet der Scheduler. Logs: `compute_tasks/logs/<id>.log`.

`submit` legt je nach `auto_release` des Repos in `draft/` (`false`) oder `open/` (`true`) an. Eine Datei von Hand
abzulegen geht genauso; Befehl und fehlende Felder ergänzt der Scheduler beim Freigeben oder Einlesen.

## Datei

`compute_tasks/draft/WP-F-01_train.json` (Werte beispielhaft):

```json
{
  "title": "Vocos bis zur Konvergenz",
  "work_package": "WP-F-01",
  "type": "python_gpu",
  "script": "data_gen/vocoder_vocos.py",
  "args": ["--resume", "--hours", "12"],
  "priority": 5,
  "depends_on": [],
  "resources": {"ram_gb": 16, "vram_gb": 14, "cpu_threads": 4, "timeout_s": 72000},
  "outputs": ["data_gen/work/vocoder/vocos/last.pt"]
}
```

| Feld | Pflicht | Bedeutung |
|---|---|---|
| `type` | ja | aus `./scheduler.sh types --repo R`; `python_gpu`, `python_cpu`, `shell` gibt es überall |
| `script` | je nach Typ | relativ zur Wurzel des Repos |
| `command` | bei `shell` | Shell-Befehl |
| `args` | nein | Argumente fürs Skript |
| `title`, `work_package` | empfohlen | `work_package` ist die WP-Nummer, darüber zählt das Dashboard die Tasks |
| `priority` | nein | nur innerhalb des Repos, höher zuerst, Standard 0 |
| `depends_on` | nein | IDs aus demselben Repo |
| `cwd` | nein | relativ zur Wurzel des Repos, Standard `.` |
| `resources` | siehe unten | `ram_gb`, `vram_gb`, `cpu_threads`, `timeout_s` |
| `outputs` | nein | nur zur Information, wird nicht geprüft |

## Worauf es ankommt

- **Timeout angeben.** Ohne Angabe gilt der Wert des Typs, bei `python_gpu` 1 h. Ein langes Training würde abgebrochen.
- **Ressourcen ehrlich schätzen.** Fehlen Messwerte, gelten die Standardwerte des Typs. Nach dem ersten erfolgreichen Lauf
  lernt der Scheduler Spitzenwerte je Typ und Skript. `vram_gb` größer 0 macht den Task zum GPU-Task.
- **`ram_gb` gilt für den ganzen Prozessbaum,** also auch für Worker. Das Limit liegt beim 1,6-Fachen plus 2 GB, Swap ist aus.
- **Nach Speichermangel startet das Skript einmal neu** mit dem 1,5-Fachen. Lange Läufe brauchen deshalb einen Resume. Andere
  Fehler werden nicht wiederholt.
- **Schritte als eigene Tasks** über `depends_on` verketten. Scheitert ein Task, scheitern alle, die von ihm abhängen.
- **Abhängigkeiten zuerst anlegen.** Eine ID, die es noch gar nicht gibt, lässt den Task scheitern. In `draft/` ist die
  Reihenfolge egal, wenn die ganze Kette gemeinsam freigegeben wird.
- **GPU pinnen ist nicht nötig,** es gibt eine GPU. `COMPUTE_JOB_ID` steht im Task als Umgebungsvariable.

## Regeln für Agenten

- Rechenaufgaben (GPU, Modelle laden, CPU über ~10 min) nie direkt starten, sondern als Task anlegen.
- Nicht auf Tasks warten: Task anlegen, Sitzung beenden, später Ergebnis prüfen.
- Bei Speichermangel warten und neu starten, nie fremde Prozesse beenden.
- Das WP erklärt das Warum, der Task den Befehl. Den Befehl nicht zusätzlich ins WP kopieren.
