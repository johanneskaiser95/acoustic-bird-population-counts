#!/bin/bash
# Einmal im Container ausführen: ssh meinpc 'cat ~/projects/scheduler/source/worker/setup.sh' | bash (das Skript kommt über stdin, darum ssh -n)
# Legt einen eingeschränkten Schlüssel an, baut die Python-Umgebung und startet den Worker im Hintergrund. Mehrfach ausführbar.
set -e
C=$HOME/compute; mkdir -p "$C"
KEY=$HOME/.ssh/compute_worker
[ -f "$KEY" ] || ssh-keygen -q -t ed25519 -f "$KEY" -N "" -C compute-worker@uni
ssh -n meinpc "grep -qF '$(cut -d' ' -f2 "$KEY.pub")' ~/.ssh/authorized_keys || echo 'restrict,command=\"/home/johannes/projects/scheduler/source/worker/gate.sh\" $(cat "$KEY.pub")' >> ~/.ssh/authorized_keys"
grep -q '^Host pcworker' ~/.ssh/config || cat >> ~/.ssh/config <<CFG

Host pcworker
    HostName ubi
    User johannes
    IdentityFile $KEY
    IdentitiesOnly yes
    ServerAliveInterval 30
    ProxyCommand $HOME/tailscale/tailscale --socket=$HOME/.tailscale/tailscaled.sock nc %h %p
CFG
ssh -n meinpc 'cat ~/projects/scheduler/source/worker/worker.py' > "$C/worker.py"
ssh -n meinpc 'cat ~/projects/bird_population/compute_tasks/pull/uni/requirements.txt' > "$C/requirements.txt"
cat > "$C/start.sh" <<'RUN'
#!/bin/bash
# Nach einem Pod-Neustart ausführen; nur $HOME bleibt erhalten
C=$HOME/compute
pgrep -f tailscaled >/dev/null || { nohup $HOME/tailscale/tailscaled --tun=userspace-networking --state=$HOME/.tailscale/tailscaled.state --socket=$HOME/.tailscale/tailscaled.sock > $HOME/.tailscale/tailscaled.log 2>&1 & sleep 5; }
[ -e $C/ENV_OK ] || { echo "Umgebung noch nicht fertig"; exit 1; }
pkill -f "$C/run_worker.sh"; pkill -f "^$C/venv/bin/python $C/worker.py"
rm -f $C/STOP
cat > $C/run_worker.sh <<LOOP
#!/bin/bash
# Startet den Worker nach einem Absturz oder einer neuen Fassung neu
while [ ! -e $C/STOP ]; do $C/venv/bin/python $C/worker.py >> $C/worker.log 2>&1; sleep 20; done
LOOP
chmod +x $C/run_worker.sh
nohup $C/run_worker.sh > /dev/null 2>&1 &
echo "Worker gestartet, Log: $C/worker.log"
RUN
chmod +x "$C/start.sh"
# --no-deps: requirements.txt ist der vollständige Stand vom PC; dort wurden Konflikte per Hand gelöst, pip würde sie ablehnen
nohup bash -c "
  [ -x '$C/venv/bin/rsync' ] || conda create -y -q -p '$C/venv' -c conda-forge python=3.12 rsync
  '$C/venv/bin/rsync' -a -e 'ssh -F $HOME/.ssh/config' pcworker:projects/bird_population/compute_tasks/pull/uni/outbox/pending/ '$C/pending/' && echo VERBINDUNG_OK
  '$C/venv/bin/python' -m pip install --no-deps --progress-bar off --extra-index-url https://download.pytorch.org/whl/cu130 -r '$C/requirements.txt' && touch '$C/ENV_OK' && '$C/start.sh'
" > "$C/setup.log" 2>&1 < /dev/null &
echo "OK: Umgebung wird im Hintergrund gebaut, Log: $C/setup.log"
