"""Provision new lab PCs from the chefe (lab/chefe/): kit + artifacts (pulled over LAN from a seed PC) + setup + status window.

  python provision.py 9.05=<ip> 9.07=<ip>

Each new PC needs: Ubuntu booted, user ceitelabinfo logged in, sshd running, and the chefe public key
in ~/.ssh/authorized_keys. Artifacts are pulled from the seed PCs' HTTP share (not from Google Drive).
Progress goes to provision_<name>.log next to this file; on success the PC is added to hosts.json.
"""
import concurrent.futures as cf, json, os, subprocess, sys, tempfile, threading, time
HERE = os.path.dirname(os.path.abspath(__file__))
KEY = os.path.expanduser(r"~\.ssh\id_ed25519_lab")
SSH = r"C:\Windows\System32\OpenSSH\ssh.exe"; SCP = r"C:\Windows\System32\OpenSSH\scp.exe"
REPO_LOCAL = os.path.abspath(os.path.join(HERE, "..", ".."))  # repo root (this file lives in lab/chefe/)
HOSTS_FILE = os.path.join(HERE, "hosts.json")
_HOSTS_LOCK = threading.Lock()  # um thread por PC: protege o read-modify-write de hosts.json
PORT = 8800
NOWIN = 0x08000000

def load_hosts() -> dict:
    # lazy: erro claro em vez de crash na importação quando o arquivo ainda não existe
    try:
        with open(HOSTS_FILE, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise SystemExit(f"hosts.json não encontrado em {HOSTS_FILE}. Copie hosts.example.json para hosts.json e ajuste os IPs.")

def seeds_from_hosts(hosts: dict) -> list:
    # seeds = PCs já montados (servem ~/dory-lab/src por HTTP): as 3 primeiras entradas de hosts.json
    return list(hosts.values())[:3]

def _atomic_write_text(path, text):
    # temp no mesmo diretório + os.replace: quem lê hosts.json (dashboard) nunca vê arquivo truncado
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=f".{os.path.basename(path)}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try: os.unlink(tmp)
        except OSError: pass
        raise

def add_host(name, ip):
    with _HOSTS_LOCK:
        hosts = load_hosts(); hosts[name] = ip
        _atomic_write_text(HOSTS_FILE, json.dumps(dict(sorted(hosts.items())), indent=2) + "\n")

def ssh(ip, cmd, t=120):
    p = subprocess.run([SSH, "-n", "-i", KEY, "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=8",
                        "ceitelabinfo@" + ip, cmd], capture_output=True, timeout=t, stdin=subprocess.DEVNULL, creationflags=NOWIN)
    return p.returncode, (p.stdout + p.stderr).decode("utf-8", "replace")

def scp(ip, local, remote):
    p = subprocess.run([SCP, "-i", KEY, "-o", "BatchMode=yes", local, f"ceitelabinfo@{ip}:{remote}"], capture_output=True,
                       timeout=120, stdin=subprocess.DEVNULL, creationflags=NOWIN)
    if p.returncode: raise RuntimeError(p.stderr.decode("utf-8", "replace"))

def ensure_seed(seed):
    # idempotent: start a read-only HTTP share of ~/dory-lab/src on the seed if not running.
    # Fire-and-forget Popen: Windows OpenSSH keeps the session open while a backgrounded child lives.
    rc, o = ssh(seed, f"ss -ltn | grep -q ':{PORT} ' && echo UP", 20)
    if "UP" in o: return
    subprocess.Popen([SSH, "-n", "-i", KEY, "-o", "BatchMode=yes", "ceitelabinfo@" + seed,
                      f"cd ~/dory-lab/src && setsid nohup python3 -m http.server {PORT} > ~/dory-lab/seed_http.log 2>&1 < /dev/null &"],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=NOWIN)
    time.sleep(4)

def provision(name, ip, seed):
    log = open(os.path.join(HERE, f"provision_{name}.log"), "a", encoding="utf-8")
    def say(m):
        line = f"[{time.strftime('%H:%M:%S')}] {name} {m}"; print(line, flush=True); log.write(line + "\n"); log.flush()
    rc, o = ssh(ip, "hostname; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader", 30)
    if rc: say("SEM ACESSO SSH: " + o.strip()[:200]); return False
    say("conectado: " + o.strip().replace("\n", " | "))
    rc, o = ssh(ip, "mkdir -p ~/dory-lab/src ~/dory-lab/tune && cd ~/dory-lab && rm -rf repo && "
                    "curl -sL https://codeload.github.com/Arthur-galvao/experimentos-llm-local/tar.gz/refs/heads/main | tar xz && "
                    "mv experimentos-llm-local-main repo && echo kit-ok", 180)
    if "kit-ok" not in o: say("falha ao baixar kit: " + o[-300:]); return False
    for f, dst in [(os.path.join(REPO_LOCAL, "lab", "tune_vllm.py"), "dory-lab/repo/lab/tune_vllm.py"),
                   (os.path.join(REPO_LOCAL, "lab", "tune_queue.sh"), "dory-lab/repo/lab/tune_queue.sh"),
                   (os.path.join(HERE, "lab_status.py"), "dory-lab/lab_status.py"),
                   (os.path.join(HERE, "show_status.sh"), "dory-lab/show_status.sh")]:
        scp(ip, f, dst)
    rc, o = ssh(ip, "cd ~/dory-lab/repo && bash lab/lab_check.sh 2>&1 | grep -E 'BLOQUEIO|Resumo'", 300)
    say("lab_check: " + o.strip().replace("\n", " | ")[:300])
    if "BLOQUEIO]" in o: say("PARADO: lab_check acusou bloqueio"); return False
    # fail-closed: sem rc 0 e sem linha de resumo, não há prova de que o lab passou
    if rc != 0 or "Resumo" not in o: say(f"PARADO: lab_check sem resumo válido (rc={rc})"); return False
    ensure_seed(seed)
    say(f"baixando artefatos do seed {seed} (~8,5 GiB pela LAN)...")
    rc, o = ssh(ip, f"cd ~/dory-lab/src && wget -q -r -np -nH -e robots=off -R 'index.html*' http://{seed}:{PORT}/coder-comprimido/ ; "
                    "find coder-comprimido -type f | wc -l; du -sh coder-comprimido", 3600)
    say("artefatos: " + o.strip().replace("\n", " | "))
    say("rodando lab_setup.sh (~5 min)...")
    rc, o = ssh(ip, "cd ~/dory-lab/repo && bash lab/lab_setup.sh ~/dory-lab/src/coder-comprimido > ~/dory-lab/setup_run.log 2>&1; "
                    "tail -n 4 ~/dory-lab/setup_run.log; test -f ~/dory-lab/setup_ok.json && echo SETUP_OK", 3600)
    if "SETUP_OK" not in o: say("SETUP FALHOU: " + o[-500:]); return False
    say("setup OK")
    rc, o = ssh(ip, "bash ~/dory-lab/show_status.sh", 30); say("janela de status: " + o.strip())
    add_host(name, ip)
    say("adicionado ao dashboard (hosts.json)")
    return True

if __name__ == "__main__":
    targets = [a.split("=", 1) for a in sys.argv[1:]]
    if not targets: sys.exit(__doc__)
    seeds = seeds_from_hosts(load_hosts())
    if not seeds: sys.exit(f"{HOSTS_FILE} sem PCs semente: preencha como em hosts.example.json")
    with cf.ThreadPoolExecutor(len(targets)) as ex:
        res = list(ex.map(lambda t: provision(t[1][0], t[1][1], seeds[t[0] % len(seeds)]), enumerate(targets)))
    print("RESUMO:", dict(zip([t[0] for t in targets], res)))
