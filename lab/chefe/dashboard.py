"""Dory lab dashboard: the single canonical one. Runs on the chefe PC (Windows).

Polls every PC in hosts.json over SSH with a read-only probe and serves index.html plus a JSON API
on 127.0.0.1. Standard library only.

    GET /                page
    GET /api             full snapshot
    GET /api?since=<ts>  same, but hist/cluster_hist only carry samples newer than <ts>

Environment:
    DASH_PORT           port (default 8765)
    LAB_HOSTS_FILE      hosts.json path (default: next to this file)
    LAB_REPORTS_DIR     folder with {quality,nothink,efficient49}_report.json (default: ./lab_results)
    LAB_PROVISION_FILE  provisioning status json (default: ./provision_status.json)
"""
from __future__ import annotations

import base64
import json
import os
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

BASE = Path(__file__).resolve().parent
HOSTS_FILE = Path(os.environ.get("LAB_HOSTS_FILE") or BASE / "hosts.json")
HTML_PATH = BASE / "index.html"
REPORTS_DIR = Path(os.environ.get("LAB_REPORTS_DIR") or BASE / "lab_results")
PROVISION_FILE = Path(os.environ.get("LAB_PROVISION_FILE") or BASE / "provision_status.json")

KEY = os.path.expanduser(r"~\.ssh\id_ed25519_lab")
SSH = r"C:\Windows\System32\OpenSSH\ssh.exe"
PORT = int(os.environ.get("DASH_PORT") or "8765")
NOWIN = 0x08000000  # CREATE_NO_WINDOW: no console flash per poll

POLL_S = 4.0
MAX_BACKOFF_S = 15.0
HIST_LEN = 300          # 20 min at 4 s
RESULTS_EVERY = 7       # tuning results are only re-read on every 7th poll
TOK_STALE_S = 900       # a log not tied to a running process counts as live for this long

GEN_JOBS = ("quality", "nothink", "efficient49", "shard", "bench")
GPU_JOBS = GEN_JOBS + ("probe", "vllm")
JOBS = (
    # key, counts key in the probe, target, field with the deduplicated total in the report
    ("quality", "quality_done", 32, "n_merged"),
    ("nothink", "nothink_done", 500, "n_problems"),
    ("efficient49", "eff49_done", 49, "n_problems"),
)

REMOTE_PROBE_SRC = r"""
import glob, json, os, re, socket, subprocess, sys, time
H = os.path.expanduser("~/dory-lab")
want_res = "--results" in sys.argv
def sh(cmd, t=5):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    except Exception as e:
        return type("R", (), {"returncode": 1, "stdout": "", "stderr": str(e)})()

gpu = {}
gpu_err = None
r_gpu = sh("nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,driver_version --format=csv,noheader,nounits")
if r_gpu.returncode == 0 and r_gpu.stdout.strip():
    parts = [x.strip() for x in r_gpu.stdout.strip().splitlines()[0].split(",")]
    if len(parts) >= 7:
        try:
            gpu = {
                "name": parts[0],
                "util": int(float(parts[1])),
                "mem_used": int(float(parts[2])),
                "mem_total": int(float(parts[3])),
                "temp": int(float(parts[4])),
                "power": float(parts[5]),
                "driver": parts[6],
            }
        except Exception:
            gpu_err = r_gpu.stdout.strip()[:200]
else:
    msg = (r_gpu.stderr or r_gpu.stdout or "nvidia-smi failed").strip().splitlines()
    gpu_err = (msg[0] if msg else "nvidia-smi failed")[:200]

ram = {}
try:
    mi = {}
    with open("/proc/meminfo") as f:
        for ln in f:
            k, v = ln.split(":", 1)
            mi[k] = int(v.strip().split()[0])
    tot = mi.get("MemTotal", 0) // 1024
    avail = mi.get("MemAvailable", 0) // 1024
    ram = {"total_mib": tot, "used_mib": max(0, tot - avail)}
except Exception:
    pass

cpu_load = None
try:
    cpu_load = round(float(open("/proc/loadavg").read().split()[0]), 2)
except Exception:
    pass

uptime_s = None
try:
    uptime_s = int(float(open("/proc/uptime").read().split()[0]))
except Exception:
    pass

disk_free_gib = None
try:
    st = os.statvfs(os.path.expanduser("~"))
    disk_free_gib = round(st.f_bavail * st.f_frsize / (1024 ** 3), 1)
except Exception:
    pass

setup_ok = os.path.isfile(H + "/setup_ok.json")
seed_http = ":8800 " in sh("ss -ltn 2>/dev/null").stdout
procs = [
    ln.strip() for ln in sh("pgrep -fa 'wget|lab_setup|run_lab_shard|probe_lab|lab_bench|tune_vllm|http\\.server 8800|VLLM::EngineCore' | grep -v pgrep").stdout.splitlines()
    # launcher shells quote the whole job command line, so they would look like the job itself
    if ln.strip() and not re.match(r"\d+ (\S*/)?(ba|da)?sh -\w*c ", ln)
]

def rd(p):
    try:
        with open(p, "rb") as f:
            return f.read()
    except Exception:
        return b""

def argv_of(pid):
    return [a.decode("utf-8", "replace") for a in rd("/proc/%s/cmdline" % pid).split(b"\0") if a]

def script_of(av):
    if av and os.path.basename(av[0]).startswith("python"):
        for a in av[1:]:
            if a.endswith(".py"):
                return os.path.basename(a)
    return ""

def opt(av, name):
    for i, a in enumerate(av):
        if a == name and i + 1 < len(av):
            return av[i + 1]
        if a.startswith(name + "="):
            return a[len(name) + 1:]
    return ""

# The job is whatever owns the GPU: a known script, or else the parent of the vLLM engine.
worker = None
orphan = False
for ln in procs:
    pid = ln.split(None, 1)[0]
    sc = script_of(argv_of(pid))
    if any(k in sc for k in ("run_lab_shard", "probe_lab", "lab_bench", "tune_vllm")):
        worker = (pid, argv_of(pid), sc)
        break
if not worker:
    for ln in procs:
        if "VLLM::EngineCore" in ln:
            m = re.search(rb"PPid:\s*(\d+)", rd("/proc/%s/status" % ln.split(None, 1)[0]))
            if not m:
                continue  # engine exited between pgrep and here
            pp = m.group(1).decode()
            if pp == "1" or rd("/proc/%s/comm" % pp).strip() == b"systemd":
                orphan = True
            else:
                worker = (pp, argv_of(pp), script_of(argv_of(pp)))
            break

wget_gib = None
if not setup_ok and os.path.isdir(H + "/src/coder-comprimido"):
    du_out = sh("du -sb ~/dory-lab/src/coder-comprimido 2>/dev/null").stdout.strip().split()
    if du_out and du_out[0].isdigit():
        wget_gib = round(int(du_out[0]) / (1024 ** 3), 2)

def count_lines(pattern):
    tot = 0
    for p in glob.glob(pattern):
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                tot += sum(1 for ln in f if ln.strip())
        except Exception:
            pass
    return tot

quality_done = count_lines(H + "/drive/results/t4_validation/quality/shard_*.jsonl")
nothink_done = count_lines(H + "/drive/data/f1a_lab/nothink_*.jsonl")
eff49_done = count_lines(H + "/drive/data/f1a_lab/efficient49_*.jsonl")

def count_json_list(p):
    try:
        return len(json.load(open(p, encoding="utf-8")))
    except Exception:
        return 0

quality_target = count_json_list(H + "/quality_task_ids.json")
nothink_target = count_json_list(H + "/nothink_task_ids.json")
eff49_target = count_json_list(H + "/efficient49_task_ids.json")

KNOWN = ("quality", "nothink", "efficient49")
# Stage names whose task-id file is rewritten for every chunk: it only describes the last one,
# so it is not a run total. They still show up while running, through the job itself.
ROLLING = ("efficient", "full")

def id_set(p):
    try:
        return set(json.load(open(p, encoding="utf-8")))
    except Exception:
        return set()

def ids_done(files, wanted):
    found = set()
    for p in files:
        try:
            with open(p, "rb") as f:
                for ln in f:  # the id is the last key of these very long lines
                    m = re.search(rb'"(?:item_id|task_id)":\s*"([^"]+)"', ln[-400:])
                    if m:
                        found.add(m.group(1).decode("utf-8", "replace"))
        except Exception:
            pass
    return len(found & wanted)

# Any other named shard run: <name>_task_ids.json gives the target, *<name>*.jsonl the output.
campaigns = []
for p in glob.glob(H + "/*_task_ids.json"):
    nm = os.path.basename(p)[:-len("_task_ids.json")]
    if not nm or nm in KNOWN or nm in ROLLING:
        continue
    outs = glob.glob(H + "/drive/data/f1a_lab/*" + glob.escape(nm) + "*.jsonl")
    if outs:
        want = id_set(p)
        campaigns.append({"name": nm, "target": len(want), "mtime": os.path.getmtime(p), "done": ids_done(outs, want)})
campaigns = sorted(campaigns, key=lambda c: -c["mtime"])[:4]

job = None
job_log = ""
if worker:
    pid, av, sc = worker
    cwd = ""
    try:
        cwd = os.readlink("/proc/%s/cwd" % pid)
    except Exception:
        pass
    ids = opt(av, "--task-ids-file")
    name = os.path.basename(ids).replace("_task_ids.json", "").replace(".json", "") if ids else ""
    out_f = opt(av, "--out-jsonl")
    ids_path = os.path.join(cwd, ids) if ids else ""
    want = id_set(ids_path) if ids else set()
    el = sh("ps -o etimes= -p " + pid).stdout.strip()
    job = {
        "name": name or opt(av, "--label") or sc or "vLLM",
        "script": sc,
        "stage": opt(av, "--stage") or None,
        "max_tokens": opt(av, "--max-tokens") or None,
        "kv_mode": opt(av, "--kv-mode") or None,
        "elapsed_s": int(el) if el.isdigit() else None,
        "target": len(want) or None,
        "done": ids_done([os.path.join(cwd, out_f)], want) if out_f and want else None,
    }
    if name and want and name not in KNOWN:  # the running job knows its exact files
        campaigns = [c for c in campaigns if c["name"] != name]
        campaigns.insert(0, {"name": name, "target": job["target"], "done": job["done"] or 0,
                             "mtime": os.path.getmtime(ids_path)})
    for fd in ("1", "2"):  # the log this process is really writing to
        try:
            ln = os.readlink("/proc/%s/fd/%s" % (pid, fd))
            if os.path.isfile(ln):
                job_log = ln
                break
        except Exception:
            pass

log_cands = []
for pat in (
    H + "/*_12k.log",
    H + "/efficient49_shard.log",
    H + "/nothink_shard.log",
    H + "/quality_shard.log",
    H + "/probe_lab.log",
    H + "/setup_run.log",
    H + "/*_run.log",
):
    for p in glob.glob(pat):
        if os.path.basename(p) != "seed_http.log" and os.path.isfile(p):
            log_cands.append(p)
log_path = job_log or max(log_cands, key=os.path.getmtime, default="")

def tail(path, n=16000):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            sz = f.tell()
            f.seek(max(0, sz - n))
            return f.read().decode("utf-8", "replace")
    except Exception:
        return ""

t = tail(log_path, 36000) if log_path else ""
lines = [ln.strip() for ln in t.replace("\r", "\n").splitlines() if ln.strip()]

setup_step = None
setup_log = H + "/setup_run.log"
if os.path.isfile(setup_log) and not setup_ok:
    st_text = tail(setup_log, 24000)
    matches = re.findall(r"===\s*\[Passo\s+(\d+)/(\d+)\]\s*(.+?)\s*===", st_text)
    if matches:
        cur, tot_s, lbl = matches[-1]
        setup_step = {"current": int(cur), "total": int(tot_s), "label": lbl[:70]}

step = ""
for ln in reversed(lines):
    if ln.startswith("[shard:") or ln.startswith("=== [") or "Passo " in ln:
        step = ln[:180]
        break
live_tok_s = None
for ln in reversed(lines[-25:]):
    if ln.startswith("[shard:") and " stage=" in ln:
        break  # start of the current run: anything above belongs to the previous one
    m = (
        re.search(r"Avg generation throughput:\s*([\d.]+)\s*tok", ln)
        or re.search(r"cum_tps=([\d.]+)", ln)
        or re.search(r"\(([\d.]+)\s+tok/s\)", ln)
        or re.search(r"output:\s*([\d.]+)\s*toks/s", ln)
    )
    if m:
        try:
            val = float(m.group(1))
            if val > 0.0:
                live_tok_s = val
                break
        except Exception:
            pass

p_join = "\n".join(procs)
wsc = worker[2] if worker else ""
if gpu_err:
    active_job = "gpu_error"
elif "run_lab_shard" in wsc:
    active_job = job["name"] if job["name"] in KNOWN else "shard"
elif "probe_lab" in wsc:
    active_job = "probe"
elif "lab_bench" in wsc or "tune_vllm" in wsc:
    active_job = "bench"
elif "VLLM::EngineCore" in p_join:
    active_job = "vllm"
elif "lab_setup" in p_join:
    active_job = "setup"
elif "wget" in p_join:
    active_job = "wget"
elif seed_http:
    active_job = "seed_http"
else:
    active_job = "idle"

# Progress of the running shard only: leftovers of an older run are not this PC's progress.
shard_done = job["done"] if job and job["target"] else None
shard_target = job["target"] if job and job["target"] else None

out = {
    "host": socket.gethostname(),
    "ts": time.time(),
    "gpu": gpu,
    "gpu_error": gpu_err,
    "ram": ram,
    "cpu_load": cpu_load,
    "uptime_s": uptime_s,
    "disk_free_gib": disk_free_gib,
    "setup_ok": setup_ok,
    "setup_step": setup_step,
    "seed_http": seed_http,
    "wget_gib": wget_gib,
    "active_job": active_job,
    "running": active_job not in ("idle", "gpu_error"),
    "job": job,
    "orphan_engine": orphan,
    "procs": [p[:180] for p in procs[:5]],
    "campaigns": campaigns,
    "log": os.path.basename(log_path),
    "log_bound": bool(job_log),
    "log_age_s": round(time.time() - os.path.getmtime(log_path)) if log_path else None,
    "step": step,
    "live_out_tok_s": live_tok_s,
    "last_lines": [ln[:200] for ln in lines[-24:]],
    "shard_done": shard_done,
    "shard_target": shard_target,
    "counts": {
        "quality_done": quality_done, "quality_target": quality_target,
        "nothink_done": nothink_done, "nothink_target": nothink_target,
        "eff49_done": eff49_done, "eff49_target": eff49_target,
    },
}
if want_res:
    res = {}
    for f in glob.glob(H + "/drive/results/lab_validation/*/*.json") + glob.glob(H + "/tune/*.json"):
        try:
            d = json.load(open(f))
            k = os.path.basename(f)[:-5]
            item = {
                x: d.get(x)
                for x in ("tok_s", "kv_cache_size_tokens", "max_concurrency", "load_s", "n_seqs", "max_tokens",
                          "tokens_generated", "gen_s", "label", "status", "error", "seqs_fit_f1a_8192", "peak_vram_mib")
                if x in d
            }
            cfg = d.get("config") or {}
            if "kv_mode" in cfg:
                item["kv_mode"] = cfg["kv_mode"]
            if "eager" in cfg:
                item["eager"] = cfg["eager"]
            res[k] = item
        except Exception:
            pass
    out["results"] = res
print(json.dumps(out))
"""

REMOTE_B64 = base64.b64encode(REMOTE_PROBE_SRC.encode("utf-8")).decode("ascii")
REMOTE_CMD_FAST = f"python3 -c \"import base64,sys;sys.argv=['p'];exec(base64.b64decode('{REMOTE_B64}'))\""
REMOTE_CMD_RES = f"python3 -c \"import base64,sys;sys.argv=['p','--results'];exec(base64.b64decode('{REMOTE_B64}'))\""

BOOT = f"{time.time():.3f}"  # lets the page notice a restart and drop its cached history
LOCK = threading.Lock()
HOSTS: dict[str, str] = {}
STATE: dict[str, dict] = {}
HIST: dict[str, list] = {}   # name -> [ts, util, vram_mib, tok_s, temp_c, power_w]
CLUSTER_HIST: list[list] = []  # [ts, mean_util, vram_gib, agg_tok_s, power_w]
STARTED: set[str] = set()


def load_hosts() -> dict[str, str]:
    return json.loads(HOSTS_FILE.read_text(encoding="utf-8-sig"))


def read_json_safe(p: Path, default=None):
    try:
        return json.loads(p.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return default


def ingest(name: str, ip: str, d: dict, rtt_ms: int) -> None:
    """Store one good probe reading. All timestamps use the chefe clock (lab PC clocks may drift)."""
    job = d.get("active_job", "idle")
    raw = d.get("live_out_tok_s")
    age = d.get("log_age_s")
    # tok/s comes from a log, and logs outlive their job. It is live when the running process is
    # writing that log (one problem can take 20+ min, so silence is normal), or when a generating
    # job runs and the newest log is fresh. Otherwise it is only the last known value.
    if d.get("log_bound"):
        live = raw if job in GPU_JOBS else None
    else:
        live = raw if job in GEN_JOBS and age is not None and age <= TOK_STALE_S else None
    d.update(ok=True, ip=ip, rtt_ms=rtt_ms, err=None, last_tok_s=raw, live_out_tok_s=live)
    g = d.get("gpu") or {}
    with LOCK:
        if name not in HOSTS:
            return
        now = time.time()
        d["seen_ts"] = now
        STATE[name] = d
        rows = HIST.setdefault(name, [])
        rows.append([round(now, 2), g.get("util"), g.get("mem_used"), live, g.get("temp"), g.get("power")])
        del rows[:-HIST_LEN]


def mark_down(name: str, ip: str, err: str, rtt_ms: int | None = None) -> None:
    with LOCK:
        if name in HOSTS:
            STATE[name] = {**STATE.get(name, {}), "ok": False, "pending": False, "ip": ip,
                           "err": err[:200], "rtt_ms": rtt_ms}


def probe_host(ip: str, want_res: bool) -> tuple[dict, int]:
    t0 = time.perf_counter()
    p = subprocess.run(
        [
            SSH, "-n", "-i", KEY,
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=5",
            "-o", "StrictHostKeyChecking=no",
            f"ceitelabinfo@{ip}",
            REMOTE_CMD_RES if want_res else REMOTE_CMD_FAST,
        ],
        capture_output=True, timeout=20, stdin=subprocess.DEVNULL, creationflags=NOWIN,
    )
    rtt_ms = round((time.perf_counter() - t0) * 1000)
    if p.returncode != 0:
        msg = (p.stderr or p.stdout).decode("utf-8", "replace").strip()
        raise RuntimeError(msg or f"SSH rc={p.returncode}")
    return json.loads(p.stdout.decode("utf-8", "replace")), rtt_ms


def poll(name: str, delay: float) -> None:
    time.sleep(delay)  # staggered start, so the ssh processes do not all spawn together
    tick, fails, results = 0, 0, {}
    while True:
        with LOCK:
            ip = HOSTS.get(name)
            if ip is None:  # removed from hosts.json
                STATE.pop(name, None)
                HIST.pop(name, None)
                STARTED.discard(name)
                return
        try:
            d, rtt_ms = probe_host(ip, tick % RESULTS_EVERY == 0)
            results = d.setdefault("results", results)
            ingest(name, ip, d, rtt_ms)
            tick, fails = tick + 1, 0
        except subprocess.TimeoutExpired:
            fails += 1
            mark_down(name, ip, "SSH sem resposta em 20 s")
        except Exception as e:
            fails += 1
            mark_down(name, ip, str(e) or type(e).__name__)
        time.sleep(min(MAX_BACKOFF_S, POLL_S * max(1, fails)))


def watch_hosts() -> None:
    """Follow hosts.json: PCs can be added, removed or re-addressed without a restart."""
    while True:
        try:
            fresh = load_hosts()
            if isinstance(fresh, dict) and fresh:
                with LOCK:
                    HOSTS.clear()
                    HOSTS.update(fresh)
                    new = [n for n in fresh if n not in STARTED]
                    for n in new:
                        STARTED.add(n)
                        STATE[n] = {"ok": False, "pending": True, "ip": fresh[n], "err": "aguardando 1ª leitura"}
                        HIST[n] = []
                for i, n in enumerate(new):
                    threading.Thread(target=poll, args=(n, i * 0.2), daemon=True).start()
        except (OSError, ValueError):
            pass  # file being saved: keep the current list and retry
        time.sleep(10)


def summarize(state: dict[str, dict]) -> dict:
    fleet = dict.fromkeys(
        ("total", "online", "setup_ok", "gpu_active", "provisioning", "seed_http", "idle", "gpu_error", "offline"), 0)
    fleet["total"] = len(state)
    utils, temps, rtts = [], [], []
    vram_used = vram_total = generating = 0
    power = agg = 0.0
    for s in state.values():
        if not s.get("ok"):
            fleet["offline"] += 1
            continue
        fleet["online"] += 1
        fleet["setup_ok"] += bool(s.get("setup_ok"))
        job = s.get("active_job", "idle")
        if job == "gpu_error" or s.get("gpu_error"):
            fleet["gpu_error"] += 1
        elif job in GPU_JOBS:
            fleet["gpu_active"] += 1
        elif job in ("wget", "setup"):
            fleet["provisioning"] += 1
        elif job == "seed_http":
            fleet["seed_http"] += 1
        else:
            fleet["idle"] += 1
        if s.get("rtt_ms") is not None:
            rtts.append(s["rtt_ms"])
        g = s.get("gpu") or {}
        if g.get("util") is not None:
            utils.append(g["util"])
        if g.get("temp") is not None:
            temps.append(g["temp"])
        vram_used += int(g.get("mem_used") or 0)
        vram_total += int(g.get("mem_total") or 0)
        power += float(g.get("power") or 0.0)
        if s.get("live_out_tok_s") is not None:
            agg += float(s["live_out_tok_s"])
            generating += 1
    return {
        "fleet": fleet,
        "generating": generating,
        "mean_gpu_util": round(sum(utils) / len(utils), 1) if utils else 0.0,
        "max_temp": max(temps) if temps else None,
        "mean_rtt_ms": round(sum(rtts) / len(rtts)) if rtts else None,
        "total_vram_used_mib": vram_used,
        "total_vram_total_mib": vram_total,
        "total_power_w": round(power),
        "agg_tok_s": round(agg, 1),
        "a100_equiv": round(agg / 800.0, 2),
    }


def sample_cluster() -> None:
    """Record fleet history on a timer, so it has no gaps while the page is closed."""
    while True:
        time.sleep(POLL_S)
        try:
            with LOCK:
                if any(s.get("seen_ts") for s in STATE.values()):
                    c = summarize(STATE)
                    CLUSTER_HIST.append([
                        round(time.time(), 2), c["mean_gpu_util"],
                        round(c["total_vram_used_mib"] / 1024.0, 2), c["agg_tok_s"], c["total_power_w"],
                    ])
                    del CLUSTER_HIST[:-HIST_LEN]
        except Exception:
            pass  # one odd reading must not stop the sampler


def build_payload(since: float = 0.0) -> dict:
    prov = read_json_safe(PROVISION_FILE, {}) or {}
    reports = {key: read_json_safe(REPORTS_DIR / f"{key}_report.json") for key, *_ in JOBS}
    with LOCK:
        now = time.time()  # inside the lock: no sample can land behind this cursor
        state = {k: dict(STATE[k]) for k in sorted(STATE)}
        hist = {k: [r for r in v if r[0] > since] for k, v in HIST.items()}
        cluster_hist = [r for r in CLUSTER_HIST if r[0] > since]
    for name, s in state.items():
        if name in prov:
            s["provision"] = prov[name]
    cluster = summarize(state)
    jobs = []
    for key, field, target, report_field in JOBS:
        n = (reports[key] or {}).get(report_field)
        raw = sum(int((s.get("counts") or {}).get(field) or 0) for s in state.values())
        # Without a report this is a sum of shard lines, which may repeat problems across PCs.
        jobs.append({"key": key, "done": raw if n is None else n, "target": target, "dedup": n is not None})
    extra: dict[str, dict] = {}
    for s in state.values():  # an offline PC keeps its last reading, so its share still counts
        for c in s.get("campaigns") or []:
            e = extra.setdefault(c["name"], {"key": c["name"], "done": 0, "target": 0, "dedup": False,
                                             "pcs": 0, "mtime": 0.0})
            e["done"] += min(c["done"], c["target"])
            e["target"] += c["target"]
            e["pcs"] += 1
            e["mtime"] = max(e["mtime"], c["mtime"])
    running = {(s.get("job") or {}).get("name") for s in state.values() if s.get("ok")}
    jobs = sorted(extra.values(), key=lambda e: -e["mtime"])[:4] + jobs
    for j in jobs:
        j["running"] = j["key"] in running
    cluster["jobs"] = jobs
    return {
        "app": "dory-lab", "boot": BOOT, "ts": now, "poll_s": POLL_S,
        "state": state, "hist": hist, "cluster_hist": cluster_hist,
        "cluster": cluster, "reports": reports,
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        try:
            if url.path in ("/api", "/api/"):
                try:
                    since = float(parse_qs(url.query).get("since", ["0"])[0])
                except ValueError:
                    since = 0.0
                body = json.dumps(build_payload(since), ensure_ascii=False, separators=(",", ":"))
                self.send(200, body.encode("utf-8"), "application/json; charset=utf-8")
            elif url.path in ("/", "/index.html"):
                self.send(200, HTML_PATH.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/favicon.ico":
                self.send(204, b"", "image/x-icon")
            else:
                self.send(404, b"not found", "text/plain; charset=utf-8")
        except (BrokenPipeError, ConnectionError):
            pass  # tab closed mid-response
        except OSError as e:
            self.send(500, f"index.html: {e}".encode("utf-8"), "text/plain; charset=utf-8")


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows SO_REUSEADDR would let a second dashboard share the port silently,
    # doubling the SSH polling. Claim the port exclusively instead.
    allow_reuse_address = False

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def main() -> None:
    if not HOSTS_FILE.exists():
        raise SystemExit(f"hosts.json não encontrado em {HOSTS_FILE}. Copie hosts.example.json e ajuste os IPs.")
    try:
        server = Server(("127.0.0.1", PORT), Handler)
    except OSError as e:
        raise SystemExit(f"Porta {PORT} indisponível (painel já aberto?): {e}")
    threading.Thread(target=watch_hosts, daemon=True).start()
    threading.Thread(target=sample_cluster, daemon=True).start()
    print(f"Painel Dory em http://127.0.0.1:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
