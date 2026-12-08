#!/usr/bin/env python3
"""Lestat Model Installer.

A small web app that runs next to ComfyUI inside the RunPod template.
It installs the models and custom nodes each Lestat workflow needs.

Standard library only, so it runs on any Python 3.10+ without pip.
Run with --demo to simulate everything (no network, no disk writes).
"""
import argparse
import base64
import hashlib
import hmac
import secrets
import shutil
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

VERSION = "0.1.0"
HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
CATALOG = Path(os.environ.get("LESTAT_CATALOG", HERE.parent / "catalog" / "workflows.json"))
COMFY = Path(os.environ.get("COMFYUI_DIR", "/workspace/runpod-slim/ComfyUI"))
MODELS = COMFY / "models"
NODES = COMFY / "custom_nodes"
WORKFLOWS_SRC = Path(os.environ.get("LESTAT_WORKFLOWS", HERE.parent / "workflows"))
WORKFLOWS_DST = COMFY / "user" / "default" / "workflows"
SETTINGS = Path(os.environ.get("LESTAT_SETTINGS", "/workspace/.lestat/settings.json"))
COMFY_PY = os.environ.get("COMFY_PYTHON", sys.executable)
RESTART_CMD = os.environ.get("COMFY_RESTART_CMD", "")

FOLDERS = ["checkpoints", "diffusion_models", "loras", "vae", "text_encoders", "clip_vision",
           "controlnet", "upscale_models", "embeddings", "sams", "ultralytics/bbox", "SEEDVR2", "latent_upscale_models"]
SAFE_NAME = re.compile(r"^[\w.\-() ]{1,200}$")
GITHUB_REPO = re.compile(r"^https://github\.com/[\w.-]+/([\w.-]+?)(?:\.git)?/?$")
CHUNK = 1 << 20

DEMO = False
lock = threading.Lock()
wake = threading.Event()
jobs = []                      # newest last
demo_models = []               # demo mode: fake "downloaded" files
demo_nodes = set()
tokens = {"hf": os.environ.get("HF_TOKEN", ""), "civitai": os.environ.get("CIVITAI_TOKEN", ""),
          "lestat_user": os.environ.get("LESTAT_USER", ""), "lestat_key": os.environ.get("LESTAT_KEY", "")}
# Workflow files are not in the public repo: buyers download them from the Lestat Toolkit API
# with their own Toolkit username + key (the same login as the Toolkit panel).
LESTAT_API = os.environ.get("LESTAT_API", "https://toolkit.onlestat.com").rstrip("/")


class UserError(Exception):
    """An error whose message is safe and useful to show in the UI."""


# ---------------------------------------------------------------- settings

def load_settings():
    if DEMO or not SETTINGS.exists():
        return
    try:
        data = json.loads(SETTINGS.read_text())
        for k in tokens:
            tokens[k] = tokens[k] or data.get(k, "")
    except (OSError, ValueError):
        pass


def save_settings():
    if DEMO:
        return
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS.write_text(json.dumps(tokens))
    os.chmod(SETTINGS, 0o600)


# ---------------------------------------------------------------- catalog

def catalog():
    return json.loads(CATALOG.read_text(encoding="utf-8"))


def model_path(folder, name):
    if folder not in FOLDERS:
        raise UserError("Unknown model folder.")
    if not name or not SAFE_NAME.match(name) or name.startswith("."):
        raise UserError("Bad file name.")
    path = (MODELS / folder / name).resolve()
    if not path.is_relative_to(MODELS.resolve()):
        raise UserError("Bad file path.")
    return path


def file_present(f):
    if DEMO:
        return any(m["folder"] == f["folder"] and m["name"] == f["name"] for m in demo_models)
    p = model_path(f["folder"], f["name"])
    return p.exists() and (not f.get("size") or abs(p.stat().st_size - f["size"]) < f["size"] * 0.02)


def node_present(n):
    return n["name"] in demo_nodes if DEMO else (NODES / n["name"]).is_dir()


def catalog_view():
    out = []
    for w in catalog()["workflows"]:
        files = [{**f, "present": file_present(f)} for f in w["files"]]
        nodes = [{**n, "present": node_present(n)} for n in w.get("nodes", [])]
        out.append({**w, "files": files, "nodes": nodes,
                    "size": sum(f.get("size", 0) for f in w["files"]),
                    "installed": all(f["present"] for f in files) and all(n["present"] for n in nodes)})
    return out


def models_on_disk():
    if DEMO:
        return list(demo_models)
    found = []
    for folder in FOLDERS:
        d = MODELS / folder
        if d.is_dir():
            for p in d.iterdir():
                if p.is_file() and not p.name.endswith(".part") and p.stat().st_size > 1_000_000:
                    found.append({"folder": folder, "name": p.name, "size": p.stat().st_size})
    return sorted(found, key=lambda m: (m["folder"], m["name"]))


def nodes_on_disk():
    if DEMO:
        return sorted(demo_nodes)
    return sorted(p.name for p in NODES.iterdir() if p.is_dir() and not p.name.startswith((".", "__"))) if NODES.is_dir() else []


# ---------------------------------------------------------------- jobs

def new_job(kind, title, steps):
    job = {"id": uuid.uuid4().hex[:10], "kind": kind, "title": title, "steps": steps,
           "status": "queued", "error": "", "done": 0, "total": sum(s.get("size") or 0 for s in steps),
           "speed": 0, "restart": False, "cancel": False, "created": time.time()}
    with lock:
        jobs.append(job)
        del jobs[:-40]
    wake.set()
    return job


def public(job):
    return {k: v for k, v in job.items() if k != "cancel"}


def worker():
    while True:
        with lock:
            job = next((j for j in jobs if j["status"] == "queued"), None)
        if not job:
            wake.wait()
            wake.clear()
            continue
        job["status"] = "running"
        try:
            for step in job["steps"]:
                if job["cancel"]:
                    job["status"] = "cancelled"
                    break
                step["state"] = "running"
                if step["type"] == "file":
                    download(job, step)
                elif step["type"] == "workflow":
                    install_workflow(step)
                else:
                    install_node(job, step)
                step["state"] = "done"
            else:
                job["status"] = "done"
        except UserError as e:
            job["status"], job["error"] = "error", str(e)
        except Exception as e:  # keep the worker alive whatever happens
            job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"
        for s in job["steps"]:
            if s.get("state") == "running":
                s["state"] = "error" if job["status"] == "error" else "cancelled"
        job["speed"] = 0


def track(job, step, n, t0, base):
    step["done"] = step.get("done", 0) + n
    job["done"] += n
    dt = time.time() - t0
    if dt > 0.3:
        job["speed"] = int((step["done"] - base) / dt)


# ---------------------------------------------------------------- downloads

def auth_headers(url):
    host = urllib.parse.urlparse(url).hostname or ""
    if host.endswith("huggingface.co") and tokens["hf"]:
        return {"Authorization": "Bearer " + tokens["hf"]}
    return {}


def with_token(url):
    """Civitai redirects to signed storage URLs that reject an Authorization
    header, so its token goes in the query string of the first request only."""
    host = urllib.parse.urlparse(url).hostname or ""
    if host.endswith("civitai.com") and tokens["civitai"]:
        return url + ("&" if "?" in url else "?") + "token=" + urllib.parse.quote(tokens["civitai"])
    return url


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    """Follow redirects, but drop the Authorization header when the host changes."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlparse(newurl).hostname != urllib.parse.urlparse(req.full_url).hostname:
            new.remove_header("Authorization")
        return new


opener = urllib.request.build_opener(SafeRedirect)


def verify(path, expected, job, step):
    step["state"] = "checking"
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            if job["cancel"]:
                raise UserError("Cancelled.")
            b = fh.read(8 * CHUNK)
            if not b:
                break
            h.update(b)
    if h.hexdigest() != expected.lower():
        path.unlink(missing_ok=True)
        raise UserError(f"{path.name} arrived damaged (checksum mismatch) and was deleted. Press install again.")


def filename_from(resp, url):
    cd = resp.headers.get("Content-Disposition", "")
    m = re.search(r"filename\*?=(?:UTF-8'')?\"?([^\";]+)", cd)
    name = urllib.parse.unquote(m.group(1)) if m else urllib.parse.unquote(urllib.parse.urlparse(url).path.rsplit("/", 1)[-1])
    return re.sub(r"[^\w.\-() ]", "_", name).strip() or "model.safetensors"


def download(job, step):
    if DEMO:
        return demo_download(job, step)
    if step.get("name"):
        dest = model_path(step["folder"], step["name"])
        if file_present(step):
            add = step.get("size") or dest.stat().st_size
            step["done"] = add
            job["done"] += add
            return
    else:
        dest = None

    part = (dest.with_name(dest.name + ".part") if dest else None)
    have = part.stat().st_size if part and part.exists() else 0
    headers = {"User-Agent": "lestat-installer/" + VERSION, **auth_headers(step["url"])}
    if have:
        headers["Range"] = f"bytes={have}-"
    try:
        resp = opener.open(urllib.request.Request(with_token(step["url"]), headers=headers), timeout=60)
    except urllib.error.HTTPError as e:
        host = urllib.parse.urlparse(step["url"]).hostname or ""
        if e.code in (401, 403) and "huggingface" in host:
            raise UserError("This file needs a Hugging Face token, and access approved on its page. Add the token in Settings.")
        if e.code in (401, 403) and "civitai" in host:
            raise UserError("This file needs a Civitai token. Add it in Settings.")
        raise UserError(f"Download failed with HTTP {e.code}.")
    except urllib.error.URLError as e:
        raise UserError(f"Could not reach the server: {e.reason}")

    with resp:
        if dest is None:
            step["name"] = filename_from(resp, step["url"])
            dest = model_path(step["folder"], step["name"])
            part = dest.with_name(dest.name + ".part")
            have = 0
        if resp.status != 206:
            have = 0
        length = int(resp.headers.get("Content-Length") or 0)
        total = have + length if length else 0
        if total and not step.get("size"):
            step["size"] = total
            job["total"] += total
        step["done"] = 0
        track(job, step, have, time.time(), 0)
        dest.parent.mkdir(parents=True, exist_ok=True)
        t0, base = time.time(), step["done"]
        with open(part, "ab" if have else "wb") as fh:
            while True:
                if job["cancel"]:
                    raise UserError("Cancelled. The partial file is kept, so the next try continues from here.")
                chunk = resp.read(CHUNK)
                if not chunk:
                    break
                fh.write(chunk)
                track(job, step, len(chunk), t0, base)
    if total and part.stat().st_size != total:
        raise UserError("The download stopped early. Press install again to continue it.")
    if step.get("sha256"):
        verify(part, step["sha256"], job, step)
    os.replace(part, dest)


def demo_download(job, step):
    size = step.get("size") or 2_300_000_000
    if not step.get("name"):
        step["name"] = filename_from(type("R", (), {"headers": {}})(), step["url"])
    if not step.get("size"):
        step["size"] = size
        job["total"] += size
    if file_present(step):
        step["done"] = size
        job["done"] += size
        return
    step["done"] = 0
    t0, seconds = time.time(), 1.2 + min(size / 6e9, 3.5)
    while step["done"] < size:
        if job["cancel"]:
            raise UserError("Cancelled.")
        time.sleep(0.1)
        n = min(size - step["done"], int(size / seconds * 0.1))
        track(job, step, n, t0, 0)
    with lock:
        demo_models.append({"folder": step["folder"], "name": step["name"], "size": size})


def install_node(job, step):
    if node_present(step):
        return
    if DEMO:
        time.sleep(0.8)
        demo_nodes.add(step["name"])
        job["restart"] = True
        return
    dest = NODES / step["name"]
    if step.get("files"):
        # A node pack shipped as loose files on Hugging Face (no git repo), e.g. ComfyUI-Viggle-Remake.
        # Fetch and verify every file first, so a failed checksum never leaves a half-installed folder.
        got = {}
        for f in step["files"]:
            url, name = f["url"], f["name"]
            if urllib.parse.urlparse(url).hostname != "huggingface.co" or not SAFE_NAME.match(name):
                raise UserError("Bad node file in the catalog.")
            req = urllib.request.Request(url, headers={"User-Agent": "lestat-installer", **auth_headers(url)})
            data = urllib.request.urlopen(req, timeout=60).read()
            if f.get("sha256") and hashlib.sha256(data).hexdigest() != f["sha256"]:
                raise UserError(f"Checksum mismatch for {name}.")
            got[name] = data
        dest.mkdir(parents=True, exist_ok=True)
        for name, data in got.items():
            (dest / name).write_bytes(data)
        job["restart"] = True
        return
    run(["git", "clone", "--depth", "1" if step.get("ref", "main") in ("main", "master") else "50",
         step["repo"], str(dest)], "git clone")
    ref = step.get("ref", "main")
    if ref not in ("main", "master"):
        run(["git", "-C", str(dest), "fetch", "--depth", "1", "origin", ref], "git fetch")
        run(["git", "-C", str(dest), "checkout", ref], "git checkout")
    req = dest / "requirements.txt"
    if req.exists():
        run([COMFY_PY, "-m", "pip", "install", "--no-cache-dir", "-r", str(req)], "pip install")
    job["restart"] = True


def install_workflow(step):
    """Copy the workflow JSON into ComfyUI's workflow browser."""
    name = step["file"]
    if not SAFE_NAME.match(name) or not name.endswith(".json"):
        raise UserError("Bad workflow file name.")
    if DEMO:
        time.sleep(0.3)
        return
    src = WORKFLOWS_SRC / name
    if src.is_file():                       # developer copy (private repo checkout)
        data = src.read_bytes()
    else:
        data = fetch_workflow(name)
    WORKFLOWS_DST.mkdir(parents=True, exist_ok=True)
    (WORKFLOWS_DST / name).write_bytes(data)


def fetch_workflow(name):
    """Download a workflow from the Toolkit API with the buyer's own username + key."""
    user, key = tokens["lestat_user"], tokens["lestat_key"]
    if not user or not key:
        raise UserError("Add your Lestat Toolkit username and key in Settings first.")
    if not LESTAT_API.startswith("https://"):
        raise UserError("The Toolkit address must use https.")
    cred = base64.b64encode(f"{user}:{key}".encode()).decode()
    req = urllib.request.Request(f"{LESTAT_API}/api/workflows/{urllib.parse.quote(name)}",
                                 headers={"Authorization": "Basic " + cred, "User-Agent": "lestat-installer/" + VERSION})
    try:
        data = urllib.request.urlopen(req, timeout=60).read(5 << 20)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise UserError("Your Lestat Toolkit username or key is wrong, or the licence has ended.")
        raise UserError(f"The Toolkit answered {e.code} for {name}.")
    except (urllib.error.URLError, TimeoutError):
        raise UserError("Could not reach the Lestat Toolkit. Try again in a minute.")
    try:
        json.loads(data)
    except ValueError:
        raise UserError(f"{name} did not arrive as a valid workflow file.")
    return data


def run(cmd, what):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if p.returncode != 0:
        tail = (p.stderr or p.stdout).strip().splitlines()[-3:]
        raise UserError(f"{what} failed: " + " | ".join(tail))


# ---------------------------------------------------------------- actions

def act_install(body):
    w = next((w for w in catalog()["workflows"] if w["id"] == body.get("id")), None)
    if not w:
        raise UserError("Unknown workflow.")
    with lock:
        if any(j["title"] == w["name"] and j["status"] in ("queued", "running") for j in jobs):
            raise UserError("This workflow is already in the queue.")
    if not DEMO:
        # Refuse up front instead of failing halfway through an 80 GB download on a full disk.
        need = sum(f.get("size") or 0 for f in w["files"] if not file_present(f))
        with lock:
            need += sum(max(0, j["total"] - j["done"]) for j in jobs if j["status"] in ("queued", "running"))
        free = shutil.disk_usage(MODELS if MODELS.exists() else COMFY).free
        if need + 2e9 > free:
            raise UserError(f"Not enough disk space: this needs {need / 1e9:.0f} GB more, "
                            f"{free / 1e9:.0f} GB is free. Make the pod's volume bigger, then try again.")
    steps = [{"type": "node", **n} for n in w.get("nodes", [])] + \
            [{"type": "file", **f} for f in w["files"]]
    if w.get("workflow"):
        steps.append({"type": "workflow", "file": w["workflow"], "name": w["workflow"], "size": 0})
    return public(new_job("workflow", w["name"], steps))


def act_model(body):
    url, folder = (body.get("url") or "").strip(), body.get("folder")
    if not url.startswith("https://"):
        raise UserError("Paste a direct https:// download link.")
    if folder not in FOLDERS:
        raise UserError("Choose where the model goes.")
    host = urllib.parse.urlparse(url).hostname or "link"
    return public(new_job("model", f"Custom model from {host}", [{"type": "file", "url": url, "folder": folder, "name": None}]))


def act_node(body):
    repo = (body.get("repo") or "").strip()
    m = GITHUB_REPO.match(repo)
    if not m:
        raise UserError("Paste a GitHub repository link, like https://github.com/owner/repo")
    name = m.group(1)
    return public(new_job("node", name, [{"type": "node", "name": name, "repo": repo, "ref": "main"}]))


def act_cancel(body):
    with lock:
        for j in jobs:
            if j["id"] == body.get("id") and j["status"] in ("queued", "running"):
                j["cancel"] = True
                if j["status"] == "queued":
                    j["status"] = "cancelled"
    return {"ok": True}


def act_settings(body):
    for k in tokens:
        if k in body:
            tokens[k] = (body[k] or "").strip()
    save_settings()
    return {k: bool(v) for k, v in tokens.items()}


def act_restart(_):
    if DEMO:
        return {"message": "Demo: ComfyUI would restart now."}
    if not RESTART_CMD:
        return {"message": "Restart the pod, or ComfyUI from its own menu, to load the new nodes."}
    subprocess.Popen(RESTART_CMD, shell=True)
    return {"message": "ComfyUI is restarting. It takes about a minute."}


ACTIONS = {"/api/install": act_install, "/api/model": act_model, "/api/node": act_node,
           "/api/cancel": act_cancel, "/api/settings": act_settings, "/api/restart": act_restart}


def state():
    with lock:
        js = [public(j) for j in reversed(jobs)]
    return {"version": VERSION, "demo": DEMO, "catalog": catalog_view(), "jobs": js,
            "models": models_on_disk(), "nodes": nodes_on_disk(), "folders": FOLDERS,
            "tokens": {k: bool(v) for k, v in tokens.items()},
            "catalogNote": catalog().get("note", "")}


# ---------------------------------------------------------------- http

TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png"}


# ---------------------------------------------------------------- security
# The installer can download files and install custom nodes (code) on this pod, so every page and
# every API call sits behind a login. The password is the pod's own ComfyUI password
# (COMFYUI_PASSWORD, which the RunPod image already requires), or LESTAT_PASSWORD if set.
# Sessions are HMAC-signed cookies; changing the password signs everyone out.

COOKIE = "lestat_session"
SESSION_TTL = 7 * 24 * 3600
MAX_FAILS, FAIL_WINDOW, GLOBAL_FAILS = 8, 15 * 60, 60
_session_key = None
fails = {}                     # client -> [count, first_time]; "*" counts every client together
CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline' "
       "https://fonts.googleapis.com; font-src https://fonts.gstatic.com; img-src 'self' data:; "
       "connect-src 'self'; frame-ancestors 'none'; form-action 'self'; base-uri 'none'; object-src 'none'")
OPEN_PATHS = {"/login", "/favicon.svg", "/logo.svg", "/api/health"}


def ui_password():
    return os.environ.get("LESTAT_PASSWORD") or os.environ.get("COMFYUI_PASSWORD") or ("demo" if DEMO else "")


def session_key():
    global _session_key
    if _session_key is None:
        key_file = SETTINGS.parent / "session.key"
        if not DEMO and key_file.exists():
            _session_key = key_file.read_bytes()
        else:
            _session_key = secrets.token_bytes(32)
            if not DEMO:
                key_file.parent.mkdir(parents=True, exist_ok=True)
                key_file.write_bytes(_session_key)
                os.chmod(key_file, 0o600)
    return _session_key


def _sign(exp):
    pw = hashlib.sha256(ui_password().encode()).digest()
    return hmac.new(session_key(), str(exp).encode() + b"|" + pw, hashlib.sha256).hexdigest()


def new_session():
    exp = int(time.time()) + SESSION_TTL
    return f"{exp}.{_sign(exp)}"


def session_ok(value):
    try:
        exp, sig = value.split(".", 1)
        return int(exp) > time.time() and hmac.compare_digest(sig, _sign(int(exp)))
    except (ValueError, AttributeError):
        return False


def locked_out(client):
    now = time.time()
    with lock:
        for k in (client, "*"):
            c = fails.get(k)
            if c and now - c[1] > FAIL_WINDOW:
                fails.pop(k)
        mine, every = fails.get(client, [0, now]), fails.get("*", [0, now])
        return mine[0] >= MAX_FAILS or every[0] >= GLOBAL_FAILS


def note_fail(client):
    now = time.time()
    with lock:
        for k in (client, "*"):
            c = fails.setdefault(k, [0, now])
            c[0] += 1


LOGIN_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex">
<title>Lestat Installer · Sign in</title><link rel="icon" href="favicon.svg">
<style>body{margin:0;min-height:100vh;display:grid;place-items:center;background:#0d0b14;color:#e9e6f2;
font:15px/1.5 system-ui,Segoe UI,sans-serif}form{width:min(360px,90vw);padding:32px;border:1px solid #2a2540;
border-radius:16px;background:#15121f}img{height:26px;margin-bottom:18px}h1{font-size:20px;font-weight:500;margin:0 0 6px}
p{color:#9a94ad;margin:0 0 18px;font-size:13.5px}input{width:100%;box-sizing:border-box;padding:11px 12px;border-radius:10px;
border:1px solid #2a2540;background:#0d0b14;color:#fff;font-size:15px}button{width:100%;margin-top:14px;padding:11px;
border:0;border-radius:10px;background:#6f43d6;color:#fff;font-size:15px;cursor:pointer}.e{color:#ff8a8a;font-size:13px;margin-top:10px}
</style></head><body><form method="post" action="/login"><img src="logo.svg" alt="lestat"><h1>Sign in</h1>
<p>Use this pod's ComfyUI password, the one you set as COMFYUI_PASSWORD.</p>
<input type="password" name="password" autocomplete="current-password" autofocus required>
<button>Open the installer</button>{msg}</form></body></html>"""
LOGIN_MSG = {"1": "Wrong password.", "2": "Too many tries. Wait 15 minutes, then try again.",
             "3": "No password is set on this pod. Add COMFYUI_PASSWORD to the pod's environment and restart it."}


class Handler(BaseHTTPRequestHandler):
    server_version = "lestat"
    sys_version = ""

    def log_message(self, *a):
        pass

    def client(self):
        # Behind the RunPod proxy the real address is in X-Forwarded-For. The whole header is the key, and
        # a global cap stops someone who rotates it.
        return self.headers.get("X-Forwarded-For") or self.client_address[0]

    def cookie(self):
        for part in (self.headers.get("Cookie") or "").split(";"):
            k, _, v = part.strip().partition("=")
            if k == COOKIE:
                return v
        return ""

    def authed(self):
        return bool(ui_password()) and session_ok(self.cookie())

    def secure(self):
        host = (self.headers.get("Host") or "").split(":")[0]
        return self.headers.get("X-Forwarded-Proto") == "https" or host not in ("localhost", "127.0.0.1")

    def send(self, code, body, ctype="application/json", extra=None):
        data = body if isinstance(body, bytes) else (body.encode() if isinstance(body, str) else json.dumps(body).encode())
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Robots-Tag", "noindex, nofollow")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def redirect(self, where, cookie=None):
        extra = {"Location": where}
        if cookie is not None:
            extra["Set-Cookie"] = (f"{COOKIE}={cookie}; Path=/; HttpOnly; SameSite=Strict; Max-Age="
                                   f"{SESSION_TTL if cookie else 0}" + ("; Secure" if self.secure() else ""))
        self.send(303, b"", "text/plain", extra)

    def do_GET(self):
        q = urllib.parse.urlparse(self.path)
        path = q.path
        if path == "/api/health":
            return self.send(200, {"ok": True})
        if path == "/login":
            if self.authed():
                return self.redirect("/")
            e = urllib.parse.parse_qs(q.query).get("e", [""])[0]
            if not ui_password():
                e = "3"
            msg = f'<div class="e">{LOGIN_MSG[e]}</div>' if e in LOGIN_MSG else ""
            return self.send(200, LOGIN_PAGE.replace("{msg}", msg), "text/html; charset=utf-8")
        if path not in OPEN_PATHS and not self.authed():
            if path.startswith("/api/"):
                return self.send(401, {"error": "Sign in first."})
            return self.redirect("/login")
        if path == "/api/state":
            return self.send(200, state())
        f = (STATIC / ("index.html" if path in ("/", "") else path.lstrip("/"))).resolve()
        if f.is_relative_to(STATIC) and f.is_file() and f.suffix in TYPES:
            return self.send(200, f.read_bytes(), TYPES[f.suffix])
        self.send(404, {"error": "Not found"})

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        n = min(int(self.headers.get("Content-Length") or 0), 65536)
        raw = self.rfile.read(n) if n > 0 else b""
        if path == "/login":
            who = self.client()
            if not ui_password():
                return self.redirect("/login?e=3")
            if locked_out(who):
                return self.redirect("/login?e=2")
            tried = urllib.parse.parse_qs(raw.decode("utf-8", "replace")).get("password", [""])[0]
            if hmac.compare_digest(tried.encode(), ui_password().encode()):
                return self.redirect("/", new_session())
            note_fail(who)
            time.sleep(1)
            return self.redirect("/login?e=1")
        if path == "/logout":
            return self.redirect("/login", "")
        # Everything else: signed in, and sent by our own page. Browsers only add this header on
        # same-origin requests (a cross-site page would need CORS, which this server never grants).
        if not self.authed():
            return self.send(401, {"error": "Sign in first."})
        if self.headers.get("X-Lestat") != "1":
            return self.send(403, {"error": "Forbidden."})
        fn = ACTIONS.get(path)
        if not fn:
            return self.send(404, {"error": "Not found"})
        try:
            self.send(200, fn(json.loads(raw or b"{}")))
        except UserError as e:
            self.send(400, {"error": str(e)})
        except (ValueError, TypeError):
            self.send(400, {"error": "Bad request."})


def main():
    global DEMO
    ap = argparse.ArgumentParser(description="Lestat Model Installer")
    ap.add_argument("--port", type=int, default=int(os.environ.get("LAUNCHER_PORT", 3000)))
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--demo", action="store_true", help="simulate downloads, touch nothing")
    a = ap.parse_args()
    DEMO = a.demo or os.environ.get("LESTAT_DEMO") == "1"
    load_settings()
    if not ui_password():
        print("WARNING: no COMFYUI_PASSWORD or LESTAT_PASSWORD is set, so nobody can sign in.", flush=True)
    threading.Thread(target=worker, daemon=True).start()
    print(f"Lestat installer {VERSION} on port {a.port}{' (demo)' if DEMO else ''}", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
