#!/usr/bin/env python3
"""Lestat Model Installer.

A small web app that runs next to ComfyUI inside the RunPod template.
It installs model packs: each pack is one model family (Krea 2, Qwen Image 2.1, MiniMax H3...) with
its encoders, VAEs, LoRAs and the custom nodes its workflows use. The workflow files themselves come
from the Lestat Toolkit, whose lessons say which packs each workflow needs.

Standard library only, so it runs on any Python 3.10+ without pip.
Run with --demo to simulate everything (no network, no disk writes).
"""
import argparse
import hashlib
import hmac
import http.client
import io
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
import zipfile
from collections import deque
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

VERSION = "0.9.0"
HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
CATALOG = Path(os.environ.get("LESTAT_CATALOG", HERE.parent / "catalog" / "models.json"))
if not CATALOG.exists():                # an older bootstrap.sh still points at catalog/workflows.json
    CATALOG = CATALOG.with_name("models.json")
COMFY = Path(os.environ.get("COMFYUI_DIR", "/workspace/runpod-slim/ComfyUI"))
MODELS = COMFY / "models"
NODES = COMFY / "custom_nodes"
OUTPUT = COMFY / "output"
SETTINGS = Path(os.environ.get("LESTAT_SETTINGS", "/workspace/.lestat/settings.json"))
COMFY_PY = os.environ.get("COMFY_PYTHON", sys.executable)
RESTART_CMD = os.environ.get("COMFY_RESTART_CMD", "")
# Where updates come from: the same two settings, and the same defaults, as runpod/bootstrap.sh.
REPO_URL = os.environ.get("LESTAT_REPO") or "https://github.com/Milanyoffe/lestat-installer.git"
BRANCH = os.environ.get("LESTAT_BRANCH") or "main"
COMFY_URL = os.environ.get("COMFY_INTERNAL_URL", "http://127.0.0.1:18188")   # ComfyUI itself, behind the image's proxy

FOLDERS = ["checkpoints", "diffusion_models", "loras", "vae", "text_encoders", "clip_vision",
           "controlnet", "upscale_models", "embeddings", "sams", "ultralytics/bbox", "SEEDVR2", "latent_upscale_models",
           "frame_interpolation"]
# Folders only packs use: the lip-sync tools and the face finder read their files from these exact places.
PACK_FOLDERS = ["mediapipe", "latentsync/LatentSync-1.6", "latentsync/LatentSync-1.6/whisper", "latentsync/LatentSync-1.6/vae",
                "musetalk", "musetalk/sd-vae-ft-mse", "musetalk/whisper-tiny", "detection"]
SAFE_NAME = re.compile(r"^[\w.\-() ]{1,200}$")
GITHUB_REPO = re.compile(r"^https://github\.com/[\w.-]+/([\w.-]+?)(?:\.git)?/?$")
CHUNK = 1 << 20
# Big files download in pieces over several connections: many hosts limit the speed of each connection.
CONNECTIONS = 8
PARALLEL_MIN = 64 * CHUNK      # smaller files use one connection
PIECE, PIECE_BIG, BIG_FILE = 16 * CHUNK, 64 * CHUNK, 2 << 30

DEMO = False
lock = threading.Lock()
wake = threading.Event()
jobs = []                      # newest last
demo_models = []               # demo mode: fake "downloaded" files
demo_nodes = set()
tokens = {"hf": os.environ.get("HF_TOKEN", ""), "civitai": os.environ.get("CIVITAI_TOKEN", "")}
# ComfyUI loads custom nodes only when it starts. After a node install the installer restarts it by itself,
# once ComfyUI is idle. status: "" | waiting | restarting | ready | manual | failed
restart = {"status": "", "at": 0.0, "installed": 0.0}
libs_missing = set()           # node packs whose system libraries are not in this container (see system_libs)
apt_lock = threading.Lock()
updating = False               # an update is running: no new jobs until it is over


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
    if folder not in FOLDERS + PACK_FOLDERS:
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
    """A node pack counts as installed only if it has code: a folder from an empty or failed clone
    (no __init__.py, or missing loose files) is broken and gets installed again."""
    if DEMO:
        return n["name"] in demo_nodes
    d = NODES / n["name"]
    if not d.is_dir() or n["name"] in libs_missing:
        return False
    if n.get("files"):
        return all((d / f["name"]).is_file() for f in n["files"])
    if n.get("local"):
        # Our own pack ships with the installer: after an update of the installer, an older copy counts as missing,
        # so the card offers Install again and the new code replaces it.
        for f in (HERE.parent / "custom_nodes" / n["name"]).glob("*.py"):
            if not (d / f.name).is_file() or (d / f.name).read_bytes() != f.read_bytes():
                return False
    return (d / "__init__.py").is_file()


def catalog_view():
    out = []
    for p in catalog()["packs"]:
        files = [{**f, "present": file_present(f)} for f in p["files"]]
        nodes = [{**n, "present": node_present(n)} for n in p.get("nodes", [])]
        installed = all(f["present"] for f in files) and all(n["present"] for n in nodes)
        out.append({**p, "files": files, "nodes": nodes,
                    "size": sum(f.get("size", 0) for f in files),
                    "left": sum(f.get("size", 0) for f in files if not f["present"]),
                    "civitai": any(f.get("needs") == "civitai" and not f["present"] for f in files),
                    # A gated Hugging Face page: a token, and the licence accepted there by the user.
                    "gated": next((f["page"] for f in files if f.get("needs") == "huggingface" and not f["present"]), ""),
                    # "Partly installed" means model files are already here (from an earlier try, or shared
                    # with another pack). A shared node pack alone does not count.
                    "installed": installed, "partial": not installed and any(f["present"] for f in files)})
    return out


def models_on_disk():
    if DEMO:
        return list(demo_models)
    found = []
    for folder in FOLDERS + PACK_FOLDERS:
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
        if updating:
            raise UserError("The installer is updating. Try again in a moment.")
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


recent = deque()               # (time, bytes) of the last seconds, for the speed on screen


def track(job, step, n, measure=True):
    """Count n more bytes. measure=False: bytes that were already on disk, or a piece that starts again."""
    now = time.time()
    with lock:
        step["done"] = step.get("done", 0) + n
        job["done"] += n
        if not measure:
            return
        recent.append((now, n))
        while recent and now - recent[0][0] > 6:
            recent.popleft()
        dt = now - recent[0][0]
        if dt > 0.3:
            job["speed"] = int(sum(b for _, b in recent) / dt)


# ---------------------------------------------------------------- downloads

def on_site(url, site):
    host = urllib.parse.urlparse(url).hostname or ""
    return host == site or host.endswith("." + site)


def auth_headers(url):
    if on_site(url, "huggingface.co") and tokens["hf"]:
        return {"Authorization": "Bearer " + tokens["hf"]}
    return {}


def with_token(url):
    """Civitai redirects to signed storage URLs that reject an Authorization
    header, so its token goes in the query string of the first request only."""
    if on_site(url, "civitai.com") and tokens["civitai"]:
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
        forget(path)
        raise UserError(f"{path.name} arrived damaged (checksum mismatch) and was deleted. Press install again.")


def filename_from(resp, url):
    cd = resp.headers.get("Content-Disposition", "")
    m = re.search(r"filename\*?=(?:UTF-8'')?\"?([^\";]+)", cd)
    name = urllib.parse.unquote(m.group(1)) if m else urllib.parse.unquote(urllib.parse.urlparse(url).path.rsplit("/", 1)[-1])
    return re.sub(r"[^\w.\-() ]", "_", name).strip() or "model.safetensors"


class Stopped(Exception):
    """This connection ends: the job was cancelled, another one failed, or the host wants fewer of them."""


def map_path(part):
    return part.with_name(part.name[:-len(".part")] + ".map.part")


def forget(part):
    part.unlink(missing_ok=True)
    map_path(part).unlink(missing_ok=True)


def total_size(resp):
    """The whole file's size, from a 206 answer's Content-Range. 0 when the host does not say."""
    m = re.fullmatch(r"bytes \d+-\d+/(\d+)", (resp.headers.get("Content-Range") or "").strip())
    return int(m.group(1)) if resp.status == 206 and m else 0


def download_parallel(job, step, first, part, have):
    """Download one big file over several connections, piece by piece, straight to its place in the file.

    first: the answer to a request for the file, which showed that the host can send parts of it.
    A small map file next to the .part file lists the finished pieces, so a cancelled or failed download
    continues where it stopped."""
    total, etag = total_size(first), first.headers.get("ETag") or ""
    ident = step.get("sha256") or etag
    size = PIECE_BIG if total >= BIG_FILE else PIECE
    count = -(-total // size)
    # The storage link behind the redirect: signed, valid for a while. The host is asked for a new one when it expires.
    link = {"url": first.geturl()}
    first.close()

    pieces = map_path(part)
    done = set()
    try:
        old = json.loads(pieces.read_text())
        if ident and part.exists() and (old["id"], old["total"], old["size"]) == (ident, total, size):
            done = {i for i in old["done"] if isinstance(i, int) and 0 <= i < count}
    except FileNotFoundError:
        done = set(range(have // size))          # a plain .part file from one connection: its start is good
    except (OSError, ValueError, KeyError, TypeError):
        pass

    def save():
        tmp = pieces.with_name(pieces.name[:-len(".map.part")] + ".map.new.part")
        tmp.write_text(json.dumps({"id": ident, "total": total, "size": size, "done": sorted(done)}))
        os.replace(tmp, pieces)

    save()                                       # before the file gets its full length: the map says what is real
    with open(part, "r+b" if part.exists() else "w+b") as fh:
        fh.truncate(total)

    def length(i):
        return min(size, total - i * size)

    track(job, step, sum(length(i) for i in done), measure=False)
    todo = deque(i for i in range(count) if i not in done)
    guard, stop, errors = threading.Lock(), threading.Event(), []
    live = [min(CONNECTIONS, len(todo))]

    def renew(used):
        """A fresh storage link, unless another connection already got one."""
        with guard:
            if link["url"] == used:
                req = urllib.request.Request(with_token(step["url"]), headers={
                    "User-Agent": "lestat-installer/" + VERSION, "Range": "bytes=0-0", **auth_headers(step["url"])})
                with opener.open(req, timeout=60) as r:
                    link["url"] = r.geturl()

    def fetch(i, fh):
        start, end, tries = i * size, i * size + length(i), 0
        pos = start
        try:
            while pos < end:
                url = link["url"]
                headers = {"User-Agent": "lestat-installer/" + VERSION, "Range": f"bytes={pos}-{end - 1}"}
                if urllib.parse.urlparse(url).hostname == urllib.parse.urlparse(step["url"]).hostname:
                    headers.update(auth_headers(url))
                try:
                    with opener.open(urllib.request.Request(url, headers=headers), timeout=60) as r:
                        if total_size(r) != total or (etag and r.headers.get("ETag") not in (None, etag)):
                            raise UserError("The file changed on the server during the download. Press install again.")
                        fh.seek(pos)
                        while pos < end:
                            if stop.is_set():
                                raise Stopped
                            b = r.read(min(CHUNK, end - pos))
                            if not b:
                                raise OSError("the connection closed early")
                            fh.write(b)
                            pos += len(b)
                            tries = 0
                            track(job, step, len(b))
                        fh.flush()
                except (OSError, http.client.HTTPException) as e:      # HTTPError and URLError are OSErrors
                    if stop.is_set():
                        raise Stopped
                    code = getattr(e, "code", 0)
                    if code in (429, 503) and tries >= 2:      # not after one refusal: that can be a passing moment
                        with guard:
                            if live[0] > 1:
                                live[0] -= 1                           # the host wants fewer connections
                                raise Stopped
                    tries += 1
                    if tries > 6:
                        raise UserError(f"The download keeps failing ({f'HTTP {code}' if code else type(e).__name__}). "
                                        "Press install again to continue it.")
                    stop.wait(min(2 ** tries, 30))
                    if code in (400, 401, 403, 404, 410):
                        try:
                            renew(url)
                        except (OSError, http.client.HTTPException):
                            pass                                       # counted as a failed try next time round
        except BaseException:
            track(job, step, start - pos, measure=False)               # this piece starts again next time
            raise

    def connection():
        i = None
        try:
            with open(part, "r+b", buffering=0) as raw, io.BufferedRandom(raw, CHUNK) as fh:
                while not stop.is_set():
                    with guard:
                        i = todo.popleft() if todo else None
                    if i is None:
                        return
                    fetch(i, fh)
                    with guard:
                        done.add(i)
                        save()
        except Stopped:
            with guard:
                todo.appendleft(i)
        except Exception as e:
            errors.append(e)
            stop.set()

    while todo and not errors and not job["cancel"]:                   # again only if a piece was handed back at the end
        threads = [threading.Thread(target=connection, daemon=True) for _ in range(live[0])]
        for t in threads:
            t.start()
        for t in threads:
            while t.is_alive():
                t.join(0.3)
                if job["cancel"]:
                    stop.set()
    if errors:
        raise errors[0]
    if len(done) != count:
        raise UserError("Cancelled. The partial file is kept, so the next try continues from here.")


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

    recent.clear()
    part = (dest.with_name(dest.name + ".part") if dest else None)
    have = part.stat().st_size if part and part.exists() and not map_path(part).exists() else 0
    if have and have >= (step.get("size") or have + 1):
        have = 0                                 # nothing left to ask for: a complete file that was never checked
    headers = {"User-Agent": "lestat-installer/" + VERSION, "Range": f"bytes={have}-", **auth_headers(step["url"])}
    try:
        resp = opener.open(urllib.request.Request(with_token(step["url"]), headers=headers), timeout=60)
    except urllib.error.HTTPError as e:
        host = urllib.parse.urlparse(step["url"]).hostname or ""
        if e.code in (401, 403) and "huggingface" in host:
            page = step.get("page") or "its Hugging Face page"
            raise UserError(f"This file is locked. Sign in to Hugging Face, accept the terms on {page}, then add your token in Settings and install again.")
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
        total = total_size(resp) or (have + length if length else 0)
        if total and not step.get("size"):
            step["size"] = total
            job["total"] += total
        step["done"] = 0
        dest.parent.mkdir(parents=True, exist_ok=True)
        if total_size(resp) >= PARALLEL_MIN:
            download_parallel(job, step, resp, part, have)
        else:
            map_path(part).unlink(missing_ok=True)
            track(job, step, have, measure=False)
            with open(part, "ab" if have else "wb") as fh:
                while True:
                    if job["cancel"]:
                        raise UserError("Cancelled. The partial file is kept, so the next try continues from here.")
                    chunk = resp.read(CHUNK)
                    if not chunk:
                        break
                    fh.write(chunk)
                    track(job, step, len(chunk))
    if total and part.stat().st_size != total:
        raise UserError("The download stopped early. Press install again to continue it.")
    if step.get("sha256"):
        verify(part, step["sha256"], job, step)
    os.replace(part, dest)
    forget(part)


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
    recent.clear()
    seconds = 1.2 + min(size / 6e9, 3.5)
    while step["done"] < size:
        if job["cancel"]:
            raise UserError("Cancelled.")
        time.sleep(0.1)
        n = min(size - step["done"], int(size / seconds * 0.1))
        track(job, step, n)
    with lock:
        demo_models.append({"folder": step["folder"], "name": step["name"], "size": size})


def missing_libs(step):
    """The system libraries this node pack needs that ComfyUI's Python cannot load."""
    test = "import ctypes, sys\nfor n in sys.argv[1:]:\n    try: ctypes.CDLL(n)\n    except OSError: print(n)"
    p = subprocess.run([COMFY_PY, "-c", test, *step["apt"]], capture_output=True, text=True, timeout=60)
    return p.stdout.split()


def system_libs(step):
    """Install the system libraries of a node pack. "apt": {library file: Ubuntu package}.

    MediaPipe (the face finder of the lip-sync tools) loads libEGL and libGLESv2, and the pod image has neither.
    They live on the container's own disk, so a restarted pod loses them while the node pack stays on the volume."""
    with apt_lock:
        need = missing_libs(step)
        if need:
            libs_missing.add(step["name"])
            apt = ["env", "DEBIAN_FRONTEND=noninteractive", "apt-get", "-o", "DPkg::Lock::Timeout=120", "-o", "Acquire::Retries=3"]
            # The result of the update is not checked: one unreachable third-party source must not stop the install.
            subprocess.run(apt + ["update"], capture_output=True, timeout=600)
            run(apt + ["install", "-y", "--no-install-recommends", *sorted({step["apt"][n] for n in need})], "apt-get install")
            need = missing_libs(step)
            if need:
                raise UserError(f"{step['name']} still misses a system library: {', '.join(need)}.")
        libs_missing.discard(step["name"])


def repair_libs():
    """At start: node packs that are already installed get the system libraries this container does not have."""
    for n in {n["name"]: n for p in catalog()["packs"] for n in p.get("nodes", []) if n.get("apt")}.values():
        if (NODES / n["name"]).is_dir():
            try:
                system_libs(n)
                print(f"system libraries of {n['name']}: ok", flush=True)
            except Exception as e:  # shown as not installed: the Install button tries again
                libs_missing.add(n["name"])
                print(f"system libraries of {n['name']}: {type(e).__name__}: {e}", flush=True)


def install_node(job, step):
    if step.get("apt") and not DEMO:
        system_libs(step)
    if node_present(step):
        return
    if DEMO:
        time.sleep(0.8)
        demo_nodes.add(step["name"])
        job["restart"] = True
        nodes_changed()
        return
    dest = NODES / step["name"]
    if dest.exists():
        shutil.rmtree(dest)     # broken leftover (see node_present): start clean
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
        nodes_changed()
        return
    if step.get("local"):
        # One of our own node packs: it ships with the installer.
        src = (HERE.parent / "custom_nodes" / step["name"]).resolve()
        if not SAFE_NAME.match(step["name"]) or not (src / "__init__.py").is_file():
            raise UserError(f"{step['name']} is missing from this version of the installer. Restart the pod to update it.")
        pip_install(step)
        shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__"))
        job["restart"] = True
        nodes_changed()
        return
    if "pip" in step:
        pip_install(step)       # before the clone: if the packages do not fit, nothing is left half installed
    run(["git", "clone", "--depth", "1" if step.get("ref", "main") in ("main", "master") else "50",
         step["repo"], str(dest)], "git clone")
    ref = step.get("ref", "main")
    if ref not in ("main", "master"):
        run(["git", "-C", str(dest), "fetch", "--depth", "1", "origin", ref], "git fetch")
        run(["git", "-C", str(dest), "checkout", ref], "git checkout")
    req = dest / "requirements.txt"
    if req.exists() and "pip" not in step:
        run([COMFY_PY, "-m", "pip", "install", "--no-cache-dir", "-r", str(req)], "pip install")
    job["restart"] = True
    nodes_changed()


# Packages ComfyUI itself stands on: a node pack may never change their version.
PINNED = ("torch", "torchvision", "torchaudio", "numpy", "transformers", "tokenizers", "pillow", "opencv-python",
          "opencv-python-headless", "opencv-contrib-python", "opencv-contrib-python-headless", "comfy-kitchen", "av")


def pip_install(step):
    """Install a pack's Python packages from the catalog, without touching what ComfyUI runs on.

    "pip": normal install. "pip_no_deps": packages whose own requirements would replace something ComfyUI
    uses. "pip_if_missing": {module: package}, installed only when that module is not there yet.
    PINNED packages are held at their current version, and transformers is also named in the install, so
    pip keeps everything it needs (huggingface-hub, safetensors) inside the range it accepts. If a package
    cannot live with that, the install stops and ComfyUI stays as it was."""
    got = subprocess.run([COMFY_PY, "-m", "pip", "list", "--format=json", "--disable-pip-version-check"],
                         capture_output=True, text=True, timeout=120)
    if got.returncode:
        raise UserError("Could not read the installed Python packages, so nothing was installed.")
    have = {p["name"].lower(): p["version"] for p in json.loads(got.stdout)}
    limits = SETTINGS.parent / "constraints.txt"
    limits.parent.mkdir(parents=True, exist_ok=True)
    limits.write_text("".join(f"{n}=={have[n]}\n" for n in PINNED if n in have))
    base = [COMFY_PY, "-m", "pip", "install", "--no-cache-dir", "--disable-pip-version-check", "-c", str(limits)]
    if step.get("pip"):
        run(base + step["pip"] + [f"{n}=={have[n]}" for n in ("transformers",) if n in have], "pip install")
    alone = list(step.get("pip_no_deps", []))
    for module, package in step.get("pip_if_missing", {}).items():
        test = [COMFY_PY, "-c", "import sys, importlib.util as u; sys.exit(u.find_spec(sys.argv[1]) is None)", module]
        if subprocess.run(test, capture_output=True, timeout=60).returncode:
            alone.append(package)
    if alone:
        run(base + ["--no-deps"] + alone, "pip install")


# ---------------------------------------------------------------- ComfyUI restart after node installs

def nodes_changed():
    restart.update(status="waiting" if (RESTART_CMD or DEMO) else "manual", installed=time.time())


def node_steps_pending():
    with lock:
        return any(j["status"] in ("queued", "running") and
                   any(st["type"] != "file" and st.get("state") != "done" for st in j["steps"]) for j in jobs)


def comfy_get(path):
    """(HTTP status, JSON) from ComfyUI, or (0, None) when it does not answer."""
    if DEMO:
        return 200, {"queue_running": [], "queue_pending": []}
    try:
        with urllib.request.urlopen(COMFY_URL + path, timeout=3) as r:
            return r.status, json.loads(r.read() or b"null")
    except Exception:
        return 0, None


def comfy_started():
    """When the running ComfyUI started (epoch seconds), or 0 if unknown."""
    if DEMO:
        return 0
    try:
        pids = subprocess.run(["pgrep", "-f", "main.py.*--port 18188"], capture_output=True, text=True,
                              timeout=5).stdout.split()
        ages = [int(subprocess.run(["ps", "-o", "etimes=", "-p", pid], capture_output=True, text=True,
                                   timeout=5).stdout.strip() or 0) for pid in pids]
        return time.time() - min(ages) if ages else 0
    except Exception:
        return 0


def do_restart():
    restart.update(status="restarting", at=time.time())
    if not DEMO:
        subprocess.Popen(RESTART_CMD, shell=True)


def restarter():
    while True:
        time.sleep(5)
        st = restart["status"]
        try:
            if st == "waiting" and not node_steps_pending():
                code, q = comfy_get("/queue")
                if code != 200 or not isinstance(q, dict):
                    continue                                   # not up yet: it will load the nodes when it starts
                if comfy_started() > restart["installed"]:
                    restart["status"] = ""                     # started after the install: nodes already loaded
                elif not q.get("queue_running") and not q.get("queue_pending"):
                    do_restart()                               # idle: never cut a running generation
            elif st == "restarting":
                if time.time() - restart["at"] > 8 and comfy_get("/system_stats")[0] == 200:
                    restart.update(status="ready", at=time.time())
                elif time.time() - restart["at"] > 900:
                    restart["status"] = "failed"
            elif st == "ready" and time.time() - restart["at"] > 900:
                restart["status"] = ""
        except Exception as e:  # keep the thread alive whatever happens
            print(f"restarter: {type(e).__name__}: {e}", flush=True)


def run(cmd, what):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if p.returncode != 0:
        tail = (p.stderr or p.stdout).strip().splitlines()[-3:]
        raise UserError(f"{what} failed: " + " | ".join(tail))


# ---------------------------------------------------------------- actions

def act_install(body):
    w = next((p for p in catalog()["packs"] if p["id"] == body.get("id")), None)
    if not w:
        raise UserError("Unknown model pack.")
    with lock:
        if any(j["kind"] == "pack" and j["title"] == w["name"] and j["status"] in ("queued", "running") for j in jobs):
            raise UserError("This model pack is already in the queue.")
    if not DEMO:
        # Refuse up front instead of failing halfway through an 80 GB download on a full disk.
        # Packs share files (MiniMax H3 and Viggle Remake share 33 GB): count every missing file once,
        # across this install and everything already in the queue.
        missing = {(f["folder"], f["name"]): f.get("size") or 0 for f in w["files"] if not file_present(f)}
        with lock:
            for j in jobs:
                if j["status"] in ("queued", "running"):
                    for s in j["steps"]:
                        if s.get("type") == "file" and s.get("name") and not file_present(s):
                            missing[(s["folder"], s["name"])] = s.get("size") or 0
        need = sum(missing.values())
        free = shutil.disk_usage(MODELS if MODELS.exists() else COMFY).free
        if need + 2e9 > free:
            raise UserError(f"Not enough disk space: this needs {need / 1e9:.0f} GB more, "
                            f"{free / 1e9:.0f} GB is free. Make the pod's volume bigger, then try again.")
    steps = [{"type": "node", **n} for n in w.get("nodes", [])] + \
            [{"type": "file", **f} for f in w["files"]]
    return public(new_job("pack", w["name"], steps))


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
    if not RESTART_CMD and not DEMO:
        return {"message": "Restart the pod, or ComfyUI from its own menu, to load the new nodes."}
    do_restart()
    return {"message": "ComfyUI is restarting. It takes about a minute."}


# ---------------------------------------------------------------- update
# A pod takes the newest installer and pack list when it starts (runpod/bootstrap.sh). This does the same on a
# pod that is already running, so a new pack does not need a new pod or a terminal.

def git(*args, timeout=120):
    try:
        p = subprocess.run(["git", "-C", str(HERE.parent), *args], capture_output=True, timeout=timeout)
    except FileNotFoundError:
        raise UserError("Git is missing on this pod. Restart the pod to update.")
    except subprocess.TimeoutExpired:
        raise UserError("GitHub did not answer in time. Try again.")
    if p.returncode:
        raise UserError("Update failed: " + p.stderr.decode("utf-8", "replace").strip()[-200:])
    return p.stdout


def reexec():
    time.sleep(1)              # let the answer reach the browser first
    os.execv(sys.executable, [sys.executable, *sys.argv])


def act_update(_):
    global updating
    if DEMO:
        return {"changed": False, "message": "You have the newest version."}
    # Only the copy bootstrap.sh made: the reset below would wipe unsaved work in any other folder.
    if HERE.parent != (SETTINGS.parent / "src").resolve():
        raise UserError("This copy of the installer updates when the pod starts. Restart the pod.")
    with lock:
        if updating:
            raise UserError("Already updating.")
        if any(j["status"] in ("queued", "running") for j in jobs):
            raise UserError("Wait until the installs are finished, then update.")
        if restart["status"] in ("waiting", "restarting"):
            raise UserError("ComfyUI is about to restart. Try again in a minute.")
        if apt_lock.locked():
            raise UserError("Still installing system libraries. Try again in a minute.")
        updating = True
    done = False
    try:
        before = {p["id"] for p in catalog()["packs"]}
        if not (HERE.parent / ".git").exists():        # the copy built into the image has no git history
            git("init", "-q")
        git("fetch", "-q", "--depth", "1", REPO_URL, BRANCH)
        app, cat = git("show", "FETCH_HEAD:launcher/app.py"), git("show", "FETCH_HEAD:catalog/models.json")
        # Try the new version before it replaces this one: a broken update must not take the installer down.
        trial = SETTINGS.parent / "update_check.py"
        try:
            added = [p["name"] for p in json.loads(cat)["packs"] if p["id"] not in before]
            trial.write_bytes(app)
            if subprocess.run([sys.executable, str(trial), "--help"], capture_output=True, timeout=30).returncode:
                raise ValueError("the new version does not start")
        except (ValueError, KeyError, TypeError, subprocess.TimeoutExpired):
            raise UserError("The new version has a problem, so nothing was changed.")
        finally:
            trial.unlink(missing_ok=True)
        new_app = app.replace(b"\r\n", b"\n") != Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        git("add", "-A")                                # so the comparison also sees files changed by hand
        changed = subprocess.run(["git", "-C", str(HERE.parent), "diff", "--cached", "--quiet", "FETCH_HEAD"],
                                 capture_output=True, timeout=60).returncode != 0
        git("reset", "-q", "--hard", "FETCH_HEAD")
        done = new_app                                  # keep "updating" on: this process is about to be replaced
    finally:
        if not done:
            updating = False
    if new_app:
        threading.Thread(target=reexec, daemon=True).start()
    elif changed:
        threading.Thread(target=repair_libs, daemon=True).start()
    message = ("Updated. New packs: " + ", ".join(added) + ".") if added else "Updated." if changed else "You have the newest version."
    return {"changed": changed, "message": message}


ACTIONS = {"/api/install": act_install, "/api/model": act_model, "/api/node": act_node,
           "/api/cancel": act_cancel, "/api/settings": act_settings, "/api/restart": act_restart,
           "/api/update": act_update}


# ---------------------------------------------------------------- outputs
# Everything ComfyUI saved, by folder, so a whole folder (a dataset, a day of images) downloads as one
# ZIP instead of one image at a time. Pods are deleted after work, so this is the way out.

DEMO_OUTPUTS = [("Lestat/Dataset", 24, 71.3), ("Lestat/Image", 12, 40.2), ("Lestat/Image_detail", 12, 35.8),
                ("Lestat/Image_raw", 12, 18.1)]


def output_folders():
    if DEMO:
        return [{"path": p, "files": n, "mb": mb} for p, n, mb in DEMO_OUTPUTS]
    if not OUTPUT.is_dir():
        return []
    dirs = {}
    for f in OUTPUT.rglob("*"):
        if f.is_file() and not f.name.startswith("."):
            rel = "" if f.parent == OUTPUT else f.parent.relative_to(OUTPUT).as_posix()
            c = dirs.setdefault(rel, [0, 0])
            c[0] += 1
            c[1] += f.stat().st_size
    return [{"path": k, "files": v[0], "mb": round(v[1] / 1e6, 1)} for k, v in sorted(dirs.items())]


def output_dir(rel):
    """The asked folder inside ComfyUI's output folder, or None. '' means the whole output folder."""
    root = OUTPUT.resolve()
    target = (root / rel).resolve() if rel else root
    return target if target.is_relative_to(root) and target.is_dir() else None


def state():
    with lock:
        js = [public(j) for j in reversed(jobs)]
    cat = catalog()
    return {"version": VERSION, "demo": DEMO, "packs": catalog_view(), "workflows": cat.get("workflows", []), "jobs": js,
            "models": models_on_disk(), "nodes": nodes_on_disk(), "folders": FOLDERS,
            "tokens": {k: bool(v) for k, v in tokens.items()},
            "restart": restart["status"], "outputs": output_folders(),
            "catalogNote": cat.get("note", "")}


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


MIN_PASSWORD = 12   # the RunPod image's own rule for COMFYUI_PASSWORD: this page is on a public URL too


def ui_password():
    pw = os.environ.get("LESTAT_PASSWORD") or os.environ.get("COMFYUI_PASSWORD") or ""
    if DEMO:
        return pw or "demo"
    return pw if len(pw) >= MIN_PASSWORD else ""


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
.he{direction:rtl;text-align:right}
code{display:block;direction:ltr;text-align:left;margin-top:6px;font:12.5px ui-monospace,Consolas,monospace;color:#c9bff0}
</style></head><body><form method="post" action="/login"><img src="logo.svg" alt="lestat"><h1>Sign in</h1>
<p class="he" dir="rtl">הסיסמה של ComfyUI בפוד הזה, מתוך המשתנה:<code>COMFYUI_PASSWORD</code></p>
<input type="password" name="password" autocomplete="current-password" autofocus required>
<button>Open the installer</button>{msg}</form></body></html>"""
LOGIN_MSG = {"1": "סיסמה שגויה.", "2": "יותר מדי ניסיונות. ‏מחכים 15 דקות ומנסים שוב.",
             "3": "לא הוגדרה בפוד סיסמה של 12 תווים לפחות. ‏מגדירים אותה במשתנה הזה, ומפעילים את הפוד מחדש:<code>COMFYUI_PASSWORD</code>"}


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
            msg = f'<div class="e he" dir="rtl">{LOGIN_MSG[e]}</div>' if e in LOGIN_MSG else ""
            return self.send(200, LOGIN_PAGE.replace("{msg}", msg), "text/html; charset=utf-8")
        if path not in OPEN_PATHS and not self.authed():
            if path.startswith("/api/"):
                return self.send(401, {"error": "Sign in first."})
            return self.redirect("/login")
        if path == "/api/state":
            return self.send(200, state())
        if path == "/api/download":
            return self.download(urllib.parse.parse_qs(q.query).get("dir", [""])[0])
        f = (STATIC / ("index.html" if path in ("/", "") else path.lstrip("/"))).resolve()
        if f.is_relative_to(STATIC) and f.is_file() and f.suffix in TYPES:
            return self.send(200, f.read_bytes(), TYPES[f.suffix])
        self.send(404, {"error": "Not found"})

    def download(self, rel):
        """Streams one output folder as a ZIP. Images are already compressed, so files are stored as is."""
        name = "lestat_" + (re.sub(r"[^A-Za-z0-9]+", "_", rel).strip("_") or "all") + ".zip"
        if DEMO:
            target = None
        else:
            target = output_dir(rel)
            if target is None:
                return self.send(404, {"error": "No such folder."})
        self.send_response(200)
        for k, v in (("Content-Type", "application/zip"), ("Content-Disposition", f'attachment; filename="{name}"'),
                     ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"), ("Connection", "close")):
            self.send_header(k, v)
        self.end_headers()
        self.close_connection = True      # no Content-Length: the body ends when the connection closes
        try:
            with zipfile.ZipFile(self.wfile, "w", zipfile.ZIP_STORED) as z:
                if target is None:
                    z.writestr("demo.txt", "Demo mode: on a pod this ZIP holds every file in the folder.\n")
                    return
                for f in sorted(target.rglob("*")):
                    if f.is_file() and not f.name.startswith("."):
                        z.write(f, f.relative_to(target).as_posix())
        except (BrokenPipeError, ConnectionResetError):
            pass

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
        print(f"WARNING: no COMFYUI_PASSWORD or LESTAT_PASSWORD of {MIN_PASSWORD}+ characters is set, so nobody can sign in.", flush=True)
    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=restarter, daemon=True).start()
    if not DEMO:
        threading.Thread(target=repair_libs, daemon=True).start()
    print(f"Lestat installer {VERSION} on port {a.port}{' (demo)' if DEMO else ''}", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
