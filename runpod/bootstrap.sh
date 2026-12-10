#!/usr/bin/env bash
# Lestat bootstrap. Two ways it runs:
#
#   The Lestat image (ghcr.io/milanyoffe/lestat, docker/Dockerfile): docker/entry.sh runs it as the
#   pod's first process (LESTAT_IMAGE=1). Nothing to type: the installer comes up on its own.
#
#   The plain official image (runpod/comfyui), as a fallback: its ENTRYPOINT is /start.sh and it
#   ignores RunPod's "Container Start Command", so run this by hand in the pod's Web Terminal:
#     curl -fsSL https://raw.githubusercontent.com/Milanyoffe/lestat-installer/main/runpod/bootstrap.sh -o /tmp/lestat.sh && LESTAT_MANUAL=1 bash /tmp/lestat.sh
#   LESTAT_MANUAL=1: do steps 1-2 and return to the shell (ComfyUI is already running).
#
# What it does:
#   1. Clones or updates the Lestat repo into /workspace/.lestat/src (in the Lestat image, falls
#      back to the copy built into the image when GitHub cannot be reached).
#   1b. Plain image only: brings ComfyUI on the volume to COMFY_VERSION (files from the GitHub
#       tag). The Lestat image already has that version in its bundle.
#   2. Starts the Lestat Installer on port 3000 (detached, survives the terminal).
#   3. Hands over to the image's own /start.sh (not in manual mode).
# Nothing here is fatal, and nothing waits on the network for more than a few minutes.

set -u
# The public repo has the installer only: it installs model packs. Workflows come from the Lestat Toolkit.
REPO_URL="${LESTAT_REPO:-https://github.com/Milanyoffe/lestat-installer.git}"
BRANCH="${LESTAT_BRANCH:-main}"
BASE="${LESTAT_BASE:-/workspace/.lestat}"
SRC="$BASE/src"
COMFY="${COMFYUI_DIR:-/workspace/runpod-slim/ComfyUI}"
PORT="${LAUNCHER_PORT:-3000}"
LOG="$BASE/installer.log"
# Lestat workflows need ComfyUI 0.46+; the official image ships 0.45.
COMFY_VERSION="${LESTAT_COMFY_VERSION:-v0.47.3}"

log() { echo "[lestat] $*"; }

find_python() {
  # The official image uses $COMFY/.venv-cu128 (COMFYUI_VENV_NAME).
  for c in "$COMFY/${COMFYUI_VENV_NAME:-.venv-cu128}/bin/python" "$COMFY"/.venv*/bin/python "$COMFY/venv/bin/python"; do
    [ -x "$c" ] && { echo "$c"; return; }
  done
  command -v python3.12 || command -v python3
}
mkdir -p "$BASE"

# ---- 1. get or update the repo ------------------------------------------
# Every network step has a time limit: in the Lestat image this runs before /start.sh, so a hung
# download would hold up the whole pod.
if ! command -v git >/dev/null 2>&1; then
  # No git in the image: take the branch as a tarball (same content, no history).
  tmp="$(mktemp -d)"
  if curl -fsSL --max-time 120 "${REPO_URL%.git}/archive/refs/heads/$BRANCH.tar.gz" | tar xz -C "$tmp" --strip-components=1; then
    rm -rf "$SRC" && mv "$tmp" "$SRC" && log "installed from tarball (no git)"
  else
    rm -rf "$tmp"; log "could not download the Lestat repo ($REPO_URL)"
  fi
elif [ -d "$SRC/.git" ]; then
  if timeout 120 git -C "$SRC" fetch --depth 1 origin "$BRANCH" >/dev/null 2>&1 && git -C "$SRC" reset --hard FETCH_HEAD >/dev/null 2>&1; then
    log "updated to $(git -C "$SRC" rev-parse --short HEAD)"
  else
    log "update failed, using the copy from last start"
  fi
else
  rm -rf "$SRC"
  if timeout 120 git clone --depth 1 -b "$BRANCH" "$REPO_URL" "$SRC" >/dev/null 2>&1; then
    log "installed $(git -C "$SRC" rev-parse --short HEAD)"
  else
    rm -rf "$SRC"
    log "could not download the Lestat repo ($REPO_URL)"
  fi
fi
# The Lestat image carries its own copy (/opt/lestat): use it when there is nothing better.
if [ ! -f "$SRC/launcher/app.py" ] && [ -f /opt/lestat/launcher/app.py ]; then
  rm -rf "$SRC" && mkdir -p "$SRC" && cp -a /opt/lestat/launcher /opt/lestat/catalog /opt/lestat/runpod "$SRC/" \
    && log "using the installer built into the image (${LESTAT_IMAGE_VERSION:-unknown version})"
fi

# ---- 1a. a ComfyUI restart that does not need a pod restart ---------------
# The image starts ComfyUI once (python main.py ... --listen 127.0.0.1 --port 18188,
# behind its password proxy on 8188) and never restarts it. Stopping the pod to
# restart it can lose the GPU, so the installer's Restart button runs this instead:
# stop main.py, start it again with the image's arguments. The proxy keeps running.
# Written now, run later: anything that depends on the running pod is looked up when it runs
# (on a new volume the venv does not exist yet at this point).
cat >"$BASE/restart_comfy.sh" <<EOF
#!/usr/bin/env bash
# The settings /start.sh gave ComfyUI: CUDA compat LD_LIBRARY_PATH, pip constraints, the venv.
[ -f /etc/rp_environment ] && . /etc/rp_environment
pkill -f "main.py.*--port 18188" ; sleep 3 ; pkill -9 -f "main.py.*--port 18188"
cd "$COMFY" || exit 1
PY="$COMFY/${COMFYUI_VENV_NAME:-.venv-cu128}/bin/python"
[ -x "\$PY" ] || PY="\$(command -v python3.12 || command -v python3)"
args=(--enable-manager)
skip=
[ -s /workspace/runpod-slim/comfyui_args.txt ] && while read -r w; do
  # --listen/--port are ours to set; drop them and the value that follows.
  if [ -n "\$skip" ]; then skip=; [ "\${w#-}" != "\$w" ] || continue; fi
  case "\$w" in --listen|--port) skip=1 ;; --listen=*|--port=*|--) ;; *) args+=("\$w") ;; esac
done < <(grep -v '^[[:space:]]*#' /workspace/runpod-slim/comfyui_args.txt | tr -s '[:space:]' '\n' | grep -v '^\$')
nohup setsid "\$PY" main.py "\${args[@]}" --listen 127.0.0.1 --port 18188 >>"$BASE/comfyui.log" 2>&1 </dev/null &
echo "[lestat] ComfyUI restarting, log: $BASE/comfyui.log"
EOF
chmod +x "$BASE/restart_comfy.sh"
export COMFY_RESTART_CMD="bash $BASE/restart_comfy.sh"

# ---- 1b. bring ComfyUI to the pinned version (plain image only) ---------
# The plain image copies ComfyUI to the volume without .git, so the tag tarball is
# laid over it. Models, user data, custom nodes and the venv are not touched.
# The running ComfyUI keeps the old code until it restarts (step 1a).
# The Lestat image skips this: its bundle already has the version, with RunPod's
# core patch, and /start.sh syncs it to the volume.
if [ -n "${LESTAT_IMAGE:-}" ]; then
  log "Lestat image ${LESTAT_IMAGE_VERSION:-}, ComfyUI ${LESTAT_COMFY_VERSION:-} from the image"
elif [ -f "$COMFY/comfyui_version.py" ]; then
  have="$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$COMFY/comfyui_version.py")"
  want="${COMFY_VERSION#v}"
  if [ "$have" != "$want" ]; then
    log "updating ComfyUI $have -> $want"
    tmp="$(mktemp -d)"
    if curl -fsSL --max-time 300 "https://github.com/Comfy-Org/ComfyUI/archive/refs/tags/$COMFY_VERSION.tar.gz" | tar xz -C "$tmp" --strip-components=1        && rsync -a --exclude=/models --exclude=/input --exclude=/output --exclude=/user             --exclude=/custom_nodes --exclude='/.venv*' --exclude=/extra_model_paths.yaml             --exclude=/.runpod-bundle-version "$tmp/" "$COMFY/"; then
      if "$(find_python)" -m pip install -q -r "$COMFY/requirements.txt" >>"$BASE/comfy-update.log" 2>&1; then
        log "ComfyUI files are now $want. Press Restart ComfyUI in the installer to load them."
      else
        log "ComfyUI requirements failed, see $BASE/comfy-update.log"
      fi
    else
      log "ComfyUI update failed, keeping $have"
    fi
    rm -rf "$tmp"
  else
    log "ComfyUI is $have"
  fi
elif [ -d "$COMFY" ]; then
  log "no comfyui_version.py in $COMFY, cannot check the version"
fi

# ---- 2. start the installer in the background ---------------------------
start_installer() {
  # On a fresh volume the image's /start.sh first copies ComfyUI into /workspace, then makes its
  # venv. Wait for both (max 60 min, a network volume is slow): the installer must not write into a half-copied ComfyUI, and
  # it must use the venv's Python, so node requirements land on the volume.
  local venv_py="$COMFY/${COMFYUI_VENV_NAME:-.venv-cu128}/bin/python"
  for _ in $(seq 1 720); do
    [ -f "$COMFY/main.py" ] && [ -x "$venv_py" ] && [ ! -e "$COMFY/${COMFYUI_VENV_NAME:-.venv-cu128}/.runpod-migration-incomplete" ] && break
    sleep 5
  done
  [ -f "$COMFY/main.py" ] || { log "ComfyUI not found at $COMFY, installer not started"; return; }
  [ -x "$venv_py" ] || log "no ComfyUI venv at $venv_py yet, using the image's Python"

  # Use the same Python as ComfyUI, so node requirements land in the right place.
  PY="$(find_python)"

  export COMFYUI_DIR="$COMFY" COMFY_PYTHON="$PY" PIP_BREAK_SYSTEM_PACKAGES=1
  # /start.sh sets these only in its own process, which starts after this one: without them a
  # custom node's requirements could pull a PyPI torch into the venv and break CUDA.
  if [ -f /opt/comfyui-runtime-constraints.txt ]; then
    export PIP_CONSTRAINT="${PIP_CONSTRAINT:-/opt/comfyui-runtime-constraints.txt}"
    export PIP_BUILD_CONSTRAINT="${PIP_BUILD_CONSTRAINT:-/opt/comfyui-runtime-constraints.txt}"
  fi
  export LESTAT_CATALOG="$SRC/catalog/models.json"
  log "installer on port $PORT (python: $PY)"
  pkill -f "$SRC/launcher/app.py" 2>/dev/null
  nohup setsid "$PY" "$SRC/launcher/app.py" --port "$PORT" >>"$LOG" 2>&1 </dev/null &
}
if [ -f "$SRC/launcher/app.py" ]; then
  if [ -n "${LESTAT_MANUAL:-}" ]; then
    start_installer
    sleep 3
    log "done. Open port $PORT. Installer log: $LOG"
    exit 0
  fi
  ( start_installer ) &
fi

# ---- 3. hand over to the image's own start script -----------------------
if [ -x /start.sh ]; then
  exec /start.sh
fi
log "/start.sh not found in this image"
sleep infinity
