#!/usr/bin/env bash
# Lestat bootstrap for the official RunPod ComfyUI image (runpod/comfyui).
#
# IMPORTANT (checked 5.12.2026): the official image has ENTRYPOINT /start.sh, so
# RunPod's "Container Start Command" is passed to /start.sh as arguments and is
# ignored. Until we ship our own image, run this by hand in the pod's Web Terminal:
#   curl -fsSL https://raw.githubusercontent.com/Milanyoffe/lestat-installer/main/runpod/bootstrap.sh -o /tmp/lestat.sh && LESTAT_MANUAL=1 bash /tmp/lestat.sh
# LESTAT_MANUAL=1: do steps 1-2 and return to the shell (ComfyUI is already running).
#
# What it does:
#   1. Clones or updates the Lestat repo into /workspace/.lestat/src.
#   1b. Brings ComfyUI on the volume to COMFY_VERSION (files from the GitHub tag,
#       the image's sync keeps them until the image bundle itself changes).
#   2. Starts the Lestat Installer on port 3000 (detached, survives the terminal).
#   3. Hands over to the image's own /start.sh (not in manual mode).
# Nothing here is fatal.

set -u
# The public repo has the installer only. Workflows come from the Toolkit API with the buyer's own key.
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
if ! command -v git >/dev/null 2>&1; then
  # No git in the image: take the branch as a tarball (same content, no history).
  tmp="$(mktemp -d)"
  if curl -fsSL "${REPO_URL%.git}/archive/refs/heads/$BRANCH.tar.gz" | tar xz -C "$tmp" --strip-components=1; then
    rm -rf "$SRC" && mv "$tmp" "$SRC" && log "installed from tarball (no git)"
  else
    rm -rf "$tmp"; log "could not download the Lestat repo ($REPO_URL)"
  fi
elif [ -d "$SRC/.git" ]; then
  if git -C "$SRC" fetch --depth 1 origin "$BRANCH" >/dev/null 2>&1 && git -C "$SRC" reset --hard FETCH_HEAD >/dev/null 2>&1; then
    log "updated to $(git -C "$SRC" rev-parse --short HEAD)"
  else
    log "update failed, using the copy from last start"
  fi
else
  rm -rf "$SRC"
  if git clone --depth 1 -b "$BRANCH" "$REPO_URL" "$SRC" >/dev/null 2>&1; then
    log "installed $(git -C "$SRC" rev-parse --short HEAD)"
  else
    log "could not download the Lestat repo ($REPO_URL)"
  fi
fi

# ---- 1a. a ComfyUI restart that does not need a pod restart ---------------
# The image starts ComfyUI once (python main.py ... --listen 127.0.0.1 --port 18188,
# behind its password proxy on 8188) and never restarts it. Stopping the pod to
# restart it can lose the GPU, so the installer's Restart button runs this instead:
# stop main.py, start it again with the image's arguments. The proxy keeps running.
cat >"$BASE/restart_comfy.sh" <<EOF
#!/usr/bin/env bash
pkill -f "main.py.*--port 18188" ; sleep 3 ; pkill -9 -f "main.py.*--port 18188"
cd "$COMFY" || exit 1
args=(--enable-manager)
skip=
[ -s /workspace/runpod-slim/comfyui_args.txt ] && while read -r w; do
  # --listen/--port are ours to set; drop them and the value that follows.
  if [ -n "\$skip" ]; then skip=; [ "\${w#-}" != "\$w" ] || continue; fi
  case "\$w" in --listen|--port) skip=1 ;; --listen=*|--port=*|--) ;; *) args+=("\$w") ;; esac
done < <(grep -v '^[[:space:]]*#' /workspace/runpod-slim/comfyui_args.txt | tr -s '[:space:]' '\n' | grep -v '^\$')
nohup setsid "$(find_python)" main.py "\${args[@]}" --listen 127.0.0.1 --port 18188 >>"$BASE/comfyui.log" 2>&1 </dev/null &
echo "[lestat] ComfyUI restarting, log: $BASE/comfyui.log"
EOF
chmod +x "$BASE/restart_comfy.sh"
export COMFY_RESTART_CMD="bash $BASE/restart_comfy.sh"

# ---- 1b. bring ComfyUI to the pinned version ---------------------------
# The image copies ComfyUI to the volume without .git, so the tag tarball is
# laid over it. Models, user data, custom nodes and the venv are not touched.
# The running ComfyUI keeps the old code until it restarts (step 1a).
if [ -f "$COMFY/comfyui_version.py" ]; then
  have="$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$COMFY/comfyui_version.py")"
  want="${COMFY_VERSION#v}"
  if [ "$have" != "$want" ]; then
    log "updating ComfyUI $have -> $want"
    tmp="$(mktemp -d)"
    if curl -fsSL "https://github.com/Comfy-Org/ComfyUI/archive/refs/tags/$COMFY_VERSION.tar.gz" | tar xz -C "$tmp" --strip-components=1        && rsync -a --exclude=/models --exclude=/input --exclude=/output --exclude=/user             --exclude=/custom_nodes --exclude='/.venv*' --exclude=/extra_model_paths.yaml             --exclude=/.runpod-bundle-version "$tmp/" "$COMFY/"; then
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
  # On a fresh volume the image copies ComfyUI into /workspace first. Wait for it (max 20 min).
  for _ in $(seq 1 240); do
    [ -f "$COMFY/main.py" ] && break
    sleep 5
  done
  [ -f "$COMFY/main.py" ] || { log "ComfyUI not found at $COMFY, installer not started"; return; }

  # Use the same Python as ComfyUI, so node requirements land in the right place.
  PY="$(find_python)"

  export COMFYUI_DIR="$COMFY" COMFY_PYTHON="$PY" PIP_BREAK_SYSTEM_PACKAGES=1
  export LESTAT_CATALOG="$SRC/catalog/workflows.json" LESTAT_WORKFLOWS="$SRC/workflows"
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
