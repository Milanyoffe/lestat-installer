#!/usr/bin/env bash
# Smoke test of a built Lestat image, on a machine without a GPU (the GitHub runner):
#   bash docker/smoke_test.sh <image>    (with COMFYUI_PASSWORD, 12+ characters, in the environment)
# 1. Inside the image: ComfyUI version, RunPod's patch, the pinned packages, ComfyUI starting on CPU.
# 2. A whole pod boot, as RunPod does it: entrypoint, installer on 3000 (and its sign-in), the
#    password proxy on 8188, JupyterLab on 8888. ComfyUI runs with --cpu from comfyui_args.txt.
set -euo pipefail
IMAGE="${1:?usage: smoke_test.sh <image>}"
: "${COMFYUI_PASSWORD:?set COMFYUI_PASSWORD (12+ characters) in the environment}"
DIR="$(cd "$(dirname "$0")" && pwd)"

echo "== 1. inside the image"
docker run --rm --entrypoint bash -v "$DIR/check_pins.py:/tmp/check_pins.py:ro" "$IMAGE" -c '
  set -euo pipefail
  B=/opt/comfyui-baked
  cat "$B/.runpod-bundle-version"
  grep -qx "__version__ = \"${LESTAT_COMFY_VERSION#v}\"" "$B/comfyui_version.py"
  for f in server.py api_server/routes/internal/internal_routes.py comfy_extras/nodes_dataset.py; do
    grep -q "Runpod image" "$B/$f"
  done
  python3.12 /tmp/check_pins.py "$B/requirements.txt"
  test -x /opt/lestat/entry.sh
  test -f /opt/lestat/launcher/app.py
  test -f /opt/lestat/catalog/models.json
  cp -a "$B" /tmp/comfy && cd /tmp/comfy
  timeout 900 python3.12 main.py --cpu --quick-test-for-ci
  echo "ComfyUI imports and loads its nodes on CPU"
'

echo "== 2. a pod boot"
ws="$(mktemp -d)"
mkdir -p "$ws/runpod-slim"
printf '%s\n' "# smoke test: no GPU on the runner" "--cpu" > "$ws/runpod-slim/comfyui_args.txt"
cid="$(docker run -d -e COMFYUI_PASSWORD -v "$ws:/workspace" \
  -p 127.0.0.1:13000:3000 -p 127.0.0.1:18188:8188 -p 127.0.0.1:18888:8888 "$IMAGE")"
cleanup() {
  echo "---- container log (last 200 lines)"
  docker logs "$cid" 2>&1 | tail -200 || true
  echo "---- installer log"
  docker exec "$cid" cat /workspace/.lestat/installer.log 2>/dev/null || true
  docker rm -f "$cid" >/dev/null 2>&1 || true
}
trap cleanup EXIT

wait_for() {  # <what> <seconds> <command...>
  local what="$1" limit="$2" t=0
  shift 2
  until "$@" >/dev/null 2>&1; do
    if [ "$t" -ge "$limit" ]; then echo "FAIL: $what (waited ${limit}s)"; return 1; fi
    if ! docker inspect -f '{{.State.Running}}' "$cid" | grep -qx true; then echo "FAIL: the container stopped"; return 1; fi
    sleep 5; t=$((t + 5))
  done
  echo "ok: $what (${t}s)"
}
code() { curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$@" || true; }

wait_for "installer answers on 3000" 900 curl -fs --max-time 5 http://127.0.0.1:13000/api/health
wait_for "ComfyUI behind the password proxy on 8188 (401 without a password)" 900 \
  bash -c '[ "$(curl -s -o /dev/null -w "%{http_code}" --max-time 5 http://127.0.0.1:18188/)" = 401 ]'
# JupyterLab is up, refuses a request without the password, and takes the ComfyUI password.
wait_for "JupyterLab answers with the password on 8888" 300 \
  bash -c '[ "$(curl -s -o /dev/null -w "%{http_code}" --max-time 5 -H "Authorization: token $COMFYUI_PASSWORD" http://127.0.0.1:18888/api/status)" = 200 ]'
c="$(code http://127.0.0.1:18888/api/status)"
case "$c" in 401|403) echo "ok: JupyterLab refuses a request without the password ($c)" ;; *) echo "FAIL: JupyterLab without a password answered $c"; exit 1 ;; esac

# The installer's sign-in takes the pod's COMFYUI_PASSWORD and refuses a wrong one.
jar="$(mktemp)"
[ "$(code -c "$jar" --data-urlencode "password=$COMFYUI_PASSWORD" http://127.0.0.1:13000/login)" = 303 ]
[ "$(code -b "$jar" http://127.0.0.1:13000/api/state)" = 200 ]
curl -fs -b "$jar" http://127.0.0.1:13000/api/state | python3 -c "import json,sys; s=json.load(sys.stdin); assert s['packs'], 'no packs'; print('ok: installer sign-in works,', len(s['packs']), 'packs')"
[ "$(code http://127.0.0.1:13000/api/state)" = 401 ]
bad="$(curl -s -o /dev/null -w '%{redirect_url}' --data-urlencode 'password=wrong-password-123' http://127.0.0.1:13000/login)"
case "$bad" in *e=1*) echo "ok: a wrong password is refused" ;; *) echo "FAIL: wrong password answer: $bad"; exit 1 ;; esac

# ComfyUI itself, through the proxy, with the password. The 401 above only shows the proxy is up:
# until ComfyUI listens, the proxy answers 502.
wait_for "ComfyUI answers through the proxy with the password" 900 \
  bash -c '[ "$(curl -s -o /dev/null -w "%{http_code}" --max-time 5 -u "user:$COMFYUI_PASSWORD" http://127.0.0.1:18188/system_stats)" = 200 ]'

# The installer runs on the volume's venv Python, and ComfyUI is the image's version.
docker exec "$cid" bash -c 'ps -eo args | grep -q "^/workspace/runpod-slim/ComfyUI/[.]venv[^ ]*/bin/python .*launcher/app.py"' \
  || { echo "FAIL: the installer does not run on the ComfyUI venv:"; docker exec "$cid" bash -c 'ps -eo args | grep "[l]auncher/app.py"'; exit 1; }
echo "ok: the installer uses the ComfyUI venv"
docker exec "$cid" bash -c 'grep -qx "__version__ = \"${LESTAT_COMFY_VERSION#v}\"" /workspace/runpod-slim/ComfyUI/comfyui_version.py'
echo "ok: ComfyUI on the volume is the image's version"

# The installer's Restart ComfyUI button: ComfyUI comes back, on the venv Python.
docker exec "$cid" bash /workspace/.lestat/restart_comfy.sh
sleep 10
wait_for "ComfyUI back after a restart from the installer" 600 \
  bash -c '[ "$(curl -s -o /dev/null -w "%{http_code}" --max-time 5 -u "user:$COMFYUI_PASSWORD" http://127.0.0.1:18188/system_stats)" = 200 ]'
docker exec "$cid" bash -c 'ps -eo args | grep -q "^/workspace/runpod-slim/ComfyUI/[.]venv[^ ]*/bin/python main.py .*--port 18188"' \
  || { echo "FAIL: the restarted ComfyUI is not on the venv Python:"; docker exec "$cid" bash -c 'ps -eo args | grep "[m]ain.py"'; exit 1; }
echo "ok: the restarted ComfyUI runs on the venv"
echo "SMOKE TEST PASSED"
