#!/usr/bin/env bash
# Entrypoint of the Lestat image (docker/Dockerfile). PID 1 of the pod.
# Runs runpod/bootstrap.sh, which starts the Lestat Installer in the background and then execs the
# official image's /start.sh (SSH, Jupyter, the ComfyUI password proxy, ComfyUI). Arguments, such as
# a RunPod "Container Start Command", are ignored, as the official image ignores them too.
set -u

# JupyterLab starts only with a password. Unless the pod sets its own, it uses the ComfyUI password,
# but only one of 12+ characters, the same rule /start.sh applies to ComfyUI (Jupyter is a root shell).
pw="${COMFYUI_PASSWORD:-}"
if [ -z "${JUPYTER_PASSWORD:-}" ] && [ "${#pw}" -ge 12 ]; then
  export JUPYTER_PASSWORD="$pw"
fi
unset pw

if [ -f /opt/lestat/runpod/bootstrap.sh ]; then
  exec bash /opt/lestat/runpod/bootstrap.sh
fi
echo "[lestat] /opt/lestat/runpod/bootstrap.sh is missing; starting the image without the installer"
exec /start.sh
