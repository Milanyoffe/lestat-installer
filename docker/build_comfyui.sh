#!/usr/bin/env bash
# Runs once, at image build time (docker/Dockerfile). Puts ComfyUI $COMFY_VERSION into the official
# image's baked bundle (/opt/comfyui-baked), applies RunPod's core patch again, installs the packages
# that ComfyUI release pins, and marks the bundle as changed.
#
# Why the bundle: the image's /start.sh copies /opt/comfyui-baked to /workspace on a new volume, and
# re-syncs an older volume when the bundle's .runpod-bundle-version file changes. So ComfyUI is at the
# right version from the first boot, with nothing to download or restart on the pod.
set -euo pipefail

: "${COMFY_VERSION:?}" "${LESTAT_VERSION:?}"
B=/opt/comfyui-baked
PATCH="$(dirname "$0")/runpod-core.patch"

test -f "$B/main.py"
test -f "$B/.runpod-bundle-version"
# The bundle is a git repo made in another build stage: let git work in it whoever owns it.
git config --global --add safe.directory "$B"
test -f "$PATCH"

echo "[lestat] ComfyUI in the image: $(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$B/comfyui_version.py") -> ${COMFY_VERSION#v}"
tmp="$(mktemp -d)"
curl -fsSL --retry 3 --max-time 300 \
  "https://github.com/Comfy-Org/ComfyUI/archive/refs/tags/${COMFY_VERSION}.tar.gz" \
  | tar xz -C "$tmp" --strip-components=1
test -f "$tmp/main.py"

# The same exclusions as the image's own sync (sync_comfyui_from_baked in /start.sh), plus its
# git repo: custom nodes, models and user data in the bundle stay as the image made them.
rsync -a --delete \
  --exclude=/.git --exclude=/.runpod-bundle-version --exclude=/custom_nodes --exclude=/models \
  --exclude=/input --exclude=/output --exclude=/user --exclude=/extra_model_paths.yaml \
  "$tmp/" "$B/"
rm -rf "$tmp"

cd "$B"
git apply --check "$PATCH"
git apply "$PATCH"
grep -qx "__version__ = \"${COMFY_VERSION#v}\"" comfyui_version.py
for f in server.py api_server/routes/internal/internal_routes.py comfy_extras/nodes_dataset.py; do
  grep -q 'Runpod image' "$f"
done

# The packages this release pins, into the image's Python (the pod's venv sees them through
# --system-site-packages), so /start.sh finds them in place and installs nothing at boot.
# The image's constraints file keeps torch on its CUDA build.
constraints=()
if [ -f /opt/comfyui-runtime-constraints.txt ]; then
  constraints=(-c /opt/comfyui-runtime-constraints.txt)
fi
python3.12 -m pip install --no-cache-dir --break-system-packages "${constraints[@]}" -r requirements.txt
python3.12 "$(dirname "$0")/check_pins.py" requirements.txt

# A new bundle version: /start.sh re-syncs any volume made by an older image.
printf 'LESTAT_COMFYUI=%s\nLESTAT_IMAGE=%s\n' "$COMFY_VERSION" "$LESTAT_VERSION" >> .runpod-bundle-version

# Keep the bundle's git repo in step with the files, so ComfyUI-Manager reports this version.
if git rev-parse --git-dir >/dev/null 2>&1; then
  git add -A
  git -c user.name="Lestat build" -c user.email="build@lestat.invalid" \
    commit -q --allow-empty -m "ComfyUI ${COMFY_VERSION} with the RunPod core patch (Lestat image ${LESTAT_VERSION})"
  git tag -f "$COMFY_VERSION" >/dev/null
fi
echo "[lestat] ComfyUI ${COMFY_VERSION#v} is in the bundle"
