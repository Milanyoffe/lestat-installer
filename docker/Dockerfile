# Lestat RunPod image = the official RunPod ComfyUI image, plus:
#   1. ComfyUI at the version the Lestat workflows need (the official tag ships an older one), with
#      RunPod's own security patch applied again on top (docker/build_comfyui.sh).
#   2. The Lestat Installer, started on port 3000 when the pod boots. No Web Terminal step.
#   3. JupyterLab on the pod's COMFYUI_PASSWORD when no JUPYTER_PASSWORD is set.
# Everything else (the password proxy on 8188, SSH, Jupyter, copying ComfyUI to /workspace) is the
# official image's own /start.sh, unchanged: docker/entry.sh runs our part, then hands over to it.
#
# Built, tested and pushed by .github/workflows/image.yml in the public repo (lestat-installer),
# from the repo root:  docker build -f docker/Dockerfile .
# BuildKit pushes the base image's layers unchanged (the workflow checks their digests), so a RunPod
# host that already has runpod/comfyui pulls only the layers below.

# Pinned by digest: a re-pushed tag cannot change what our patch and sync were checked against.
ARG BASE_IMAGE=runpod/comfyui:3.0.0-comfyuiv0.45.0-cuda12.8@sha256:bade82cce1371ab40f9aea339957ac14456619bdc2d75b06919302e197245583
FROM ${BASE_IMAGE}

ARG COMFY_VERSION=v0.47.3
ARG LESTAT_VERSION=dev

LABEL org.opencontainers.image.source="https://github.com/Milanyoffe/lestat-installer" \
      org.opencontainers.image.title="Lestat" \
      org.opencontainers.image.description="ComfyUI on RunPod with the Lestat Installer"

# ---- 1. ComfyUI at COMFY_VERSION in the image's baked bundle ----
COPY docker/build_comfyui.sh docker/check_pins.py docker/runpod-core.patch /tmp/lestat-build/
RUN COMFY_VERSION="${COMFY_VERSION}" LESTAT_VERSION="${LESTAT_VERSION}" \
      bash /tmp/lestat-build/build_comfyui.sh \
 && rm -rf /tmp/lestat-build

# ---- 2. the Lestat Installer ----
# The copy for a pod's first boot. At every boot bootstrap.sh first tries to update it from the
# public repo, so catalog fixes reach pods without a new image.
COPY launcher /opt/lestat/launcher
COPY catalog /opt/lestat/catalog
COPY runpod /opt/lestat/runpod
COPY docker/entry.sh /opt/lestat/entry.sh
RUN chmod 755 /opt/lestat/entry.sh /opt/lestat/runpod/bootstrap.sh \
 && bash -n /opt/lestat/entry.sh \
 && bash -n /opt/lestat/runpod/bootstrap.sh \
 && python3.12 -m py_compile /opt/lestat/launcher/app.py \
 && python3.12 -c "import json; json.load(open('/opt/lestat/catalog/models.json', encoding='utf-8'))"

ENV LESTAT_IMAGE=1 \
    LESTAT_IMAGE_VERSION=${LESTAT_VERSION} \
    LESTAT_COMFY_VERSION=${COMFY_VERSION}

# The official image's ENTRYPOINT is /start.sh; ours runs first and then execs it.
ENTRYPOINT ["/opt/lestat/entry.sh"]
