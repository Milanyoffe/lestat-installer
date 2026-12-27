# Lestat Installer

The Lestat RunPod image and the installer that runs inside it. It installs model packs with one click:
each pack is one model family (Krea 2, Qwen Image 2.1, MiniMax H3, Viggle Remake...) with its text
encoder, VAE, LoRAs and custom nodes, each in the right ComfyUI folder. Files that two packs share
download once, and every file is checked against its SHA-256.

- Sign in with your pod's ComfyUI password (the `COMFYUI_PASSWORD` you set on the pod).
- The workflows themselves come from the Lestat Toolkit. The installer shows which packs each one needs.
- Your tokens (Hugging Face, Civitai) stay on your pod, in `/workspace/.lestat/settings.json`.

The image (`docker/`) is the official RunPod ComfyUI image with ComfyUI pinned to the version the
Lestat workflows need and the installer starting on port 3000 by itself. GitHub Actions builds it,
tests it without a GPU and pushes it to `ghcr.io`.

Copyright (c) 2026 Lestat. All rights reserved. This code is published so the template can run it;
it is not licensed for reuse. Parts of `custom_nodes/ComfyUI-Lestat-MuseTalk` come from MuseTalk (MIT), see its
NOTICE file.
