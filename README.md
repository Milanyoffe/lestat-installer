# Lestat Installer

The installer that runs inside the Lestat RunPod template. It installs model packs with one click:
each pack is one model family (Krea 2, Qwen Image 2.1, MiniMax H3, Viggle Remake...) with its text
encoder, VAE, LoRAs and custom nodes, each in the right ComfyUI folder. Files that two packs share
download once, and every file is checked against its SHA-256.

- Sign in with your pod's ComfyUI password (the `COMFYUI_PASSWORD` you set on the pod).
- The workflows themselves come from the Lestat Toolkit. The installer shows which packs each one needs.
- Your tokens (Hugging Face, Civitai) stay on your pod, in `/workspace/.lestat/settings.json`.

Copyright (c) 2026 Lestat. All rights reserved. This code is published so the template can run it;
it is not licensed for reuse.
