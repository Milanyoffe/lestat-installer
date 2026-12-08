# Lestat Installer

The installer that runs inside the Lestat RunPod template. It downloads the models and custom nodes
each Lestat workflow needs into the right ComfyUI folders, with one click.

- Sign in with your pod's ComfyUI password (the `COMFYUI_PASSWORD` you set on the pod).
- The workflows themselves come from the Lestat Toolkit, with the username and key from your
  purchase email. Add them under **Settings**.
- Your tokens (Hugging Face, Civitai, Lestat) stay on your pod, in `/workspace/.lestat/settings.json`.

Copyright (c) 2026 Lestat. All rights reserved. This code is published so the template can run it;
it is not licensed for reuse.
