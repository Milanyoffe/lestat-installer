"""ComfyUI node for MuseTalk 1.5 (see NOTICE). Models, all inside ComfyUI/models:
  musetalk/unet.pth, musetalk/musetalk.json      MuseTalk 1.5
  musetalk/sd-vae-ft-mse/                        config.json, diffusion_pytorch_model.safetensors
  musetalk/whisper-tiny/                         config.json, model.safetensors, preprocessor_config.json
  mediapipe/face_landmarker.task                 finds the face"""
import json
import math
import os

import cv2
import numpy as np
import torch

import comfy.model_management as mm
import comfy.utils
import folder_paths

from . import geometry as geo

SAMPLE_RATE = 16000
SIZE = 256               # MuseTalk redraws the face at 256 x 256
_LOADED = {}


def _path(*parts):
    p = os.path.join(folder_paths.models_dir, *parts)
    if not os.path.exists(p):
        raise FileNotFoundError(f"MuseTalk file missing: models/{'/'.join(parts)}. Install the MuseTalk pack in the Lestat Installer.")
    return p


def _load():
    if _LOADED:
        return _LOADED
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from transformers import WhisperFeatureExtractor, WhisperModel

    with open(_path("musetalk", "musetalk.json"), encoding="utf-8") as f:
        config = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    unet = UNet2DConditionModel(**config)
    unet.load_state_dict(torch.load(_path("musetalk", "unet.pth"), map_location="cpu", weights_only=True))
    whisper_dir = os.path.dirname(_path("musetalk", "whisper-tiny", "model.safetensors"))
    vae_dir = os.path.dirname(_path("musetalk", "sd-vae-ft-mse", "config.json"))
    _LOADED.update(
        unet=unet.to(torch.float16).eval(),
        vae=AutoencoderKL.from_pretrained(vae_dir, local_files_only=True).to(torch.float16).eval(),
        whisper=WhisperModel.from_pretrained(whisper_dir, local_files_only=True).to(torch.float16).eval(),
        mel=WhisperFeatureExtractor.from_pretrained(whisper_dir, local_files_only=True))
    return _LOADED


def _find_faces(frames):
    """The 478 face points of the largest face in every frame, or None."""
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision

    with open(_path("mediapipe", "face_landmarker.task"), "rb") as f:
        model = f.read()
    finder = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_buffer=model), num_faces=4))
    height, width = frames.shape[1:3]
    found = []
    try:
        for frame in frames:
            mm.throw_exception_if_processing_interrupted()
            rgb = np.ascontiguousarray((frame.clamp(0, 1) * 255).round().to(torch.uint8).numpy())
            faces = finder.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).face_landmarks
            faces = [np.array([[q.x * width, q.y * height] for q in face], dtype=np.float64) for face in faces]
            found.append(max(faces, key=lambda p: np.ptp(p[:, 0]) * np.ptp(p[:, 1])) if faces else None)
    finally:
        finder.close()
    return found


def _audio_features(models, wave, device, n_frames, fps):
    """Whisper features for every frame: n_frames x 50 x 384."""
    steps = []
    for start in range(0, len(wave), 30 * SAMPLE_RATE):
        mel = models["mel"](wave[start:start + 30 * SAMPLE_RATE], sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
        hidden = models["whisper"].encoder(mel.to(device, torch.float16), output_hidden_states=True).hidden_states
        steps.append(torch.stack(tuple(hidden), dim=2))                       # 1 x 1500 x 5 x 384
    steps = torch.cat(steps, dim=1)[:, :max(1, math.floor(len(wave) / SAMPLE_RATE * 50))]
    index = geo.audio_windows(n_frames, fps, steps.shape[1])
    steps = torch.cat([torch.zeros_like(steps[:, :1]).repeat(1, 4, 1, 1), steps, torch.zeros_like(steps[:, :1]).repeat(1, 16, 1, 1)], dim=1)
    windows = torch.stack([steps[0, i:i + 10] for i in index])                # n x 10 x 5 x 384
    windows = windows.reshape(n_frames, 50, windows.shape[-1])

    # MuseTalk adds a fixed sine position code to the audio before the model sees it
    pos = torch.arange(50, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, 384, 2).float() * (-math.log(10000.0) / 384))
    code = torch.zeros(50, 384)
    code[:, 0::2], code[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return windows + code.to(windows)


class LestatMuseTalk:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "The video frames: one person, face visible."}),
            "audio": ("AUDIO", {"tooltip": "The speech the mouth must follow. Clean speech works best."}),
            "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.001, "tooltip": "Frames per second of the video."}),
            "chin_margin": ("INT", {"default": 10, "min": 0, "max": 60, "tooltip": "Room under the chin, in pixels. Raise it if the chin is cut when the mouth opens."}),
            "batch_size": ("INT", {"default": 8, "min": 1, "max": 64, "tooltip": "Frames at a time. Lower it if the card runs out of memory."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "sync"
    CATEGORY = "Lestat/Lip Sync"
    DESCRIPTION = "MuseTalk 1.5: fast lip sync. Redraws the lower half of the face at 256 px; every other pixel stays the original."

    @torch.no_grad()
    def sync(self, images, audio, fps, chin_margin, batch_size):
        frames = images[..., :3].cpu().float()
        n, height, width = frames.shape[:3]

        wave = audio["waveform"][0].mean(dim=0).cpu().float()
        if int(audio["sample_rate"]) != SAMPLE_RATE:
            import torchaudio
            wave = torchaudio.functional.resample(wave, int(audio["sample_rate"]), SAMPLE_RATE)
        need = math.ceil(n / fps * SAMPLE_RATE)                               # exactly as long as the video
        wave = torch.nn.functional.pad(wave, (0, max(0, need - len(wave))))[:need].numpy()

        faces = _find_faces(frames)
        boxes = geo.smooth([None if p is None else geo.face_box(p) for p in faces])
        boxes = [None if b is None else geo.clip_box(b, height, width, chin_margin) for b in boxes]
        todo = [i for i in range(n) if boxes[i] is not None]
        if not todo:
            raise RuntimeError("MuseTalk found no face in the video. The face must be visible.")
        if len(todo) < n:
            print(f"[Lestat MuseTalk] {n - len(todo)} frames without a face were left as they are.")

        mm.unload_all_models()
        mm.soft_empty_cache()
        device = mm.get_torch_device()
        models = _load()
        unet, vae = models["unet"].to(device), models["vae"].to(device)
        models["whisper"].to(device)
        out = frames.clone()
        try:
            speech = _audio_features(models, wave, device, n, fps)
            bar = comfy.utils.ProgressBar(len(todo))
            time_zero = torch.zeros(1, dtype=torch.long, device=device)       # one step, no diffusion loop
            scale = vae.config.scaling_factor
            for start in range(0, len(todo), batch_size):
                mm.throw_exception_if_processing_interrupted()
                part = todo[start:start + batch_size]
                crops = []
                for i in part:
                    x1, y1, x2, y2 = boxes[i]
                    crops.append(cv2.resize(frames[i, y1:y2, x1:x2].numpy(), (SIZE, SIZE), interpolation=cv2.INTER_LANCZOS4).clip(0, 1))
                crops = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2)
                hidden = crops.clone()
                hidden[:, :, SIZE // 2:] = 0                                   # the half the model has to draw
                both = (torch.cat([hidden, crops]) * 2 - 1).to(device, torch.float16)
                latents = vae.encode(both).latent_dist.mode() * scale
                latents = torch.cat(latents.chunk(2), dim=1)                   # b x 8 x 32 x 32
                drawn = unet(latents, time_zero, encoder_hidden_states=speech[part].to(torch.float16)).sample
                drawn = (vae.decode(drawn / scale).sample.float() / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
                for face, i in zip(drawn, part):
                    mask = geo.mouth_mask(boxes[i], faces[i][geo.FACE_OVAL], height, width)
                    out[i] = torch.from_numpy(geo.paste(frames[i].numpy(), face, boxes[i], mask))
                bar.update(len(part))
        finally:
            for k in ("unet", "vae", "whisper"):
                models[k].to("cpu")
            mm.soft_empty_cache()
        return (out,)


NODE_CLASS_MAPPINGS = {"LestatMuseTalk": LestatMuseTalk}
NODE_DISPLAY_NAME_MAPPINGS = {"LestatMuseTalk": "Lip Sync: MuseTalk 1.5 (Lestat)"}
