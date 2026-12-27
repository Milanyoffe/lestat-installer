"""ComfyUI nodes around core.py. No packages beyond what ComfyUI brings (torch, numpy, Pillow)."""
import numpy as np
import torch

from . import core

LANDMARKS_TIP = "From ComfyUI's own Detect Face Landmarks (MediaPipe), on the same pictures."


def tensor(a):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))


def array(t):
    return t[..., :3].float().cpu().numpy()


class LestatMotionClip:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The video's frames, at their own frame rate."}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001, "tooltip": "The video's own frame rate."}),
                "seconds": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 14.0, "step": 0.1, "tooltip": "How much of the video to keep."}),
                "quality": ("INT", {"default": 736, "min": 480, "max": 736, "step": 256, "tooltip": "The short side of the render: 736 or 480. 736 only up to 5 seconds, for the card's memory."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT", "INT", "INT", "INT", "INT", "INT", "INT", "STRING")
    RETURN_NAMES = ("frames", "render_frames", "keep_frames", "short_edge", "big_width", "big_height", "final_width", "final_height", "report")
    FUNCTION = "run"
    CATEGORY = "Lestat/Motion"
    DESCRIPTION = ("Cuts a video for Viggle Remake: 24 fps, 17n+5 frames, in the shape of the render, without black bars. "
                   "A video shorter than Viggle's minimum (90 frames) goes back and forth to fill it; keep_frames says how many are real.")

    def run(self, images, fps, seconds, quality):
        have, h, w = images.shape[:3]
        real = core.pick_frames(have, fps)
        if len(real) < core.FPS:
            raise ValueError(f"Only {have / fps:.1f} seconds of video were read. Use a longer video, or an earlier start.")
        render, keep, edge = core.plan(len(real), seconds, quality)
        real = real[:render]
        order = [real[i] for i in core.back_and_forth(len(real), render)]
        bars = core.black_bars([array(images[i]) for i in sorted({real[round(k * (len(real) - 1) / 5)] for k in range(6)})])
        size = core.canvas(h - bars[0] - bars[1], w - bars[2] - bars[3], edge)
        y0, y1, x0, x1 = core.crop_box(h, w, size, bars)
        # 1.5 times the render is plenty for the keyframe, and keeps a 4K video from filling the pod's memory
        big = min(y1 - y0, x1 - x0) > 1.55 * edge
        oh, ow = (round(size[1] * 1.5), round(size[0] * 1.5)) if big else (y1 - y0, x1 - x0)
        out = torch.empty((render, oh, ow, 3), dtype=torch.float32)
        for i, j in enumerate(order):
            f = images[j, y0:y1, x0:x1, :3].float()
            if big:
                f = torch.nn.functional.interpolate(f.movedim(-1, 0)[None], size=(oh, ow), mode="bicubic", antialias=True)[0].movedim(0, -1).clamp(0, 1)
            out[i] = f
        note = [f"Video: {w}x{h}, {fps:.4g} fps. Render: {size[0]}x{size[1]}. Finished clip: {keep / core.FPS:.1f} seconds."]
        if any(bars):
            note.append("The black bars were cut off.")
        if edge == 480 and quality >= 600:
            note.append("! Over 5 seconds, so it renders at 480. For a better face: 5 seconds.\n! יותר מ-5 שניות, ולכן היצירה ב-480. לפנים טובות יותר: 5 שניות.")
        up = size[1] > size[0]
        return (out, render, keep, edge, *((1104, 1920, 1080, 1920) if up else (1920, 1104, 1920, 1080)), "\n".join(note))


class LestatSound:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "keep_frames": ("INT", {"default": 120, "min": 1, "max": 4096, "forceInput": True}),
                "keep_sound": ("BOOLEAN", {"default": True, "tooltip": "true: the video's own sound. false: silence."}),
            },
            "optional": {"audio": ("AUDIO", {"tooltip": "The video's sound. A silent video is fine."})},
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("sound",)
    FUNCTION = "run"
    CATEGORY = "Lestat/Motion"
    DESCRIPTION = "The video's sound, exactly as long as the finished clip. Silence when it has none."

    def run(self, keep_frames, keep_sound, audio=None):
        rate = int(audio["sample_rate"]) if audio else 44100
        want = round(keep_frames / core.FPS * rate)
        out = torch.zeros((1, 2, want), dtype=torch.float32)
        if audio and keep_sound:
            wave = audio["waveform"][:1, :2, :want].float().cpu()
            out[:, :, :wave.shape[-1]] = wave                   # one channel fills both sides
        return ({"waveform": out, "sample_rate": rate},)


class LestatHerPhoto:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"photo": ("IMAGE",), "face_landmarks": ("FACE_LANDMARKS", {"tooltip": LANDMARKS_TIP})},
            "optional": {"note": ("STRING", {"forceInput": True})},
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("person", "head", "report")
    FUNCTION = "run"
    CATEGORY = "Lestat/Motion"
    DESCRIPTION = "Her photo at the two sizes the painter needs: the whole person small, and a close-up of her head."

    def run(self, photo, face_landmarks, note=""):
        img = array(photo[0])
        h, w = img.shape[:2]
        faces = face_landmarks["frames"][0] if face_landmarks["frames"] else []
        lines = [note] if note else []
        if faces:
            sets, xy = face_landmarks["connection_sets"], faces[0]["landmarks_xy"]
            y0, y1, x0, x1 = core.head_box(h, w, xy, sets)
            head = img[y0:y1, x0:x1]
            tall = float(np.ptp(xy[core.points(sets, "face_oval")][:, 1]))
            lines.append(f"Her photo: {w}x{h}, the face is {tall:.0f} pixels high.")
            if tall < 180:
                lines.append("! The face in her photo is small. Use a closer or a larger photo.\n! הפנים בתמונה שלה קטנות. עדיף תמונה קרובה או גדולה יותר.")
            if tall > 0.3 * h:
                lines.append("! Her photo is a close-up. Her clothes and body need a photo that shows them, or set the switch Her clothes + body to false."
                             "\n! זאת תמונת תקריב. כדי לקחת ממנה גוף ובגדים צריך תמונה שרואים בה אותם, או להעביר את המתג Her clothes + body ל-false.")
        else:
            head = img
            lines.append("! No face was found in her photo. Use a photo with a clear face.\n! לא נמצאו פנים בתמונה שלה. צריך תמונה עם פנים ברורות.")
        # the author of the body LoRA measured about 0.59 megapixels as the best size for the person
        return (tensor(core.fit(img, megapixels=0.59))[None], tensor(core.fit(head, megapixels=1.0))[None], "\n".join(lines))


class LestatKeyframes:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("IMAGE",),
                "face_landmarks": ("FACE_LANDMARKS", {"tooltip": LANDMARKS_TIP}),
                "keep_frames": ("INT", {"default": 124, "min": 1, "max": 4096, "tooltip": "Only these frames can be chosen."}),
                "first": ("INT", {"default": -1, "min": -1, "max": 4096, "tooltip": "-1 = the best one. Or a number from the contact sheet."}),
                "second": ("INT", {"default": -1, "min": -1, "max": 4096, "tooltip": "-1 = the best one far from the first, from the other side of the face if there is one."}),
            },
            "optional": {"note": ("STRING", {"forceInput": True})},
        }

    RETURN_TYPES = ("INT", "INT", "FLOAT", "FLOAT", "IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("frame_1", "frame_2", "seconds_1", "seconds_2", "picture_1", "picture_2", "contact_sheet", "report")
    FUNCTION = "run"
    CATEGORY = "Lestat/Motion"
    DESCRIPTION = "Chooses the frame to paint: the biggest, sharpest face, towards the camera, whole, eyes open, no text over it, away from cuts."

    def run(self, frames, face_landmarks, keep_frames, first, second, note=""):
        n = min(keep_frames, frames.shape[0])
        sets, faces = face_landmarks["connection_sets"], face_landmarks["frames"]
        marks, greys = [], []
        for i in range(n):
            f = array(frames[i])
            greys.append(core.small_grey(f))
            marks.append(core.face_marks(f, faces[i][0], sets) if i < len(faces) and faces[i] else None)
        shots = core.cuts(greys)
        a, b, _ = core.choose(marks, shots, n, first, second)
        shown = sorted({round(k * (n - 1) / 11) for k in range(12)} | {a})
        lines, m = [note] if note else [], marks[a]
        lines.append(f"Keyframe: frame {a} ({a / core.FPS:.1f} s), {'chosen for you' if first < 0 else 'your choice'}" + (f", the face is {m['size']:.0f} pixels high." if m else "."))
        texts = sum(core.captioned(x) for x in marks)
        if not any(marks):
            lines.append("! No face was found in the video. Choose the keyframe by its number.\n! לא נמצאו פנים בסרטון. בוחרים פריים לפי המספר שלו.")
        elif m and m["size"] < 0.1 * frames.shape[1]:
            lines.append("! The face is small in this video. A closer shot keeps her face much better.\n! הפנים קטנות בסרטון. שוט קרוב יותר ישמור הרבה יותר טוב על הפנים.")
        if texts:
            lines.append(f"! There is text over the face in {texts} of {n} frames. It confuses the model: use a video without captions.\n! יש כתוביות על הפנים בסרטון. זה מבלבל את המודל: עדיף סרטון בלי כתוביות.")
        if shots:
            lines.append(f"! The picture cuts at {', '.join(f'{x / core.FPS:.1f}' for x in shots[:5])} seconds. Use one continuous shot: choose a start and a length inside it.\n! יש חיתוך בסרטון. צריך שוט אחד רציף: קובעים התחלה ואורך שנשארים בתוכו.")
        size = core.SCENE if frames.shape[1] >= frames.shape[2] else core.SCENE[::-1]
        picture = lambda i: tensor(core.fit(array(frames[i]), size))[None]
        return (a, b, a / core.FPS, b / core.FPS, picture(a), picture(b),
                tensor(core.sheet([array(frames[i]) for i in shown], shown, (a,)))[None], "\n".join(lines))


class LestatHideFace:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("IMAGE",),
                "face_landmarks": ("FACE_LANDMARKS", {"tooltip": LANDMARKS_TIP}),
                "area": (["eyes and nose", "whole face"], {"tooltip": "What to blur. The mouth can stay sharp either way, for the lip sync."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.3, "max": 2.0, "step": 0.1, "tooltip": "How strong the blur is, relative to the size of the face."}),
                "keep_mouth": ("BOOLEAN", {"default": True, "tooltip": "true: the mouth stays sharp, so the lips can follow the video."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("frames", "preview", "report")
    FUNCTION = "run"
    CATEGORY = "Lestat/Motion"
    DESCRIPTION = "Blurs the eyes and nose of the person in the video, so the model cannot copy that face. The mouth stays."

    def run(self, frames, face_landmarks, area, strength, keep_mouth):
        sets = face_landmarks["connection_sets"]
        out, done = frames[..., :3].float().cpu().clone(), 0
        for i, xy in enumerate(core.track(face_landmarks["frames"])[:len(out)]):
            got = None if xy is None else core.hide(out[i].numpy(), xy, sets, area, strength, keep_mouth)
            if got:
                (y0, y1, x0, x1), new = got
                out[i, y0:y1, x0:x1] = tensor(new)
                done += 1
        shown = sorted({round(k * (len(out) - 1) / 5) for k in range(6)})
        return (out, tensor(core.sheet([out[i].numpy() for i in shown], shown))[None],
                f"The old face is hidden in {done} of {len(out)} frames." if done else "No face was found, so nothing was hidden.")


class LestatStop:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("VIDEO",)
    FUNCTION = "run"
    CATEGORY = "Lestat/Motion"
    DESCRIPTION = "Stands in for the video when only the keyframe is wanted. The run ends quietly, with nothing saved."

    def run(self):
        from comfy_execution.graph_utils import ExecutionBlocker
        return (ExecutionBlocker(None),)


NODE_CLASS_MAPPINGS = {"LestatMotionClip": LestatMotionClip, "LestatSound": LestatSound, "LestatHerPhoto": LestatHerPhoto, "LestatKeyframes": LestatKeyframes,
                       "LestatHideFace": LestatHideFace, "LestatStop": LestatStop}
NODE_DISPLAY_NAME_MAPPINGS = {"LestatMotionClip": "Lestat · Cut the video for Viggle", "LestatSound": "Lestat · Sound of the clip", "LestatHerPhoto": "Lestat · Prepare her photo",
                              "LestatKeyframes": "Lestat · Choose the keyframe", "LestatHideFace": "Lestat · Hide the old face",
                              "LestatStop": "Lestat · No video, only the keyframe"}
