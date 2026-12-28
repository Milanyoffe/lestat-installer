"""Small ComfyUI nodes for the Lestat video workflows. No packages beyond what ComfyUI brings (torch, numpy)."""
import math

import numpy as np
import torch

MODEL_FPS = 16      # Wan 2.2 14B makes 16 frames a second
FILM_FPS = 24       # the finished clip
LONGEST = 81        # frames in one clip: the length the model was trained on (5 seconds)
SHORTEST = 17
PAUSE = 0.4         # seconds she stays on screen after her last word


def frames_for(seconds):
    """Frames the model renders for this many seconds: 4n+1, never shorter than asked, never over LONGEST."""
    return min(LONGEST, max(SHORTEST, 4 * math.ceil(seconds * MODEL_FPS / 4 - 1e-6) + 1))


def film_frames(rendered):
    """Frames of the finished 24 fps clip: three times smoother (48 fps), then every second frame."""
    return (rendered - 1) * 3 // 2 + 1


def quiet_moment(wave, rate, first, last):
    """The best second to cut between `first` and `last`: the latest real pause, or the quietest moment."""
    step = max(1, round(rate * 0.02))
    size = 4 * step                                              # windows of 0.08 s, every 0.02 s
    starts = range(round(first * rate), max(round(first * rate) + 1, round(last * rate) - size), step)
    level = [float(np.sqrt(np.mean(np.square(wave[s:s + size])))) for s in starts]
    speech = float(np.sqrt(np.mean(np.square(wave)))) or 1.0
    pauses = [k for k, v in enumerate(level) if v < 0.12 * speech]
    best = pauses[-1] if pauses else int(np.argmin(level))
    return (starts[best] + size / 2) / rate


def read_voice(voice, start_voice_at, longest):
    """The part of the voice file that fits in one clip of at most `longest` seconds.
    Returns samples (2 channels), sample rate, seconds that are said, is it the last part, and the bilingual report."""
    rate = int(voice["sample_rate"])
    wave = voice["waveform"][0].float().cpu().numpy()
    wave = np.repeat(wave, 2, 0) if len(wave) == 1 else wave[:2]
    total = wave.shape[-1] / rate
    left = total - start_voice_at
    if left < 0.2:
        raise ValueError(f"The voice file is {total:.1f} seconds long, so it cannot start at second {start_voice_at:g}. Set start_voice_at to 0.\n"
                         f"קובץ הקול באורך {total:.1f} שניות, ולכן אי אפשר להתחיל אותו בשנייה {start_voice_at:g}. ‏כותבים 0 בתיבה start_voice_at.")
    wave = wave[:, round(start_voice_at * rate):]
    if left <= longest:                                          # all of it fits
        note = (f"Voice file: {total:.1f} seconds. All of it is in this clip.\nקובץ הקול: {total:.1f} שניות. הכול נכנס בקליפ הזה."
                if start_voice_at == 0 else
                f"Voice file: {total:.1f} seconds. This is the last part.\nקובץ הקול: {total:.1f} שניות. זה החלק האחרון.")
        return wave, rate, left, True, note
    says = quiet_moment(wave.mean(0), rate, max(0.0, longest - 1.6), longest - 0.1)      # stop in a pause, not inside a word
    following = math.floor((start_voice_at + says) * 100) / 100
    note = (f"Voice file: {total:.1f} seconds. This clip says seconds {start_voice_at:.2f} to {following:.2f}.\n"
            f"Next clip: start_voice_at = {following:.2f}\n"
            f"קובץ הקול: {total:.1f} שניות. הקליפ הזה אומר את השניות {start_voice_at:.2f} עד {following:.2f}.\n"
            f"בקליפ הבא כותבים בתיבה start_voice_at את המספר {following:.2f}")
    return wave, rate, following - start_voice_at, False, note


def clip_sound(wave, rate, says, clip):
    """The said part, then silence to the end of the clip."""
    sound = np.zeros((2, round(clip * rate)), np.float32)
    part = wave[:, :min(round(says * rate), sound.shape[-1])]
    sound[:, :part.shape[-1]] = part
    return as_audio(sound, rate)


def as_audio(sound, rate):
    return {"waveform": torch.from_numpy(sound)[None], "sample_rate": rate}


def silence(clip):
    return as_audio(np.zeros((2, round(clip * 44100)), np.float32), 44100)


START = ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600.0, "step": 0.01,
                   "tooltip": "0 = from the beginning. For the next clip of a long voice file, write the number from the report."})
VOICE = ("AUDIO", {"tooltip": "Her voice, only speech. Leave it out for a clip without a voice."})


class LestatClipPlan:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "seconds": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 5.0, "step": 0.25,
                                      "tooltip": "Length of the clip when there is no voice file. With a voice file, the voice sets the length."}),
                "start_voice_at": START,
            },
            "optional": {"voice": VOICE},
        }

    RETURN_TYPES = ("INT", "FLOAT", "AUDIO", "BOOLEAN", "STRING")
    RETURN_NAMES = ("render_frames", "seconds", "sound", "has_voice", "report")
    FUNCTION = "run"
    CATEGORY = "Lestat/Video"
    DESCRIPTION = ("Plans one Wan 2.2 clip. The voice file sets the length, up to 5 seconds. A longer file is cut in a pause between "
                   "words, and the report says where the next clip starts.")

    def run(self, seconds, start_voice_at, voice=None):
        if voice is None:
            n = frames_for(seconds)
            clip = film_frames(n) / FILM_FPS
            return (n, clip, silence(clip), False, f"No voice. The clip is {clip:.1f} seconds.\nבלי קול. הקליפ באורך {clip:.1f} שניות.")
        wave, rate, says, last, note = read_voice(voice, start_voice_at, film_frames(LONGEST) / FILM_FPS)
        n = frames_for(says + (PAUSE if last else 0.05))
        clip = film_frames(n) / FILM_FPS
        return (n, clip, clip_sound(wave, rate, says, clip), True, note)


class LestatVoicePlan:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "seconds": ("FLOAT", {"default": 4.0, "min": 1.0, "max": 20.0, "step": 0.25,
                                      "tooltip": "Length of the clip when there is no voice file. With a voice file, the voice sets the length."}),
                "start_voice_at": START,
                "longest": ("FLOAT", {"default": 15.0, "min": 1.0, "max": 60.0, "step": 0.5,
                                      "tooltip": "The longest clip the video model can make, in seconds. It comes from the engine that is on."}),
            },
            "optional": {"voice": VOICE},
        }

    RETURN_TYPES = ("INT", "FLOAT", "AUDIO", "BOOLEAN", "STRING")
    RETURN_NAMES = ("frames", "seconds", "sound", "has_voice", "report")
    FUNCTION = "run"
    CATEGORY = "Lestat/Video"
    DESCRIPTION = ("Plans one 24 fps clip. The voice file sets the length, up to what the video model can make. A longer file is cut in a "
                   "pause between words, and the report says where the next clip starts.")

    def run(self, seconds, start_voice_at, longest, voice=None):
        top = math.floor(longest * FILM_FPS + 1e-6)
        if voice is None:
            n = min(top, max(FILM_FPS, round(seconds * FILM_FPS)))
            clip = n / FILM_FPS
            note = f"No voice. The clip is {clip:.1f} seconds.\nבלי קול. הקליפ באורך {clip:.1f} שניות."
            if seconds > clip + 0.05:
                note += f"\nThis engine makes up to {clip:.0f} seconds.\nהמנוע הזה יוצר עד {clip:.0f} שניות."
            return (n, clip, silence(clip), False, note)
        wave, rate, says, last, note = read_voice(voice, start_voice_at, top / FILM_FPS)
        n = min(top, max(FILM_FPS, math.ceil((says + (PAUSE if last else 0.05)) * FILM_FPS - 1e-6)))
        clip = n / FILM_FPS
        return (n, clip, clip_sound(wave, rate, says, clip), True, note)


class LestatPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        text = lambda default, tip: ("STRING", {"default": default, "multiline": True, "tooltip": tip})
        return {
            "required": {
                "prompt": ("STRING", {"forceInput": True, "tooltip": "Your prompt, with {TALK} and {SOUND} in it."}),
                "talks": ("BOOLEAN", {"forceInput": True, "tooltip": "True = her lips move in the video itself."}),
                "when_quiet": text("Her lips stay softly closed.", "Goes in the place of {TALK} when her lips do not move."),
                "when_talking": text("She is talking to the camera.", "Goes in the place of {TALK} when her lips move. {LINE} is her words."),
                "sound_when_talking": text("", "Goes in the place of {SOUND} when her lips move."),
            },
            "optional": {
                "sound": ("STRING", {"forceInput": True, "tooltip": "The background sound: goes in the place of {SOUND} when she does not talk."}),
                "line": ("STRING", {"forceInput": True, "tooltip": "Her words: go in the place of {LINE}."}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "run"
    CATEGORY = "Lestat/Video"
    DESCRIPTION = "Fills {TALK}, {LINE} and {SOUND} in the prompt."

    def run(self, prompt, talks, when_quiet, when_talking, sound_when_talking, sound="", line=""):
        one = lambda s: " ".join((s or "").split())              # the boxes may hold line breaks, the sentence may not
        words = one(line)
        text = prompt.replace("{TALK}", one(when_talking if talks else when_quiet))
        if "{LINE}" in text and not words:
            raise ValueError("Write the words of your voice file in the box \"Her words\", or set the lips box back to true.\n"
                             "כותבים את המילים של קובץ הקול בתיבה Her words, או מחזירים את תיבת השפתיים ל-true.")
        heard = one(sound_when_talking) if talks else one(sound)
        return (text.replace("{LINE}", words).replace("{SOUND}", heard or "Quiet room tone."),)


class LestatFilmRate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The video's frames."}),
                "from_fps": ("FLOAT", {"default": 48.0, "min": 1.0, "max": 240.0, "step": 0.001, "tooltip": "Frame rate of these frames."}),
                "to_fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001, "tooltip": "Frame rate you want. Lower or equal."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "FLOAT")
    RETURN_NAMES = ("images", "fps")
    FUNCTION = "run"
    CATEGORY = "Lestat/Video"
    DESCRIPTION = "Lowers the frame rate by keeping the nearest frames. The clip keeps its length and speed."

    def run(self, images, from_fps, to_fps):
        if to_fps > from_fps:
            raise ValueError("to_fps must not be higher than from_fps. To raise a frame rate, use Frame Interpolate.")
        last = len(images) - 1
        keep = [min(last, round(k * from_fps / to_fps)) for k in range(math.floor(last * to_fps / from_fps + 1e-6) + 1)]
        return (images[keep], float(to_fps))


NODE_CLASS_MAPPINGS = {"LestatClipPlan": LestatClipPlan, "LestatVoicePlan": LestatVoicePlan, "LestatPrompt": LestatPrompt, "LestatFilmRate": LestatFilmRate}
NODE_DISPLAY_NAME_MAPPINGS = {"LestatClipPlan": "Lestat · Length and voice of a Wan clip", "LestatVoicePlan": "Lestat · Length and voice of the clip",
                              "LestatPrompt": "Lestat · Fill in the prompt", "LestatFilmRate": "Lestat · Film frame rate"}
