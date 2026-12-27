"""The arithmetic behind the nodes: numpy and Pillow only, so it can be tested without ComfyUI or a graphics card.

Frames are float arrays (height, width, 3), 0-1. A face is ComfyUI's own MediaPipe face: a dict with "landmarks_xy"
(points in pixels), "bbox_xyxy" and "blendshapes". "sets" are its named parts, each a set of point pairs.
"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FPS = 24


# ---------------------------------------------------------------- 1. the clip

def pick_frames(have, fps, start=0):
    """Which source frames to show at 24 fps, for a video of `have` frames at `fps`."""
    out, k = [], 0
    while True:
        i = start + int(k * fps / FPS + 1e-6)
        if i >= have:
            return out
        out.append(i)
        k += 1


def plan(have, seconds, edge):
    """(frames to render, frames to keep, short edge). Viggle renders 17n+5 frames, 90 to 345.

    Over 5 seconds the picture is 480: at 736 the render needs about 39 GB for 5 seconds and 43 for 6."""
    edge = 736 if edge >= 600 and seconds <= 5 else 480
    keep = max(1, min(have, round(seconds * FPS), 345))
    render = 17 * math.ceil((max(keep, 90) - 5) / 17) + 5
    return min(render, 345), keep, edge


def back_and_forth(n, want):
    """0..n-1, then back, then forth again: a short clip goes on moving instead of freezing."""
    if n == 1:
        return [0] * want
    ring = list(range(n)) + list(range(n - 2, 0, -1))
    return [ring[i % len(ring)] for i in range(want)]


def canvas(h, w, edge):
    """Viggle's canvas (width, height): 1280x736 or 832x480, upright for an upright video."""
    long = edge * 16 // 9 // 32 * 32
    return (long, edge) if w >= h else (edge, long)


def black_bars(samples):
    """(top, bottom, left, right) rows and columns of pure black at the edges, in every sample."""
    top = np.max(np.stack([s.max(axis=2) for s in samples]), axis=0)
    h, w = top.shape
    rows, cols = top.max(axis=1) > 0.055, top.max(axis=0) > 0.055
    if not rows.any():
        return 0, 0, 0, 0
    t, b = int(np.argmax(rows)), int(np.argmax(rows[::-1]))
    l, r = int(np.argmax(cols)), int(np.argmax(cols[::-1]))
    # a line or two of darkness is not a bar, and a bar never takes most of the picture
    t, b = (x if h * 0.01 < x < h * 0.4 else 0 for x in (t, b))
    l, r = (x if w * 0.01 < x < w * 0.4 else 0 for x in (l, r))
    return t, b, l, r


def crop_box(h, w, size, bars=(0, 0, 0, 0)):
    """(y0, y1, x0, x1): the largest centred box with the canvas's shape, inside the bars."""
    t, b, l, r = bars
    ih, iw = h - t - b, w - l - r
    s = min(iw / size[0], ih / size[1])
    cw, ch = min(iw, round(size[0] * s)), min(ih, round(size[1] * s))
    y, x = t + (ih - ch) // 2, l + (iw - cw) // 2
    return y, y + ch, x, x + cw


# ---------------------------------------------------------------- 2. the face

def points(sets, *names):
    return sorted({i for n in names for pair in sets.get(n, ()) for i in pair})


def hull(p):
    """Convex outline of a set of points (monotone chain)."""
    p = sorted(map(tuple, np.asarray(p, float)))
    if len(p) < 3:
        return np.array(p)

    def half(seq):
        out = []
        for q in seq:
            while len(out) > 1 and (out[-1][0] - out[-2][0]) * (q[1] - out[-2][1]) - (out[-1][1] - out[-2][1]) * (q[0] - out[-2][0]) <= 0:
                out.pop()
            out.append(q)
        return out[:-1]
    return np.array(half(p) + half(p[::-1]))


def grow(poly, by):
    """Push an outline away from its centre by `by` pixels."""
    c = poly.mean(axis=0)
    d = poly - c
    r = np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
    return c + d * (r + by) / r


def track(frames, gap=12):
    """One face a frame, or None. Holes of up to `gap` frames are filled from both sides; the outline is steadied."""
    out = [f[0]["landmarks_xy"].astype(np.float64) if f else None for f in frames]
    seen = [i for i, f in enumerate(out) if f is not None]
    for a, b in zip(seen, seen[1:]):
        if 1 < b - a <= gap + 1:
            for i in range(a + 1, b):
                t = (i - a) / (b - a)
                out[i] = out[a] * (1 - t) + out[b] * t
    steady = list(out)
    for i in range(1, len(out) - 1):
        if out[i] is not None and out[i - 1] is not None and out[i + 1] is not None:
            steady[i] = 0.25 * out[i - 1] + 0.5 * out[i] + 0.25 * out[i + 1]
    return steady


def hide_box(xy, sets, h, w, area, keep_mouth):
    """The outlines to blur and to leave sharp, the face's width, and the box of pixels that changes."""
    oval = xy[points(sets, "face_oval")]
    face_w = float(np.ptp(oval[:, 0]) * 0.5 + np.ptp(oval[:, 1]) * 0.36)        # steady when the head turns
    if area == "eyes and nose":
        cover = grow(hull(xy[points(sets, "left_eye", "right_eye", "left_eyebrow", "right_eyebrow", "nose")]), face_w * 0.07)
    else:
        cover = grow(hull(oval), face_w * 0.02)
    mouth = grow(hull(xy[points(sets, "lips")]), face_w * 0.06) if keep_mouth else None
    pad = face_w * 0.35 + 4
    x0, y0 = np.floor(cover.min(axis=0) - pad).astype(int)
    x1, y1 = np.ceil(cover.max(axis=0) + pad).astype(int)
    return cover, mouth, face_w, (max(0, y0), min(h, y1), max(0, x0), min(w, x1))


def hide(frame, xy, sets, area="eyes and nose", strength=1.0, keep_mouth=True):
    """(box, new pixels) with the old eyes and nose blurred away, or None when the face is outside the picture."""
    h, w = frame.shape[:2]
    cover, mouth, face_w, (y0, y1, x0, x1) = hide_box(xy, sets, h, w, area, keep_mouth)
    if y1 - y0 < 4 or x1 - x0 < 4 or face_w < 6:
        return None
    part = np.clip(np.asarray(frame[y0:y1, x0:x1], np.float32), 0, 1)
    pic = Image.fromarray((part * 255 + 0.5).astype(np.uint8))
    soft = pic.filter(ImageFilter.GaussianBlur(face_w * 0.11 * strength))

    def drawn(poly, feather):
        m = Image.new("L", pic.size, 0)
        ImageDraw.Draw(m).polygon([(float(px - x0), float(py - y0)) for px, py in poly], fill=255)
        return np.asarray(m.filter(ImageFilter.GaussianBlur(feather)), np.float32) / 255
    mask = drawn(cover, face_w * 0.035)
    if mouth is not None:
        mask = mask * (1 - drawn(mouth, face_w * 0.025))
    mask = mask[..., None]
    return (y0, y1, x0, x1), part * (1 - mask) + np.asarray(soft, np.float32) / 255 * mask


# ---------------------------------------------------------------- her photo, and pictures at the size the painter wants

SCENE = (1088, 1888)            # about 2 megapixels in the shape of the render; both sides are multiples of 32


def fit(img, size=None, megapixels=None, step=32):
    """Crop the centre to the target's shape (never stretch), then resize. Target: a (width, height), or an area."""
    h, w = img.shape[:2]
    if size is None:
        k = math.sqrt(megapixels * 1e6 / (w * h))
        size = tuple(max(step, round(v * k / step) * step) for v in (w, h))
    y0, y1, x0, x1 = crop_box(h, w, size)
    pic = Image.fromarray((np.clip(np.asarray(img[y0:y1, x0:x1], np.float32), 0, 1) * 255 + 0.5).astype(np.uint8))
    return np.asarray(pic.resize(size, Image.LANCZOS), np.float32) / 255


def head_box(h, w, xy, sets):
    """(y0, y1, x0, x1) around the whole head with its hair, inside the picture."""
    oval = xy[points(sets, "face_oval")]
    top, face = float(oval[:, 1].min()), float(np.ptp(oval[:, 1]))
    cx = float(oval[:, 0].min() + oval[:, 0].max()) / 2
    box = top - 0.6 * face, top + 2.0 * face, cx - 1.3 * face, cx + 1.3 * face
    y0, y1, x0, x1 = (int(round(v)) for v in box)
    return max(0, y0), min(h, y1), max(0, x0), min(w, x1)


# ---------------------------------------------------------------- 3. the keyframes

def small_grey(frame, side=64):
    pic = Image.fromarray((np.clip(np.asarray(frame, np.float32), 0, 1) * 255).astype(np.uint8)).convert("L")
    return np.asarray(pic.resize((side, side), Image.BOX), np.float32) / 255


def cuts(greys):
    """Frames where a new shot begins."""
    d = np.array([0.0] + [float(np.abs(a - b).mean()) for a, b in zip(greys, greys[1:])])
    usual = float(np.median(d[1:])) if len(d) > 1 else 0
    return [i for i in range(1, len(d)) if d[i] > max(0.1, 8 * usual)]


def face_marks(frame, face, sets):
    """What makes a frame a good keyframe: a big, sharp, frontal, whole face with open eyes."""
    h, w = frame.shape[:2]
    xy = face["landmarks_xy"]
    oval = xy[points(sets, "face_oval")]
    x0, y0 = oval.min(axis=0)
    x1, y1 = oval.max(axis=0)
    size = float(y1 - y0)
    inside = max(0.0, (min(x1, w) - max(x0, 0)) * (min(y1, h) - max(y0, 0)) / max((x1 - x0) * (y1 - y0), 1e-6))
    left, right = xy[points(sets, "left_eye")].mean(axis=0), xy[points(sets, "right_eye")].mean(axis=0)
    line = right - left
    t = float(np.dot(xy[points(sets, "nose")].mean(axis=0) - left, line) / max(float(np.dot(line, line)), 1e-6))
    front = max(0.0, 1 - 2 * abs(t - 0.5))                  # 1: the nose is halfway between the eyes
    a, b, c, d = (int(max(0, v)) for v in (y0, y1, x0, x1))
    crop = np.clip(np.asarray(frame[a:max(b, a + 2), c:max(d, c + 2)], np.float32), 0, 1)
    pic = Image.fromarray((crop * 255).astype(np.uint8)).convert("L")
    if pic.height > 320:
        pic = pic.resize((max(8, round(pic.width * 320 / pic.height)), 320), Image.BOX)
    # a caption over the face: pure white right beside pure black. Eyes and teeth hold very little of it.
    near = [np.asarray(pic.filter(f(5)), np.float32) for f in (ImageFilter.MaxFilter, ImageFilter.MinFilter)]
    text = float(((near[0] > 228) & (near[1] < 45)).mean())
    grey = np.asarray(pic.resize((160, 160), Image.BILINEAR), np.float32) / 255
    lap = 4 * grey[1:-1, 1:-1] - grey[:-2, 1:-1] - grey[2:, 1:-1] - grey[1:-1, :-2] - grey[1:-1, 2:]
    # the usual detail of an 8x8 grid, so that a caption does not pass for a sharp face
    sharp = float(np.percentile(lap[:152, :152].reshape(8, 19, 8, 19).std(axis=(1, 3)), 60))
    shapes = face.get("blendshapes") or {}
    blink = max(float(shapes.get("eyeBlinkLeft", 0)), float(shapes.get("eyeBlinkRight", 0)))
    return {"size": size, "inside": inside, "front": front, "sharp": sharp, "text": text, "blink": min(1.0, blink),
            "jaw": min(1.0, float(shapes.get("jawOpen", 0))), "side": t - 0.5}


def captioned(m):
    return bool(m) and m["text"] > 0.03


def scores(marks):
    """0-1 for every frame, None where there is no face."""
    have = [m for m in marks if m]
    if not have:
        return [None] * len(marks)
    big, sharp = max(m["size"] for m in have), max(m["sharp"] for m in have) or 1
    return [None if not m else (m["size"] / big) * m["front"] ** 1.5 * (m["sharp"] / sharp) ** 0.5 * m["inside"] ** 2
            * (1 - 0.7 * m["blink"]) * (1 - 0.3 * m["jaw"]) * (0.25 if captioned(m) else 1) for m in marks]


def choose(marks, shot_starts, keep, first=-1, second=-1):
    """Two keyframes. -1 = choose: at least 3 frames from a cut and from the ends, the second far from the first
    and, when there is one, from the other side of the face."""
    s = scores(marks)
    edges = [0, *shot_starts, keep]
    near = lambda i: min(abs(i - e) for e in edges)
    ok = [i for i in range(min(keep, len(s))) if s[i] is not None]
    calm = [i for i in ok if near(i) >= 3] or ok
    if first < 0:
        first = max(calm, key=lambda i: s[i]) if calm else keep // 3
    first = max(0, min(first, keep - 1))
    if second < 0:
        far = []
        for apart in (72, max(12, keep // 3)):              # three seconds apart when the clip allows it
            far = far or [i for i in calm if abs(i - first) >= apart]
        side = lambda i: marks[i]["side"] - (marks[first]["side"] if marks[first] else 0)
        second = max(far, key=lambda i: s[i] * (0.4 + min(1.0, 3 * abs(side(i))))) if far else (first + keep // 2) % keep
    second = max(0, min(second, keep - 1))
    if second == first:
        second = min(first + 1, keep - 1) if first < keep - 1 else first - 1
    return first, second, s


def sheet(frames, numbers, chosen=(), columns=6, height=300):
    """A contact sheet with frame numbers; the chosen frames get a green border."""
    pics = []
    try:
        font = ImageFont.load_default(26)
    except TypeError:
        font = ImageFont.load_default()
    for f, n in zip(frames, numbers):
        pic = Image.fromarray((np.clip(np.asarray(f, np.float32), 0, 1) * 255 + 0.5).astype(np.uint8))
        pic = pic.resize((max(1, round(pic.width * height / pic.height)), height), Image.LANCZOS)
        d = ImageDraw.Draw(pic)
        if n in chosen:
            d.rectangle([0, 0, pic.width - 1, pic.height - 1], outline=(60, 220, 120), width=8)
        d.rectangle([8, height - 44, 8 + 18 * len(str(n)) + 12, height - 8], fill=(20, 18, 28))
        d.text((14, height - 42), str(n), font=font, fill=(255, 255, 255))
        pics.append(pic)
    wide = max(p.width for p in pics)
    rows = math.ceil(len(pics) / columns)
    out = Image.new("RGB", (wide * min(columns, len(pics)) + 6 * (min(columns, len(pics)) - 1), rows * height + 6 * (rows - 1)), (24, 22, 32))
    for i, p in enumerate(pics):
        out.paste(p, ((i % columns) * (wide + 6), (i // columns) * (height + 6)))
    return np.asarray(out, np.float32) / 255
