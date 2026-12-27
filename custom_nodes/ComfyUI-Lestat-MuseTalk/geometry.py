"""The parts of MuseTalk that are plain geometry: where the face is and which pixels go back into the frame.
NumPy and OpenCV only, so it can be tested without a video card (tools/test_musetalk_geometry.py)."""
import cv2
import numpy as np

# MediaPipe's 478 face points -> the 68 points MuseTalk was trained with (iBUG order).
IBUG68 = [162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389,   # jaw, ear to ear
          71, 63, 105, 66, 107, 336, 296, 334, 293, 301,                                       # eyebrows
          168, 197, 5, 4, 75, 97, 2, 326, 305,                                                 # nose
          33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,                           # eyes
          61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181, 78, 82, 13, 312, 308, 317, 14, 87]  # mouth
NOSE = 5                 # iBUG point 29: the middle of the crop MuseTalk uses
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176,
             149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


def face_box(points):
    """points: 478 x 2 in pixels -> (x1, y1, x2, y2). The nose bridge is at mid height, as MuseTalk expects."""
    p = points[IBUG68]
    x1, x2, bottom = p[:, 0].min(), p[:, 0].max(), p[:, 1].max()
    middle = points[NOSE, 1]
    return np.array([x1, middle - (bottom - middle), x2, bottom], dtype=np.float64)


def smooth(boxes):
    """Light smoothing over time (weights 1-2-1), so the crop does not shake. None = no face in that frame."""
    out = []
    for i, b in enumerate(boxes):
        if b is None:
            out.append(None)
            continue
        before = boxes[i - 1] if i > 0 and boxes[i - 1] is not None else b
        after = boxes[i + 1] if i + 1 < len(boxes) and boxes[i + 1] is not None else b
        out.append((before + 2 * b + after) / 4)
    return out


def clip_box(box, height, width, margin):
    """Whole pixels inside the frame, with some room under the chin. None if nothing usable is left."""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2 + margin)
    return (x1, y1, x2, y2) if x2 - x1 >= 16 and y2 - y1 >= 16 else None


def mouth_mask(box, oval, height, width):
    """H x W, 0..1: the lower half of the face inside its outline, with a soft edge."""
    x1, y1, x2, y2 = box
    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [np.round(oval).astype(np.int32)], 255)
    drop = max(1, int((y2 - y1) * 0.06))                    # an open mouth moves the chin down a little
    kernel = np.zeros((2 * drop + 1, 1), np.uint8)
    kernel[drop:] = 1                                       # OpenCV reads max(src[y + dy]): anchor so it grows down
    mask = cv2.dilate(mask, kernel[::-1])
    keep = np.zeros_like(mask)
    keep[(y1 + y2) // 2:y2, x1:x2] = 255
    mask = cv2.bitwise_and(mask, keep)
    k = int(0.05 * 1.5 * max(x2 - x1, y2 - y1)) // 2 * 2 + 1
    return cv2.GaussianBlur(mask, (k, k), 0).astype(np.float32) / 255.0


def paste(frame, face, box, mask):
    """frame, face: float RGB 0..1. Only the masked pixels of the frame change."""
    x1, y1, x2, y2 = box
    face = cv2.resize(face, (x2 - x1, y2 - y1), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    layer = frame.copy()
    layer[y1:y2, x1:x2] = face
    m = mask[..., None]
    return frame * (1 - m) + layer * m


def audio_windows(n_frames, fps, n_features):
    """For each frame, the index of the first of its 10 Whisper steps (50 per second), after 4 steps of padding.
    The window is 2 frames back and 2 ahead at 25 fps, exactly as in training."""
    return [min(int(i * 50.0 / fps), max(0, n_features - 1)) for i in range(n_frames)]
