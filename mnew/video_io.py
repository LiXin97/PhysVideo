"""Frame reading for m-new (EXP-074). Pure OpenCV decode; no model, no srm import."""
import cv2
import numpy as np


def read_video(path):
    """-> (frames_bgr list[uint8 HxWx3], fps float). Frame i is time i/fps."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        raise IOError(f"no frames decoded: {path}")
    return frames, fps


def to_gray(frame_bgr):
    """Rec.601 luma, float32 in [0, 255]."""
    b, g, r = frame_bgr[..., 0].astype(np.float32), frame_bgr[..., 1].astype(np.float32), frame_bgr[..., 2].astype(np.float32)
    return 0.114 * b + 0.587 * g + 0.299 * r
