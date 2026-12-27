"""Video reading, preprocessing and prediction. Matches the EchoNet training notebooks."""
from pathlib import Path

import cv2
import numpy as np
import torch

from networks import CardioMambaV2, build_r3d18

MODEL_DIR = Path(__file__).parent / "models"

# Settings copied from the notebook
IMG_SIZE = 112
CACHE_FRAMES = 128                       # the model only ever sees the first 128 frames
NUM_FRAMES, PERIOD = 64, 2               # every 2nd frame
CLIP_STARTS = (0, 1)                     # "multi-clip" evaluation for 64-frame clips
PIXEL_MEAN, PIXEL_STD = 33.36, 50.67     # training-set statistics, 0-255 scale


def read_video(path, max_frames=1000):
    """Return colour frames as uint8 (N, H, W, 3), in OpenCV's BGR order."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    cap.release()
    if not frames:
        raise ValueError("This file could not be read as a video.")
    return np.stack(frames)


def to_gray(video):
    """Greyscale 112x112 frames. Non-square videos are centre-cropped first."""
    h, w = video.shape[1:3]
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2
    out = []
    for frame in video[:, y:y + s, x:x + s]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if s != IMG_SIZE:
            gray = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        out.append(gray)
    return np.stack(out)


def make_clip(gray, start):
    """One normalised clip, (1, 64, 112, 112). Short videos repeat their last frame."""
    n = min(len(gray), CACHE_FRAMES)
    span = (NUM_FRAMES - 1) * PERIOD + 1
    start = min(start, max(0, n - span))
    idx = np.minimum(start + PERIOD * np.arange(NUM_FRAMES), n - 1)
    clip = (gray[idx].astype(np.float32) - PIXEL_MEAN) / PIXEL_STD
    return torch.from_numpy(clip)[None]


# checkpoint file -> (name shown in the app, function that builds the network)
KNOWN_MODELS = {
    "cardiomamba_v2_T64_P2_best.pt": ("CardioMamba v2 (64 frames)", CardioMambaV2),
    "r3d18_T64_P2_best.pt": ("R3D-18 (64 frames)", build_r3d18),
    "r3d18_T64_P2_last.pt": ("R3D-18 (64 frames)", build_r3d18),  # unfinished run, used only without the best file
}


class EFModel:
    def __init__(self, path, name, build):
        self.name = name
        self.key = path.name.rsplit("_", 1)[0]  # column in test_reference.csv
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.final = path.name.endswith("_best.pt")
        self.error_note = "On test videos the average error was about 4 points"
        if not self.final:
            history = checkpoint["history"]
            self.name = f"{name}, unfinished: epoch {checkpoint['epoch']}"
            self.error_note = (f"On validation videos the average error of this unfinished model was "
                               f"{history[-1]['val_mae']:.1f} points")
        self.net = build()
        self.net.load_state_dict(checkpoint["model_state"])
        self.net.to(self.device).eval()

    @torch.no_grad()
    def predict(self, gray):
        """EF in percent, averaged over the clips."""
        clips = torch.stack([make_clip(gray, s) for s in CLIP_STARTS]).to(self.device)
        return float(self.net(clips)[:, 0].float().mean())


def load_models(folder=MODEL_DIR):
    models = []
    for path in sorted(Path(folder).glob("*.pt")):
        if path.name.endswith("_last.pt") and path.with_name(path.name.replace("_last", "_best")).exists():
            print(f"Skipped {path.name}: using the finished model instead.")
        elif path.name in KNOWN_MODELS:
            models.append(EFModel(path, *KNOWN_MODELS[path.name]))
        else:
            print(f"Skipped {path.name}: the app does not have this model's code yet.")
    return models
