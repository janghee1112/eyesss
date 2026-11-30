"""Face crops and per-session tracking for the glasses-wearing classifier."""
from dataclasses import dataclass

import numpy as np
from PIL import Image

CONFIRM_FRAMES = 3
MAX_SAMPLE_GAP = .5


def upper_face_pixels(image, face):
    if face is None:
        return None
    x, y, w, h = face
    width, height = image.size
    if w * width < 45 or h * height < 45:
        return None
    bounds = (max(0, round((x - .07 * w) * width)),
              max(0, round((y + .10 * h) * height)),
              min(width, round((x + 1.07 * w) * width)),
              min(height, round((y + .72 * h) * height)))
    return np.asarray(image.crop(bounds).resize((160, 112), Image.Resampling.BILINEAR))


@dataclass
class GlassesTrack:
    wearing: bool | None = None
    candidate: bool | None = None
    confirmations: int = 0
    last_sample_at: float | None = None

    def observe(self, wearing, captured_at):
        if self.last_sample_at is not None and not 0 < captured_at - self.last_sample_at <= MAX_SAMPLE_GAP:
            self.wearing = self.candidate = None
            self.confirmations = 0
        self.last_sample_at = captured_at
        if wearing is None or wearing == self.wearing:
            self.candidate = None
            self.confirmations = 0
            return False
        if wearing != self.candidate:
            self.candidate = wearing
            self.confirmations = 0
        self.confirmations += 1
        if self.confirmations < CONFIRM_FRAMES:
            return False
        changed = self.wearing is not None
        self.wearing = wearing
        self.candidate = None
        self.confirmations = 0
        return changed
