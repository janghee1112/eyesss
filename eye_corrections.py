"""Corrections verified with the masked-face and glasses recordings."""
from collections import deque
from dataclasses import dataclass, field

import numpy as np


GLASSES_WINK_MIN_APERTURE = .05
GLASSES_WINK_MAX_APERTURE_RATIO = .65
GLARE_COVERAGE_LIMIT = .08682101513802316
_grid_x, _grid_y = np.meshgrid(np.linspace(-1, 1, 49), np.linspace(-1, 1, 31))
_inside = _grid_x ** 2 + _grid_y ** 2 <= 1
GLARE_X = .23 * _grid_x[_inside]
GLARE_Y = .135 * _grid_y[_inside]


def glasses_contours_show_wink(apertures):
    if apertures is None:
        return False
    narrow, wide = sorted(apertures)
    return wide >= GLASSES_WINK_MIN_APERTURE and narrow <= GLASSES_WINK_MAX_APERTURE_RATIO * wide


def glasses_closure_is_uncertain(left, right):
    weaker, stronger = sorted((left, right))
    return .35 <= weaker < .5 and stronger >= .9


def face_overlap(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right = min(a[0] + a[2], b[0] + b[2])
    bottom = min(a[1] + a[3], b[1] + b[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    union = a[2] * a[3] + b[2] * b[3] - intersection
    return intersection / union if union > 0 else 0


def detection_box(hit):
    x, y, right, bottom = hit["box"]
    return (x, y, right - x, bottom - y)


def mask_face_candidates(faces, detections):
    result = []
    for hit in detections:
        if hit["label"] != "mask":
            continue
        box = detection_box(hit)
        if any(face_overlap(box, face) >= .30 for face in faces):
            x, y, right, bottom = np.clip(hit["box"], 0, 1)
            if x < right and y < bottom:
                result.append((x, y, right - x, bottom - y))
    return result


def eyes_inside(points, box):
    if points is None:
        return False
    local = (np.asarray(points).reshape(2, 2) - box[:2]) / box[2:]
    separation = local[1, 0] - local[0, 0]
    return (np.all((.08 < local[:, 0]) & (local[:, 0] < .92))
            and np.all((.18 < local[:, 1]) & (local[:, 1] < .66))
            and .28 <= separation <= .66 and abs(local[1, 1] - local[0, 1]) < .17)


@dataclass
class MaskTrack:
    last_box: tuple | None = None
    last_mask_at: float = 0
    eye_box: tuple | None = None
    last_eyes_at: float = 0
    centers: deque = field(default_factory=lambda: deque(maxlen=5))

    def select_face(self, faces, detections, captured_at):
        matched = mask_face_candidates(faces, detections)
        if len(matched) == 1:
            self.last_box, self.last_mask_at = matched[0], captured_at
            return self.last_box
        # Retain the search region for a brief missed mask observation only
        # while the current frame confirms the same face.
        if not matched and self.last_box is not None and 0 <= captured_at - self.last_mask_at < .16:
            same_face = sum(face_overlap(self.last_box, face) >= .30 for face in faces) == 1
            removed = any(hit["label"] == "no_mask" and face_overlap(self.last_box, detection_box(hit)) >= .30
                          for hit in detections)
            if same_face and not removed:
                return self.last_box
        self.last_box = None
        self.reset_centers()
        return None

    def reset_centers(self):
        self.eye_box = None
        self.centers.clear()

    def stabilize(self, points, box, captured_at):
        if (self.eye_box is not None and (not 0 <= captured_at - self.last_eyes_at <= .21
                                         or face_overlap(self.eye_box, box) < .65)):
            self.reset_centers()
        local = (points - box[:2]) / box[2:]
        self.centers.append(local)
        self.eye_box, self.last_eyes_at = box, captured_at
        smoothed = .25 * local + .75 * np.median(np.stack(self.centers), axis=0)
        return smoothed * box[2:] + box[:2]


def masked_centers(geometry, original, box, size, track, captured_at):
    """Return corrected centers and the original eye span for nearby crops."""
    if geometry is None or not eyes_inside(geometry[:, :2], box):
        track.reset_centers()
        return original if eyes_inside(original, box) else None, None
    points = geometry[:, :2].copy()
    span = np.linalg.norm((points[1] - points[0]) * size)
    if span < 60:
        stable = track.stabilize(points, box, captured_at)
        if eyes_inside(stable, box):
            return tuple(stable.ravel()), span
        return tuple(points.ravel()), None

    track.reset_centers()
    width_px = geometry[:, 2] * size[0]
    if (width_px <= 0).any():
        return tuple(points.ravel()), None
    relative_height = geometry[:, 3] * size[1] / width_px
    narrow = np.clip((.25 - relative_height) / .15, 0, 1)
    lowered = points.copy()
    lowered[:, 1] += .30 * (geometry[:, 4] - points[:, 1]) + .015 * span * narrow / size[1]
    return tuple((lowered if eyes_inside(lowered, box) else points).ravel()), None


def glare_coverage(image, coords):
    points = np.asarray(coords).reshape(2, 2) * image.size
    dx, dy = points[1] - points[0]
    if not np.isfinite(points).all() or np.hypot(dx, dy) < 20:
        return None
    offsets = np.stack((GLARE_X * dx - GLARE_Y * dy, GLARE_X * dy + GLARE_Y * dx), axis=1)
    xy = np.rint(points[:, None] + offsets).astype(int)
    x, y = xy[:, :, 0], xy[:, :, 1]
    if ((x < 0) | (x >= image.width) | (y < 0) | (y >= image.height)).any():
        return None
    rgb = np.asarray(image)[y, x]
    luminance = .299 * rgb[..., 0] + .587 * rgb[..., 1] + .114 * rgb[..., 2]
    return float((luminance >= 225).mean(axis=1).max())
