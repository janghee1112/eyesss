"""Locate two visible eyes inside a single coarse face proposal by template matching."""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter
from scipy.signal import fftconvolve


TEMPLATES = Path(__file__).resolve().parent / "models/upper_eye_templates.npz"
# Canonical template pixels per interocular distance. The eye is closer to the
# bottom of each window to keep the covered nose and mouth out of the match.
EYE_DISTANCE = 32
EYE_SIZE, EYE_ORIGIN = (23, 13), (11, 9)
UPPER_SIZE, UPPER_ORIGIN = (63, 27), (31, 22)


def unit_patch(pixels):
    pixels = np.asarray(pixels, dtype=np.float32)
    centered = pixels - pixels.mean()
    return centered / max(float(np.linalg.norm(centered)), 1e-6)


def sample_patch(image, center, axes, size, origin):
    x, y = center
    dx, dy = axes
    u, v = origin
    return image.transform(size, Image.Transform.AFFINE,
                           (dx, -dy, x - dx*u + dy*v, dy, dx, y - dy*u - dx*v),
                           resample=Image.Resampling.BILINEAR)


def window_sums(image):
    w, h = EYE_SIZE
    integral = np.pad(image.cumsum(0, dtype=np.float64).cumsum(1), ((1, 0), (1, 0)))
    return integral[h:, w:] - integral[:-h, w:] - integral[h:, :-w] + integral[:-h, :-w]


def eye_peaks(image, norms, templates):
    # Each template has zero mean and unit length. Dividing by each window's
    # contrast gives normalized cross-correlation, independent of mean brightness.
    scores = np.maximum.reduce([
        fftconvolve(image, template[::-1, ::-1], mode="valid") / norms
        for template in templates
    ])
    ys, xs = np.where((scores >= 0.65) & (scores == maximum_filter(scores, size=(7, 9))))
    best = np.argsort(scores[ys, xs])[-24:]
    return np.column_stack((xs[best] + EYE_ORIGIN[0], ys[best] + EYE_ORIGIN[1],
                            scores[ys[best], xs[best]]))


class UpperEyeLocator:
    def __init__(self):
        with np.load(TEMPLATES, allow_pickle=False) as data:
            self.eyes = [[unit_patch(patch) for patch in side] for side in data["eyes"]]
            self.upper = [unit_patch(patch) for patch in data["upper"]]

    def locate(self, image, box):
        """Return normalized eye centers, or None. Box is normalized top-left xywh."""
        gray = image.convert("L")
        x, y, w, h = box
        left, top = max(0, int((x - .25*w)*gray.width)), max(0, int((y - .35*h)*gray.height))
        right = min(gray.width, int((x + 1.25*w)*gray.width))
        bottom = min(gray.height, int((y + 1.10*h)*gray.height))
        if left >= right or top >= bottom:
            return None
        face = gray.crop((left, top, right, bottom))
        matches = []
        # Scan face-relative distances at a geometric progression of image scales.
        for fraction in (.038, .048, .060, .075, .093, .115, .142, .176, .217, .268, .332, .41):
            if not .24*w <= fraction <= .95*w:
                continue
            scale = EYE_DISTANCE / (gray.width * fraction)
            shape = (round(face.width * scale), round(face.height * scale))
            if shape[0] < EYE_SIZE[0] + EYE_DISTANCE or shape[1] < EYE_SIZE[1]:
                continue
            pixels = np.asarray(face.resize(shape, Image.Resampling.BILINEAR), dtype=np.float32)
            norms = np.sqrt(np.maximum(1., window_sums(pixels**2) -
                                       window_sums(pixels)**2 / np.prod(EYE_SIZE)))
            l_peaks, r_peaks = [eye_peaks(pixels, norms, side) for side in self.eyes]
            for lx, ly, l_score in l_peaks:
                for rx, ry, r_score in r_peaks:
                    if not .82*EYE_DISTANCE <= rx-lx <= 1.19*EYE_DISTANCE or abs(ry-ly) > .21*EYE_DISTANCE:
                        continue
                    a = np.array([left + lx*face.width/shape[0], top + ly*face.height/shape[1]])
                    b = np.array([left + rx*face.width/shape[0], top + ry*face.height/shape[1]])
                    region = sample_patch(gray, (a+b)/2, (b-a)/EYE_DISTANCE, UPPER_SIZE, UPPER_ORIGIN)
                    patch = unit_patch(region)
                    context = max(float(np.sum(patch * template)) for template in self.upper)
                    weaker, stronger = sorted((l_score, r_score))
                    score = .6*(weaker + .12*stronger)/1.12 + .4*context
                    if context >= .65 and score >= .75:
                        matches.append((score, a, b))
        if not matches:
            return None
        best, a, b = max(matches, key=lambda m: m[0])
        distance = np.linalg.norm(b - a)
        for score, left_eye, right_eye in matches:
            if score >= best - .03 and np.linalg.norm((left_eye+right_eye-a-b)/2) > .45*distance:
                return None
        return tuple(np.concatenate((a/gray.size, b/gray.size)))
