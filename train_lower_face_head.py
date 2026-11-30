"""Calibrate the single-eye output layer for eye crops located above a covered lower face."""
import argparse
import csv
import io
import math
import tempfile
import unicodedata
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from compare import ROOT, eye_image_pixels, frozen_features, normalize_photos
from compare_single_eyes import load_samples
from live_eyes import EyeClassifier
from scripts.prepare_crops import eye_strip
from train_wink_head import REVIEW, camera_jpegs, fit_head

REFERENCE = ROOT / "results/2026-11-23-lower-face/eye_centers.csv"
PRIMARY_HEAD = ROOT / "models/eye_resnet18_wink_head.pt"
OUTPUT = ROOT / "models/eye_resnet18_lower_face_head.pt"
# Endpoints have hand-marked centers; interpolate only within each short stable hold.
CALIBRATION = [(0, 18, "both_open", 0), (279, 300, "short_both_closed", 1)]
# Jitter as fractions of inter-eye distance, plus small changes to crop scale.
CROP_VARIANTS = [(0, 0, 1), (-.045, 0, 1), (.045, 0, 1),
                 (0, -.075, 1), (0, .075, 1), (0, 0, .95), (0, 0, 1.05)]


def training_centers():
    with REFERENCE.open(encoding="utf-8-sig", newline="") as file:
        markers = {int(r["frame_index_0based"]): r for r in csv.DictReader(file)}
    groups = {}
    keys = ("left_x", "left_y", "right_x", "right_y")
    for lo, hi, stage, label in CALIBRATION:
        first, last = markers[lo], markers[hi]
        if first["stage"] != stage or last["stage"] != stage:
            raise ValueError("Calibration windows must be stable annotated gestures")
        for index in range(lo, hi + 1, 3):
            alpha = (index - lo) / (hi - lo)
            coords = [(1-alpha) * float(first[k]) + alpha * float(last[k]) for k in keys]
            groups[index] = (coords, float(first["image_w"]), float(first["image_h"]), label)
    return groups


def augmented_eyes(image, coords, source_width, source_height):
    lx, ly, rx, ry = coords
    cx, cy = (lx + rx) / 2, (ly + ry) / 2
    dist = math.hypot(rx - lx, ry - ly)
    for dx, dy, scale in CROP_VARIANTS:
        shifted = ((cx+(lx-cx)*scale+dist*dx)/source_width,
                   (cy+(ly-cy)*scale+dist*dy)/source_height,
                   (cx+(rx-cx)*scale+dist*dx)/source_width,
                   (cy+(ry-cy)*scale+dist*dy)/source_height)
        strip = eye_strip(image, shifted)
        if strip is None:
            raise ValueError("Calibration crop outside image")
        mid = strip.width // 2
        for start, stop in [(0, mid), (mid, strip.width)]:
            yield eye_image_pixels(strip.crop((start, 0, stop, strip.height)))


def covered_examples(movie):
    samples = training_centers()
    patches, labels, backgrounds = [], [], []
    for index, jpeg in camera_jpegs(movie, sorted(samples)):
        coords, source_width, source_height, label = samples[index]
        with Image.open(io.BytesIO(jpeg)) as image:
            variants = list(augmented_eyes(image.convert("RGB"), coords, source_width, source_height))
        patches.extend(variants)
        labels.extend([label] * len(variants))
        backgrounds.extend(variants[:2])  # Actual unshifted pair for each masked frame.
    return normalize_photos(patches), torch.tensor(labels), normalize_photos(backgrounds)


def prior_winks(folder):
    """Keep both eye-specific labels from the earlier bare-face and glasses recordings."""
    with REVIEW.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    videos = {unicodedata.normalize("NFC", p.name): p for p in folder.glob("*.mov")}
    classifier = EyeClassifier(head_path=None, fallback_head_path=None)
    patches, labels = [], []
    try:
        for condition in ("맨얼굴", "안경"):
            for direction in ("wink_image_left", "wink_image_right"):
                gesture = [r for r in rows if r["condition"] == condition and r["reviewed_action"] == direction]
                frames = {int(r["frame_index_0based"]): r for r in gesture[::4]}
                movie = videos[gesture[0]["filename"]]
                for index, jpeg in camera_jpegs(movie, list(frames)):
                    eyes, reason = classifier.eye_inputs(jpeg)
                    if eyes is None:
                        raise ValueError(f"{movie.name}, frame {index}: {reason}")
                    patches.append(eyes)
                    for side in ("left", "right"):
                        labels.append(("open", "closed").index(frames[index][f"reference_image_{side}"]))
    finally:
        classifier.close()
    return torch.cat(patches), torch.tensor(labels)


def covered_wink_variants(winks, backgrounds):
    """Place a labelled eyelid region into the surrounding skin and cloth of a training frame."""
    height, width = winks.shape[-2:]
    y = torch.arange(height) / (height - 1) - .5
    x = torch.arange(width) / (width - 1) - .5
    horizontal = ((.39 - x.abs()) / .12).clamp(0, 1)
    vertical = ((.24 - y.abs()) / .11).clamp(0, 1)
    mask = horizontal[None, :] * vertical[:, None]
    ids = torch.arange(len(winks))
    variants = []
    for k, (scale_y, offset_y) in enumerate([(1., 0.), (.89, -.065), (1.1, .065), (.78, .03)]):
        affine = winks.new_tensor([[1, 0, 0], [0, 1 / scale_y, offset_y]]).expand(len(winks), 2, 3)
        grid = F.affine_grid(affine, winks.shape, align_corners=False)
        eyes = F.grid_sample(winks, grid, padding_mode="border", align_corners=False)
        # Pair each labelled eye with the same image side from a calibration frame.
        positions = 2 * ((ids // 2 + 3 * k) % (len(backgrounds) // 2)) + ids % 2
        background = backgrounds[positions]
        src_skin = eyes[:, :, 18:26, 60:133].mean((-1, -2), keepdim=True)
        dst_skin = background[:, :, 18:26, 60:133].mean((-1, -2), keepdim=True)
        eyes = (eyes + dst_skin - src_skin).clamp(-2.2, 2.6)
        variants.append(eyes * mask + background * (1 - mask))
    return torch.cat(variants)


def train(movie, output):
    torch.set_num_threads(3)
    extra, labels, backgrounds = covered_examples(movie)
    winks, wink_labels = prior_winks(movie.parent)
    _, old_rows, old_images = load_samples()
    ids = [i for r in old_rows if r["tensor_id"] and r["label"] in ("open", "closed")
           for i in r["tensor_id"]]
    old = old_images[ids]
    del old_images
    features, flipped = frozen_features(torch.cat([old, extra, winks]))
    paired = torch.stack((features, flipped), dim=1)
    original = nn.Linear(512, 2)
    original.load_state_dict(torch.load(PRIMARY_HEAD, map_location="cpu", weights_only=True))
    original.requires_grad_(False)
    variants = covered_wink_variants(winks, backgrounds)
    synthetic, synthetic_flip = frozen_features(variants)
    augmented = torch.stack((synthetic, synthetic_flip), dim=1).flatten(0, 1)
    all_new = torch.cat((paired[len(old):].flatten(0, 1), augmented))
    all_labels = torch.cat((labels, wink_labels, wink_labels.repeat(len(variants) // len(winks))))
    fitted = fit_head(original, paired[:len(old)].flatten(0, 1), all_new, all_labels.repeat_interleave(2))
    if not all(torch.isfinite(p).all() for p in fitted.parameters()):
        raise ValueError("Non-finite classifier weights")
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        stage = Path(folder) / output.name
        torch.save(fitted.state_dict(), stage)
        stage.replace(output)
    print(f"Calibrated {output} with {len(backgrounds)} covered eyes and {len(winks)} earlier wink eyes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("movie", type=Path, help="Original lower-face-covered Photo Booth recording")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    train(args.movie, args.output)
