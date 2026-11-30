"""Refit only the single-eye output layer using the short calibration gestures."""
import argparse
import csv
import io
import subprocess
import tempfile
import unicodedata
from copy import deepcopy
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F

from compare import ROOT, frozen_features
from compare_single_eyes import load_samples
from live_eyes import EyeClassifier, WINK_HEAD

REVIEW = ROOT / "results/2026-11-23-photo-booth/frame_scores.csv"
# Original frame indices, inclusive. Only initial open eyes, the short bilateral
# closure, and the start of the open interval following it are training examples.
TRAIN_WINDOWS = {
    "맨얼굴": [(0, 18), (264, 297), (306, 318)],
    "안경": [(0, 9), (288, 321), (327, 339)],
}


def camera_jpegs(path, indices):
    """Reproduce the demo input size and JPEG quality from original movie frames."""
    select = "+".join(f"eq(n,{index})" for index in indices)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        subprocess.run([
            "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0",
            "-vf", f"select='{select}'", "-fps_mode", "passthrough", "-pix_fmt", "rgb24",
            str(root / "%06d.png"),
        ], check=True)
        for index, frame in zip(indices, sorted(root.glob("*.png")), strict=True):
            with Image.open(frame) as image:
                scale = min(1, 960 / image.width, 720 / image.height)
                size = (round(image.width * scale), round(image.height * scale))
                rgb = image.convert("RGB").resize(size, Image.Resampling.BILINEAR)
                buffer = io.BytesIO()
                rgb.save(buffer, format="JPEG", quality=87)
            yield index, buffer.getvalue()


def new_examples(video_dir, classifier):
    paths = {unicodedata.normalize("NFC", p.name): p for p in video_dir.glob("*.mov")}
    with REVIEW.open(encoding="utf-8-sig", newline="") as file:
        reviewed = list(csv.DictReader(file))
    images, labels = [], []
    for condition, windows in TRAIN_WINDOWS.items():
        rows = {int(r["frame_index_0based"]): r for r in reviewed if r["condition"] == condition}
        indices = sorted(i for i in rows if any(a <= i <= b for a, b in windows))
        filename = rows[indices[0]]["filename"]
        for index, jpeg in camera_jpegs(paths[filename], indices):
            row = rows[index]
            if row["reviewed_action"] not in ("both_open", "short_both_closed"):
                raise ValueError(f"Unexpected calibration label in {filename}, frame {index}")
            eyes, reason = classifier.eye_inputs(jpeg)
            if eyes is None:
                raise ValueError(f"{filename}, frame {index}: {reason}")
            images.append(eyes)
            for side in ("left", "right"):
                labels.append(("open", "closed").index(row[f"reference_image_{side}"]))
    return torch.cat(images), torch.tensor(labels)


def fit_head(original, old_features, new_features, labels):
    updated = deepcopy(original).requires_grad_(True)
    with torch.no_grad():
        old_logits = original(old_features)
    class_weights = len(labels) / (2 * torch.bincount(labels, minlength=2).float())
    optimizer = torch.optim.LBFGS(updated.parameters(), max_iter=100, line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        new_loss = F.cross_entropy(updated(new_features), labels, weight=class_weights)
        # Preserve the original classifier's outputs on its three participants.
        retention = F.mse_loss(updated(old_features), old_logits)
        weight_change = (updated.weight - original.weight).square().sum()
        bias_change = (updated.bias - original.bias).square().sum()
        loss = new_loss + retention + 0.01 * (weight_change + bias_change)
        loss.backward()
        return loss

    optimizer.step(objective)
    return updated


def train(video_dir):
    classifier = EyeClassifier(head_path=None, fallback_head_path=None)
    try:
        extra, labels = new_examples(video_dir, classifier)
        original = deepcopy(classifier.net.fc).requires_grad_(False)
    finally:
        classifier.close()
    torch.set_num_threads(3)
    _, samples, images = load_samples()
    ids = [i for r in samples if r["tensor_id"] and r["label"] in ("open", "closed")
           for i in r["tensor_id"]]
    old = images[ids]
    del images
    features, mirrored = frozen_features(torch.cat([old, extra]))
    paired = torch.stack([features, mirrored], dim=1)
    old_features = paired[:len(old)].flatten(0, 1)
    new_features = paired[len(old):].flatten(0, 1)
    fitted = fit_head(original, old_features, new_features, labels.repeat_interleave(2))
    if not all(torch.isfinite(p).all() for p in fitted.parameters()):
        raise ValueError("Non-finite classifier weights")
    with tempfile.TemporaryDirectory(dir=WINK_HEAD.parent) as folder:
        stage = Path(folder) / WINK_HEAD.name
        torch.save(fitted.state_dict(), stage)
        stage.replace(WINK_HEAD)
    print(f"Updated {WINK_HEAD.name} with {len(extra)} new eye images and {len(old)} reference eyes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_dir", type=Path, help="Folder containing the two original Photo Booth movies")
    train(parser.parse_args().video_dir)
