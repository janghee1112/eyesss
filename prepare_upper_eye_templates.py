"""Prepare small grayscale eye and upper-face templates from two marked development frames."""
import argparse
import csv
import io
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from train_wink_head import camera_jpegs
from upper_eye_locator import EYE_DISTANCE, EYE_SIZE, EYE_ORIGIN, UPPER_SIZE, UPPER_ORIGIN, TEMPLATES, sample_patch


def prepare(movie):
    path = Path(__file__).resolve().parent / "results/2026-11-23-lower-face/eye_centers.csv"
    with path.open(encoding="utf-8-sig") as file:
        labels = {int(r["frame_index_0based"]): r for r in csv.DictReader(file)}
    eyes, upper = [[], []], []
    # Open and short bilateral closure. Long closure and wink examples are held out.
    for index, jpeg in camera_jpegs(movie, [18, 279]):
        row = labels[index]
        with Image.open(io.BytesIO(jpeg)) as frame:
            gray = frame.convert("L")
        centers = np.asarray([[float(row[f"{side}_x"]), float(row[f"{side}_y"])]
                              for side in ("left", "right")])
        centers *= np.asarray(gray.size) / [int(row["image_w"]), int(row["image_h"])]
        scale = np.linalg.norm(centers[1] - centers[0]) / EYE_DISTANCE
        for side, center in zip(eyes, centers):
            side.append(np.asarray(sample_patch(gray, center, (scale, 0), EYE_SIZE, EYE_ORIGIN)))
        upper.append(np.asarray(sample_patch(gray, centers.mean(0), (scale, 0), UPPER_SIZE, UPPER_ORIGIN)))
    with tempfile.TemporaryDirectory(dir=TEMPLATES.parent) as staging:
        output = Path(staging) / TEMPLATES.name
        np.savez_compressed(output, eyes=eyes, upper=upper)
        output.replace(TEMPLATES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("movie", type=Path, help="Original lower-face-covered Photo Booth movie")
    prepare(parser.parse_args().movie)
