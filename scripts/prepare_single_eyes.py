"""Split landmark-aligned eye strips at the midpoint between the two eyes.

The suffixes left/right refer to image coordinates. Preserve the original
orientation and height so both views have the same geometry as the baseline.
"""
import csv
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "single_eyes"


def main():
    for directory in ("crops", "crops_p3"):
        pairs = 0
        with (ROOT / directory / "index.csv").open(encoding="utf-8-sig") as source:
            for row in csv.DictReader(source):
                if not row["path"]:
                    continue
                strip = Path(row["path"])
                dest = OUTPUT / strip.parent
                dest.mkdir(parents=True, exist_ok=True)
                with Image.open(ROOT / strip) as image:
                    # prepare_crops.eye_strip centers its horizontal axis on the
                    # average of the original two landmark centers.
                    mid = image.width // 2
                    for side, x0, x1 in (("left", 0, mid), ("right", mid, image.width)):
                        eye = image.crop((x0, 0, x1, image.height))
                        eye.save(dest / f"{strip.stem}_{side}.jpg", quality=100, subsampling=0)
                pairs += 1
        print(f"{directory}: {pairs} pairs")


if __name__ == "__main__":
    main()
