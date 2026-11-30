"""Prepare eye strips from the seven pilot videos. Run from the project root on macOS."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import tempfile
import unicodedata

from PIL import Image

CLIPS = {
    "정면 밝음 1.mov": "p1_front", "정면 밝음 2.mov": "p2_front",
    "안경1.mov": "p1_glasses", "안경 2.mov": "p2_glasses",
    "나갔다 들어오기 1.mov": "p1_exit", "나갔다 들어오기 2.mov": "p2_exit",
    "사람 두명(그냥 찍어봄).mov": "two_people",
}
STRIDE = 3


def timestamps(video):
    data = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
        "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(video),
    ])
    return [float(frame["best_effort_timestamp_time"])
            for frame in json.loads(data)["frames"][::STRIDE]]


def eye_strip(image, coords):
    points = sorted([(coords[i] * image.width, coords[i+1] * image.height) for i in (0, 2)])
    (x1, y1), (x2, y2) = points
    distance = math.hypot(x2 - x1, y2 - y1)
    if distance < 20:
        return None
    # The width follows eye separation. Only rotate and translate, retaining
    # approximately one output pixel per camera pixel before model resizing.
    width, height = round(distance * 1.95), round(distance * 0.62)
    co, si = (x2 - x1) / distance, (y2 - y1) / distance
    left = (x1 + x2) / 2 - co * width / 2 + si * height / 2
    top = (y1 + y2) / 2 - si * width / 2 - co * height / 2
    for x, y in ((0, 0), (width, 0), (width, height), (0, height)):
        if not (0 <= left + co*x - si*y <= image.width and 0 <= top + si*x + co*y <= image.height):
            return None
    return image.transform((width, height), Image.Transform.AFFINE,
                           (co, -si, left, si, co, top), resample=Image.Resampling.BICUBIC)


def extract(video, name, key, out, helper, tmp):
    times = timestamps(video)
    prefix = tmp / key
    prefix.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf",
                    f"select=not(mod(n\\,{STRIDE}))", "-fps_mode", "passthrough",
                    str(prefix / "%05d.png")], check=True)
    frames = sorted(prefix.glob("*.png"))
    if len(frames) != len(times):
        raise ValueError(f"{key}: decoded frames and timestamp counts differ")
    positions = subprocess.run([str(helper)], input="".join(f"{p}\n" for p in frames),
                               capture_output=True, text=True)
    if positions.returncode:
        raise RuntimeError(positions.stderr)
    detections = positions.stdout.splitlines()
    if len(detections) != len(frames):
        raise ValueError(f"{key}: detector returned a different number of results")
    rows = []
    dest = out / key
    dest.mkdir(exist_ok=True)
    for i, (frame, line, time) in enumerate(zip(frames, detections, times)):
        result = line.split()
        faces = int(result[0])
        path = ""
        if faces == 1 and len(result) == 5 and key != "two_people":
            with Image.open(frame) as image:
                patch = eye_strip(image, [float(v) for v in result[1:]])
            if patch is not None:
                path = str(dest / f"{i:05d}.jpg")
                patch.save(path, quality=95)
        rows.append((name, f"{time:.6f}", path, faces))
        frame.unlink()
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video_dir", type=Path)
    parser.add_argument("--participant-3", action="store_true",
                        help="Extract the independent evaluation clips to crops_p3.")
    args = parser.parse_args()
    videos = {unicodedata.normalize("NFC", p.name): p for p in args.video_dir.glob("*.mov")}
    clips = CLIPS
    if args.participant_3:
        clips = {"정면 밝음 3.mov": "p3_front", "안경 3.mov": "p3_glasses",
                 "나갓다 들어오기 3.mov": "p3_exit"}
    out = Path("crops_p3" if args.participant_3 else "crops")
    out.mkdir(exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        helper = tmp / "locate_eyes"
        subprocess.run(["clang", "-fobjc-arc", f"-fmodules-cache-path={tmp / 'modules'}",
                        "-framework", "Vision", "-framework", "Foundation",
                        str(Path(__file__).with_name("locate_eyes.m")), "-o", str(helper)], check=True)
        for name, key in clips.items():
            clip = extract(videos[name], name, key, out, helper, tmp)
            rows.extend(clip)
            print(key, len(clip), sum(bool(row[2]) for row in clip), flush=True)
    staging = out / "index.csv.tmp"
    with staging.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["filename", "time", "path", "faces"])
        writer.writerows(rows)
    staging.replace(out / "index.csv")


if __name__ == "__main__":
    main()
