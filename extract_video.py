"""스마트폰 등으로 미리 찍은 영상에서 눈 이미지를 뽑아 data/raw 에 저장한다.

영상 하나에 한 라벨만 담고, 파일 이름 끝에 라벨을 붙인다.
    p2_noglasses_none_bright_open.mp4    → 전부 open
    p2_noglasses_none_bright_closed.mp4  → 전부 closed

사용 예:
    python extract_video.py videos/            # 폴더 안 영상 전부
    python extract_video.py a_open.mp4 b_closed.mov --every 3

눈 자르기는 camera.py 와 같은 EyeCropper 를 쓴다.
"""
import argparse
import hashlib
import os
import re
from pathlib import Path

import cv2

from eye_crop import EyeCropper

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
NAME = re.compile(r"^(?P<tag>.+)_(?P<label>open|closed)$", re.I)


def videos_from(paths):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(f for f in p.iterdir() if f.suffix.lower() in VIDEO_EXT)
        else:
            yield p


def extract(path, raw, every):
    m = NAME.match(path.stem)
    if not m:
        print(f"건너뜀 (이름이 ..._open / ..._closed 로 끝나지 않음): {path.name}")
        return 0
    tag, label = m["tag"], m["label"].lower()
    # 영상마다 고유한 세션 번호 → split_data.py 가 같은 영상을 한쪽으로만 보낸다
    session = "v" + hashlib.md5(path.name.encode("utf-8")).hexdigest()[:8]
    out = Path(raw) / label
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(path))
    n, frame_i, missed = 0, 0, 0
    with EyeCropper(video=True) as crop:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_i += 1
            if frame_i % every:
                continue
            eyes = crop(frame, cap.get(cv2.CAP_PROP_POS_MSEC))
            if not eyes:
                missed += 1
                continue
            for k, (e, _) in enumerate(eyes):
                cv2.imwrite(str(out / f"{tag}_{session}_{label}_{n:05d}_{k}.jpg"), e)
            n += 1
    cap.release()
    print(f"{path.name}: {label} 프레임 {n}개 → 눈 이미지 {n * 2}장 (얼굴 못 찾음 {missed})")
    return n * 2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inputs", nargs="+", help="영상 파일 또는 폴더")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--every", type=int, default=3, help="몇 프레임마다 저장할지")
    args = p.parse_args()
    total = sum(extract(v, args.raw, args.every) for v in videos_from(args.inputs))
    print(f"합계 눈 이미지 {total}장 → {os.path.abspath(args.raw)}")


if __name__ == "__main__":
    main()
