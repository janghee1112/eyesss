"""미리 찍은 영상에서 눈 이미지를 뽑아 data/raw 에 저장한다.

방법 1) 영상 하나에 라벨 하나: 파일 이름 끝에 라벨을 붙인다.
    p2_noglasses_none_bright_open.mp4    → 전부 open
    p2_noglasses_none_bright_closed.mp4  → 전부 closed
    python extract_video.py videos/

방법 2) 목록 파일(manifest): 한 영상 안에 '눈 뜸 → 눈 감음'을 이어 찍은 경우.
    python extract_video.py --manifest manifests/raw_1207.csv --video-dir videos/raw_1207

    manifest 열: file, tag, layout[, switch_s, tail_s]
        layout = open | closed | open_then_closed
        switch_s = (선택) 사람이 확인한 뜸→감음 전환 시각(초). 비우면 자동으로 찾는다.
                   안경을 쓰면 MediaPipe 감음 계수가 거의 안 올라가 자동 검출이 틀리므로 직접 적는다.
        tail_s   = (선택) 이 영상만 끝에서 뺄 초. 비우면 --tail 값.
    open_then_closed 영상은 뜸에서 감음으로 바뀌는 시점을 찾아 앞은 open, 뒤는 closed 로 나눈다.
    - 바뀌는 시점: MediaPipe 눈 감음 계수의 평균 차이가 가장 큰 지점
    - 바뀌는 시점 앞뒤 --guard 초(기본 0.7초)는 애매하므로 ambiguous 로 뺀다
    - 영상 마지막 --tail 초(기본 2초)도 뺀다 (녹화를 끄기 전에 눈을 다시 뜨는 경우가 있음)
    - 뜸 구간의 자연스러운 깜빡임(감음 계수가 그 영상 뜸 구간 중앙값보다 크게 튄 프레임)도 ambiguous 로 뺀다
    - 감음 구간은 계수로 거르지 않는다(안경·어둠처럼 어려운 감음 이미지를 일부러 남기기 위해)
    결과는 영상별 요약 CSV(--report)로 남기고, 사람이 검수한다.

눈 자르기는 camera.py 와 같은 EyeCropper 를 쓴다.
"""
import argparse
import csv
import hashlib
import os
import re
import statistics
from pathlib import Path

import cv2

from eye_crop import EyeCropper

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
NAME = re.compile(r"^(?P<tag>.+)_(?P<label>open|closed)$", re.I)


def session_of(path):
    """영상마다 고유한 세션 번호 → split_data.py 가 같은 영상을 한쪽으로만 보낸다."""
    return "v" + hashlib.md5(Path(path).name.encode("utf-8")).hexdigest()[:8]


def read_frames(path, every):
    """(시각 s, 눈 이미지 2장, 평균 감음 계수) 목록. 얼굴을 못 찾은 프레임 수도 돌려준다."""
    cap = cv2.VideoCapture(str(path))
    frames, frame_i, missed = [], 0, 0
    with EyeCropper(video=True, blendshapes=True) as crop:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_i += 1
            if frame_i % every:
                continue
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            eyes = crop(frame, t * 1000)
            if not eyes:
                missed += 1
                continue
            blink = sum(crop.blink) / 2 if crop.blink else None
            frames.append((t, [e for e, _ in eyes], blink))
    cap.release()
    return frames, missed


def find_switch(frames, lo=0.25, hi=0.75):
    """뜸 → 감음으로 바뀌는 시각: 앞뒤 평균 감음 계수 차이가 가장 큰 지점.

    촬영 방식상 전환은 영상 가운데쯤이므로 길이의 lo~hi 구간에서만 찾는다.
    (안경 반사처럼 감음 계수가 약한 영상에서 맨 앞을 잘못 고르는 것을 막는다)
    """
    b = [f[2] for f in frames]
    n = len(b)
    best, best_k = -9.0, n // 2
    for k in range(max(1, int(n * lo)), min(n - 1, int(n * hi)) + 1):
        diff = sum(b[k:]) / (n - k) - sum(b[:k]) / k
        if diff > best:
            best, best_k = diff, k
    return (frames[best_k - 1][0] + frames[best_k][0]) / 2, best


def save(out_root, label, tag, session, n, eyes):
    folder = Path(out_root) / label
    folder.mkdir(parents=True, exist_ok=True)
    for k, e in enumerate(eyes):
        cv2.imwrite(str(folder / f"{tag}_{session}_{label}_{n:05d}_{k}.jpg"), e)


def extract_single(path, raw, every):
    m = NAME.match(path.stem)
    if not m:
        print(f"건너뜀 (이름이 ..._open / ..._closed 로 끝나지 않음): {path.name}")
        return None
    tag, label = m["tag"], m["label"].lower()
    frames, missed = read_frames(path, every)
    session = session_of(path)
    for n, (_, eyes, _) in enumerate(frames):
        save(raw, label, tag, session, n, eyes)
    print(f"{path.name}: {label} {len(frames) * 2}장 (얼굴 못 찾음 {missed})")
    return {"file": path.name, "tag": tag, "session": session, label: len(frames) * 2, "no_face": missed}


def extract_open_then_closed(path, tag, raw, every, guard, blink_jump, switch_s=None, tail=2.0):
    frames, missed = read_frames(path, every)
    if len(frames) < 20 or any(f[2] is None for f in frames):
        print(f"! {path.name}: 프레임이 부족하거나 감음 계수가 없어 건너뜀")
        return None
    end = frames[-1][0] - tail  # 녹화를 끄기 전에 눈을 다시 뜨는 마지막 부분은 뺀다
    switch, diff = find_switch(frames)
    if switch_s is not None:  # 사람이 직접 확인한 전환 시각이 있으면 그것을 쓴다
        switch = switch_s
    open_scores = [b for t, _, b in frames if t < switch - guard]
    base = statistics.median(open_scores) if open_scores else 0.0
    session = session_of(path)
    counts = {"open": 0, "closed": 0, "ambiguous": 0}
    for n, (t, eyes, b) in enumerate(frames):
        if t < switch - guard:
            label = "ambiguous" if b > max(0.5, base + blink_jump) else "open"  # 깜빡임 제외
        elif switch + guard < t < end:
            label = "closed"
        else:
            label = "ambiguous"
        save(raw, label, tag, session, n, eyes)
        counts[label] += 2
    closed_scores = [b for t, _, b in frames if switch + guard < t < end]
    row = {"file": path.name, "tag": tag, "session": session, "switch_s": round(switch, 2),
           "open_blink_median": round(base, 3),
           "closed_blink_median": round(statistics.median(closed_scores), 3) if closed_scores else "",
           "separation": round(diff, 3), "no_face": missed, **counts}
    flag = "  ! 구분이 약함, 직접 확인 필요" if diff < 0.2 else ""
    print(f"{tag:28s} 전환 {switch:5.2f}s  open {counts['open']:4d}  closed {counts['closed']:4d}  "
          f"제외 {counts['ambiguous']:4d}  얼굴없음 {missed}{flag}")
    return row


def videos_from(paths):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(f for f in p.iterdir() if f.suffix.lower() in VIDEO_EXT)
        else:
            yield p


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inputs", nargs="*", help="영상 파일 또는 폴더 (방법 1)")
    p.add_argument("--manifest", help="목록 CSV (방법 2)")
    p.add_argument("--video-dir", default=".", help="manifest 의 file 이 있는 폴더")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--every", type=int, default=3, help="몇 프레임마다 저장할지")
    p.add_argument("--guard", type=float, default=0.7, help="전환 시점 앞뒤로 뺄 초")
    p.add_argument("--tail", type=float, default=2.0,
                   help="open_then_closed: 영상 끝에서 뺄 초 (녹화를 끄기 전에 눈을 뜨는 부분)")
    p.add_argument("--blink-jump", type=float, default=0.3,
                   help="뜸 구간에서 감음 계수가 중앙값보다 이만큼 크면 깜빡임으로 보고 뺌")
    p.add_argument("--report", default="data/extract_report.csv")
    args = p.parse_args()

    rows = []
    if args.manifest:
        with open(args.manifest, encoding="utf-8-sig") as f:
            for item in csv.DictReader(f):
                path = Path(args.video_dir) / item["file"]
                if not path.exists():
                    print(f"! 영상 없음: {path}")
                    continue
                if item["layout"] == "open_then_closed":
                    manual = (item.get("switch_s") or "").strip()
                    tail = (item.get("tail_s") or "").strip()
                    row = extract_open_then_closed(path, item["tag"], args.raw, args.every,
                                                   args.guard, args.blink_jump,
                                                   float(manual) if manual else None,
                                                   float(tail) if tail else args.tail)
                else:
                    frames, missed = read_frames(path, args.every)
                    session = session_of(path)
                    for n, (_, eyes, _) in enumerate(frames):
                        save(args.raw, item["layout"], item["tag"], session, n, eyes)
                    row = {"file": path.name, "tag": item["tag"], "session": session,
                           item["layout"]: len(frames) * 2, "no_face": missed}
                if row:
                    rows.append(row)
    for v in videos_from(args.inputs):
        row = extract_single(v, args.raw, args.every)
        if row:
            rows.append(row)

    if rows:
        os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(args.report, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        total = {k: sum(r.get(k, 0) or 0 for r in rows) for k in ("open", "closed", "ambiguous")}
        print(f"합계 open {total['open']} · closed {total['closed']} · 제외 {total['ambiguous']} "
              f"→ {os.path.abspath(args.raw)} (요약: {args.report})")


if __name__ == "__main__":
    main()
