"""Run MediaPipe locally on the same frames, then apply the existing scoring rules."""
import argparse
import csv
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/sdk_comparison"
BASELINE = ROOT / "results/three_people"
MODEL = ROOT / "models/face_landmarker_v1.task"
METHOD = "MediaPipe Face Landmarker"
BLINK_THRESHOLD = 0.5


def read_rows(file):
    with file.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def infer(directory):
    import mediapipe as mp
    import numpy as np
    from scripts.prepare_crops import STRIDE, timestamps

    sources = defaultdict(list)
    for item in read_rows(BASELINE / "predictions.csv"):
        if item["model"] == "CNN":
            sources[item["filename"]].append(item)
    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL),
                                          delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.VIDEO, num_faces=2,
        output_face_blendshapes=True)
    all_rows = []
    for name, entries in sources.items():
        video = directory / name
        times = timestamps(video)
        assert times == [float(row["time"]) for row in entries], name
        size = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                       "-show_entries", "stream=width,height", "-of", "json", str(video)])
        stream = json.loads(size)["streams"][0]
        w, h = stream["width"], stream["height"]
        cmd = ["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:v:0", "-vf",
               f"select=not(mod(n\\,{STRIDE}))", "-fps_mode", "passthrough",
               "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
        with vision.FaceLandmarker.create_from_options(options) as tracker, subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
            for row, t in zip(entries, times):
                raw = proc.stdout.read(w*h*3)
                if len(raw) != w*h*3:
                    raise RuntimeError(f"Missing source frame: {name} {t}")
                frame = np.frombuffer(raw, np.uint8).reshape(h,w,3)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
                result = tracker.detect_for_video(image, round(t*1000))
                faces = len(result.face_landmarks)
                l = r = avg = None
                state = "unknown"
                if faces == 1 and len(result.face_blendshapes) == 1:
                    coeff = {v.category_name: float(v.score) for v in result.face_blendshapes[0]}
                    l, r = coeff["eyeBlinkLeft"], coeff["eyeBlinkRight"]
                    avg = (l+r)/2
                    if not math.isfinite(avg):
                        raise ValueError("Nonfinite blink score")
                    state = "closed" if avg >= BLINK_THRESHOLD else "open"
                all_rows.append(dict(model=METHOD, held=row["held"], filename=name, time=t,
                                     faces=faces,left=l,right=r,mean_blink=avg,state=state,
                                     reference=row["reference"]))
            if proc.stdout.read(1) or proc.wait() != 0:
                raise RuntimeError(f"Unexpected source frame count: {name}")
        print(name, len(times), flush=True)
    with (OUT / "predictions.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0])
        writer.writeheader()
        writer.writerows(all_rows)
    print("MediaPipe", mp.__version__)


def score():
    import compare as pilot
    from compare_three import record_video

    ann = {}
    for p in sorted(ROOT.glob("annotations_*.json")):
        ann.update(json.loads(p.read_text()))
    videos = defaultdict(list)
    for r in read_rows(OUT/"predictions.csv"):
        r["time"] = float(r["time"])
        videos[(r["held"],r["filename"])].append(r)
    baseline = read_rows(BASELINE/"by_video.csv")
    counts, timings, calls = [], [], []
    for (held, name), frames in videos.items():
        key = dict(model=METHOD, held=held, filename=name, train_photos=0)
        row = record_video(key, frames, ann[name]["events"], timings, calls)
        for comparison in [b for b in baseline if b["filename"] == name]:
            for field in ("open","closed","unknown","real"):
                assert row[field] == int(comparison[field])
        counts.append(row)
    assert len(counts)==9
    pilot.write_csv(OUT/"by_video.csv", baseline+counts)
    pilot.write_csv(OUT/"timing.csv",timings)
    # Write a header even if the SDK registered zero successes.
    with (OUT/"success_calls.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f,fieldnames=["model","held","filename","train_photos","start","end","duration"])
        writer.writeheader()
        writer.writerows(calls)
    for row in counts:
        print(row)


def report():
    from collections import Counter
    records = read_rows(OUT / "by_video.csv")
    sdk = [r for r in records if r["model"] == METHOD]
    columns = ("open", "closed", "unknown", "open_correct", "closed_correct",
               "unknown_correct", "real", "hits", "counted", "missed", "extra", "extra_on_border")

    def table_line(name, subset):
        totals = Counter()
        for r in subset:
            totals.update({k:int(r[k]) for k in columns})
        known = totals["open"] + totals["closed"]
        correct = totals["open_correct"] + totals["closed_correct"]
        return (f"| {name} | {correct}/{known} ({correct/known:.1%}) | "
                f"{totals['open_correct']}/{totals['open']} | {totals['closed_correct']}/{totals['closed']} | "
                f"{totals['hits']}/{totals['real']} | {totals['counted']} | {totals['extra']} | "
                f"{totals['extra_on_border']} | {totals['unknown_correct']}/{totals['unknown']} |")

    header = ["| 방법 또는 조건 | 눈 상태 정답 | 뜸 정답 | 감음 정답 | 실제 성공을 맞힌 횟수 | 성공으로 센 횟수 | 잘못 추가한 횟수 | 추가 중 경계 사례 | 인식 불가 정답 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    lines = ["# 눈 개폐 SDK와 수업 모델 비교", "",
             "세 참가자의 정면·안경·이탈과 복귀 영상 9개에 사전학습된 Google MediaPipe Face Landmarker(Python 패키지 1.2.3, 모델 v1)를 실행했다. SDK의 눈 표정 계수를 개폐 신호로 사용했다. 기본 CNN과 ResNet-18은 두 명으로 학습해 남은 한 명을 평가한 기존 결과를 사용했다. 세 방법 모두 같은 1,224개 프레임 시각과 육안 정답을 사용했다.", "", *header]
    for name in ("CNN","ResNet-18", METHOD):
        lines.append(table_line(name, [r for r in records if r["model"] == name]))
    lines += ["", "## SDK 세부 결과", "", *header]
    for h in ("1", "2", "3"):
        lines.append(table_line(h+"번 참가자", [r for r in sdk if r["held"]==h]))
    for prefix,title in (("정면","정면"),("안경","안경"),("나","이탈·복귀")):
        lines.append(table_line(title, [r for r in sdk if r["filename"].startswith(prefix)]))
    lines += ["", "성공 정답이 0회이거나 인식 불가 정답이 0개인 조건의 0/0은 해당 정답 사례가 없다는 뜻이다.",
              "", "## 평가 조건", "",
              "SDK는 원본 RGB 영상에서 매 세 번째 프레임(약 10Hz)을 읽었다. 각 영상에서 추적기를 새로 열고 원본 촬영 시각을 밀리초로 넘겼다. 한 명의 얼굴에서 얻은 eyeBlinkLeft와 eyeBlinkRight의 평균이 0.5 이상이면 감음, 그 미만이면 뜸이다. 이 수치는 이번 실험의 고정 기준이다. 이 점수는 표정 계수이며 보정된 감김 확률을 의미하지 않는다. 추적기는 얼굴을 최대 2명까지 탐색하고, 정확히 한 얼굴의 계수를 얻지 못하면 인식 불가로 판정한다. 세 사람의 라벨로 모델을 학습하거나 임계값을 조정하지 않았다.",
              "", "기존 두 모델과 같은 시간 판정 및 일대일 이벤트 대응 함수를 사용했다. 뜬 눈을 관찰한 뒤 연속해서 2초 이상 감고 다시 뜰 때 1회로 센다. 관찰 도중 인식 불가가 되면 해당 동작을 취소한다. 분류 정확도의 분모는 명확한 뜸·감음이 표시된 878개 시점이며, 이 시점에 인식 불가를 출력하면 오답이다. 실제 인식 불가 111개 시점은 별도로 집계했다. 235개 미라벨 시점도 동작 시간 측정에는 포함했다.",
              "", "정면과 안경에서 판독한 확실한 2초 이상 성공 동작은 7회다. 1번 참가자의 1.998초 동작 두 개는 2초에 미달하지만 원본 한 프레임보다도 차이가 작다. 이 구간의 추가 성공 판정은 표에서 따로 표시했다. 측정치는 이 세 사람의 녹화 영상에 해당한다.",
              "", "## 재현", "",
              "프로젝트 전용 Python 환경과 로컬 모델을 사용했다. SDK 문서와 사용한 가중치는 Google이 제공한다. [Face Landmarker 문서](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python) · [모델 v1](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)",
              "", "프로젝트 루트에서 `.venv-mediapipe/bin/python -B compare_sdk.py infer`로 SDK 예측을 만들고 `/opt/anaconda3/bin/python3 -B compare_sdk.py score`로 집계한다. by_video.csv는 세 방법의 영상별 결과, predictions.csv는 SDK의 좌우 점수와 판정, timing.csv는 정답 구간별 측정, success_calls.csv는 SDK가 성공으로 센 모든 구간이다."]
    (OUT/"README.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step",choices=["infer","score"])
    parser.add_argument("--videos", type=Path, default=Path.home()/"Downloads")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if args.step=="infer":
        infer(args.videos)
    else:
        score()
        report()
