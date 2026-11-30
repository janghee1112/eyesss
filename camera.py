"""웹캠/영상 프로그램 — 데이터 수집 모드와 실시간 인식 모드.

데이터 수집 (웹캠):
    python camera.py collect --tag p1_glasses_none_bright
    키: o = 눈 뜸 녹화, c = 눈 감음 녹화, s = 멈춤, q = 종료

실시간 인식 ("눈을 2초 이상 감았다 뜨기" 5회):
    python camera.py infer --model resnet18 --ckpt checkpoints/resnet18_s0.pt
    python camera.py infer --src demo.mp4 --log events.csv   # 영상 파일 + 동작 기록
    python camera.py infer --infer-every 2                   # 느린 컴퓨터: 2프레임마다 판정
    키: r = 횟수 초기화, q = 종료

화면 글자는 OpenCV 기본 글꼴이 한글을 못 그려서 영어로 표시한다.
"""
import argparse
import csv
import os
import time

import cv2

from eye_crop import EyeCropper
from session import EyeSession

TH_CLOSE = 0.6  # 감음 확률이 이 값을 넘으면 그 눈은 '감음'
TH_OPEN = 0.4   # 이 값 아래로 내려가야 다시 '뜸' (두 임계값으로 0.5 근처 떨림 방지)
EMA = 0.5       # 눈별 이동평균에서 새 값의 비중


def put(img, text, y, color=(0, 0, 255), scale=0.7):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def open_source(src):
    if src.isdigit():
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        return cv2.VideoCapture(int(src), backend), True
    return cv2.VideoCapture(src), False


def frame_time(cap, live, start):
    """관측 시각(초). 웹캠은 실제 시간, 영상 파일은 영상 속 촬영 시각을 쓴다."""
    if live:
        return time.monotonic() - start
    return cap.get(cv2.CAP_PROP_POS_MSEC) / 1000


def run_collect(args):
    session_id = time.strftime("%m%d%H%M%S")  # 같은 태그로 다시 찍어도 덮어쓰지 않음
    for d in ("open", "closed", "ambiguous"):
        os.makedirs(os.path.join(args.raw, d), exist_ok=True)

    cap, live = open_source(args.src)
    start = time.monotonic()
    rec, n, frame_i = None, 0, 0
    with EyeCropper(video=True) as crop:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_i += 1
            t = frame_time(cap, live, start)
            view = frame.copy()
            eyes = crop(frame, t * 1000)
            if eyes:
                for _, (x1, y1, x2, y2) in eyes:
                    cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 0), 1)
                if rec and frame_i % args.every == 0:
                    for k, (e, _) in enumerate(eyes):
                        name = f"{args.tag}_{session_id}_{rec}_{n:05d}_{k}.jpg"
                        cv2.imwrite(os.path.join(args.raw, rec, name), e)
                    n += 1
            else:
                put(view, "NO FACE", 95)
            put(view, f"REC: {rec or '-'}   saved frames: {n}", 30,
                (0, 0, 255) if rec else (200, 200, 200))
            put(view, "[o] open  [c] closed  [s] stop  [q] quit", 60, (255, 255, 255), 0.55)
            cv2.imshow("collect", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            rec = {ord("o"): "open", ord("c"): "closed", ord("s"): None}.get(key, rec)
    cap.release()
    cv2.destroyAllWindows()
    print(f"저장 완료: 프레임 {n}개 (눈 이미지 {n * 2}장) → {args.raw}")


def eye_state(closed_flags):
    a, b = closed_flags
    if a and b:
        return "closed"
    if a or b:
        return "mixed"
    return "open"


def run_infer(args):
    import torch
    from PIL import Image
    from train import CLOSED, build, test_tf

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    model = build(args.model, pretrained=False)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=True))
    model.eval()

    @torch.inference_mode()
    def closed_probs(eyes):
        x = torch.stack([test_tf(Image.fromarray(cv2.cvtColor(e, cv2.COLOR_BGR2RGB)))
                         for e, _ in eyes])
        return torch.softmax(model(x), 1)[:, CLOSED].tolist()  # 눈마다 따로

    cap, live = open_source(args.src)
    start = time.monotonic()
    session = EyeSession(max_gap_s=args.max_gap)
    ema = [0.0, 0.0]
    closed = [False, False]
    snap = session.snapshot()
    boxes, ms_mark, ms_cnn, fps, t_prev = None, 0.0, 0.0, 0.0, time.monotonic()
    log_rows, frame_i = [], 0

    with EyeCropper(video=True) as crop:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_i += 1
            t = frame_time(cap, live, start)
            view = frame.copy()

            if frame_i % args.infer_every == 0:
                t0 = time.perf_counter()
                eyes = crop(frame, t * 1000)
                t1 = time.perf_counter()
                ms_mark = (t1 - t0) * 1000
                if eyes:
                    probs = closed_probs(eyes)
                    ms_cnn = (time.perf_counter() - t1) * 1000
                    for i, p in enumerate(probs):
                        ema[i] = (1 - EMA) * ema[i] + EMA * p
                        if not closed[i] and ema[i] > TH_CLOSE:
                            closed[i] = True
                        elif closed[i] and ema[i] < TH_OPEN:
                            closed[i] = False
                    boxes = [b for _, b in eyes]
                    state = eye_state(closed)
                else:
                    boxes, state = None, "unknown"
                snap = session.update(state, t)
                if snap["event"]:
                    held = snap["last_hold"]
                    log_rows.append({"time_s": round(t, 3), "event": snap["event"],
                                     "held_s": "" if held is None else round(held, 3),
                                     "count": snap["count"]})
                    print(f"[{t:7.2f}s] {snap['event']:8s} held={held} count={snap['count']}")

            if boxes:
                for i, (x1, y1, x2, y2) in enumerate(boxes):
                    color = (0, 0, 255) if closed[i] else (0, 255, 0)
                    cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
            label = {"open": "OPEN", "closed": "CLOSED", "mixed": "ONE EYE",
                     "unknown": "NO FACE"}[snap["state"]]
            ok_mark = " ok!" if snap["elapsed"] >= session.hold_s else ""
            put(view, f"{label}  pL={ema[0]:.2f} pR={ema[1]:.2f}  {snap['elapsed']:.1f}s{ok_mark}", 30)
            done = "  DONE! Take a short break." if snap["completed"] else ""
            put(view, f"Count {snap['count']}/{session.target}{done}", 65, (255, 128, 0), 0.9)
            if snap["needs_open"]:
                put(view, "Open your eyes first", 130)

            now = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now
            put(view, f"{fps:.1f} fps  landmark {ms_mark:.0f}ms  cnn {ms_cnn:.0f}ms  [r] reset [q] quit",
                100, (255, 255, 255), 0.5)
            cv2.imshow("infer", view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                session.reset()
                snap = session.snapshot()
    cap.release()
    cv2.destroyAllWindows()

    if args.log and log_rows:
        with open(args.log, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(log_rows[0]))
            w.writeheader()
            w.writerows(log_rows)
        print(f"동작 기록 저장: {args.log}")
    print(f"최종 성공 {snap['count']}/{session.target}회")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["collect", "infer"])
    p.add_argument("--src", default="0", help="웹캠 번호 또는 영상 파일 경로")
    p.add_argument("--tag", default="p1_noglasses_none_bright",
                   help="수집 조건 태그: 사람_안경_모자후드_조명 (예: p1_glasses_hood_dark)")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--every", type=int, default=3, help="수집: 몇 프레임마다 저장할지")
    p.add_argument("--model", default="resnet18", choices=["cnn", "resnet18", "vgg19_bn"])
    p.add_argument("--ckpt", default="checkpoints/resnet18_s0.pt")
    p.add_argument("--infer-every", type=int, default=1, help="인식: 몇 프레임마다 판정할지")
    p.add_argument("--max-gap", type=float, default=0.5, help="관측이 이 초보다 끊기면 시도 취소")
    p.add_argument("--log", default=None, help="인식: 성공/실패 동작을 저장할 CSV 경로")
    args = p.parse_args()
    run_collect(args) if args.mode == "collect" else run_infer(args)


if __name__ == "__main__":
    main()
