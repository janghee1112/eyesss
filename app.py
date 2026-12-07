"""눈 휴식 프로그램 — Gradio 화면 (내 PC에서만 실행, 외부 공유 링크 없음).

    python app.py                     # 저장소에 들어 있는 models/eye_resnet18.pt 로 실행 (맥은 python3)
    python app.py --model resnet18 --ckpt checkpoints/resnet18_s0.pt   # 직접 학습한 모델로 실행

브라우저가 열리면
    [실시간 웹캠] 카메라를 켜고 눈을 2초 이상 감았다 뜨기를 5번 한다.
    [영상 파일]   처음 보는 영상을 올려 같은 규칙으로 횟수를 센다(데모용).
"""
import argparse
import inspect
import os
import time
from pathlib import Path

# Gradio 사용 통계 전송을 끈다 (gradio 를 불러오기 전에 설정해야 한다)
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import cv2  # noqa: E402
import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

from detector import EyeRestDetector, load_model  # noqa: E402

STATE_KO = {"open": "👀 눈 뜸", "closed": "😌 눈 감음", "mixed": "😉 한쪽 눈만 감음",
            "unknown": "❓ 얼굴을 찾을 수 없음"}
# 안전장치(detector._guard)가 판정을 멈춘 이유별 제목과 안내
REASON_KO = {"far": "📏 너무 멀어요", "angle": "🙂 정면을 봐 주세요"}
REASON_NOTICE = {
    "noface": "얼굴이 보이지 않아요. 카메라 정면을 봐 주세요.",
    "far": "조금 더 가까이 와 주세요. 멀면 눈이 흐려져 잘못 판정할 수 있어요.",
    "angle": "고개를 바로 하고 카메라를 정면으로 봐 주세요. 카메라가 너무 아래에 있으면 눈높이에 맞춰 주세요.",
}
EVENT_KO = {"success": "성공", "complete": "5회 완료", "short": "2초 미만 (세지 않음)",
            "lost": "취소 (얼굴을 놓침)"}
MODEL = None
DEFAULT_CKPT = Path(__file__).resolve().parent / "models" / "eye_resnet18.pt"
# 웹캠 해상도를 낮춰 브라우저 → 서버 전송을 빠르게 한다 (Gradio 6: webcam_options, 5: webcam_constraints)
_CONSTRAINTS = {"video": {"width": {"ideal": 640}, "height": {"ideal": 480}}}
_IMAGE_PARAMS = inspect.signature(gr.Image).parameters
if "webcam_options" in _IMAGE_PARAMS:
    WEBCAM_KW = {"webcam_options": gr.WebcamOptions(mirror=True, constraints=_CONSTRAINTS)}
elif "webcam_constraints" in _IMAGE_PARAMS:
    WEBCAM_KW = {"webcam_constraints": _CONSTRAINTS}
else:
    WEBCAM_KW = {}


STATE_COLOR = {"open": "#2e7d32", "closed": "#c62828", "mixed": "#ef6c00", "unknown": "#616161"}

# 소리 알림: 눈을 감으면 화면을 볼 수 없으므로 소리로 알려 준다.
# 상태판의 data-beep 값이 바뀌면 브라우저가 WebAudio 로 짧은 소리를 낸다(소리 파일 없음).
#   ready    : 두 눈을 2초 이상 감았다 → "띵" (이제 떠도 됨)
#   success  : 1회 성공 → "띵동"
#   complete : 5회 완료 → 짧은 멜로디
#   lost     : 얼굴이 화면 밖으로 나가 시도 취소 → 낮은 "뚜—" (다시 해야 함)
SOUND_JS = """
<script>
// 노트북이 다크 모드여도 이 페이지는 항상 밝은 화면으로 연다 (글자가 안 보이는 문제 방지)
(() => {
  const u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'light') {
    u.searchParams.set('__theme', 'light');
    window.location.replace(u.toString());
  }
})();
(() => {
  let ctx = null, last = null;
  const unlock = () => {
    if (!ctx) ctx = new (window.AudioContext || window.webkitAudioContext)();
    if (ctx.state === 'suspended') ctx.resume();
  };
  // 브라우저는 사용자가 한 번 클릭해야 소리를 허용한다 (카메라·녹화 버튼 클릭이면 충분)
  document.addEventListener('click', unlock, true);
  document.addEventListener('keydown', unlock, true);
  const tone = (freq, start, dur) => {
    const t = ctx.currentTime + start, o = ctx.createOscillator(), g = ctx.createGain();
    o.type = 'sine'; o.frequency.value = freq;
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(0.5, t + 0.02);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    o.connect(g).connect(ctx.destination); o.start(t); o.stop(t + dur + 0.05);
  };
  const SOUNDS = {
    ready: [[880, 0, 0.35]],
    success: [[660, 0, 0.18], [990, 0.18, 0.3]],
    complete: [[523, 0, 0.16], [659, 0.16, 0.16], [784, 0.32, 0.16], [1047, 0.48, 0.5]],
    lost: [[330, 0, 0.25], [220, 0.25, 0.45]],
  };
  setInterval(() => {
    const el = document.querySelector('[data-beep]');
    if (!el) return;
    const v = el.getAttribute('data-beep');
    if (v === last) return;
    const first = last === null;
    last = v;
    if (first || !v || !ctx) return;
    (SOUNDS[v.split('-')[0]] || []).forEach(t => tone(...t));
  }, 80);
})();
</script>
"""


def beep_token(det, info):
    """이번 프레임에 낼 소리를 정해 상태판에 심을 값을 돌려준다(값이 바뀔 때만 소리가 난다)."""
    snap = info["snap"]
    kind = None
    if snap["event"] in ("success", "complete", "lost"):
        kind = snap["event"]
        det["ready_sent"] = False
        if kind == "lost":
            det["lost_until"] = time.monotonic() + NOTICE_SECONDS
    elif snap.get("awaiting_open"):
        det["ready_sent"] = True  # 이미 2초를 채운 시도: 다시 감아도 '띵'을 또 울리지 않는다
    elif snap["state"] == "closed" and snap["elapsed"] >= 2.0 and not det.get("ready_sent"):
        kind = "ready"  # 두 눈이 모두 감긴 채 2초가 지난 순간 한 번만
        det["ready_sent"] = True
    elif snap["elapsed"] == 0:
        det["ready_sent"] = False
    if kind:
        det["beep_seq"] = det.get("beep_seq", 0) + 1
        det["beep"] = f"{kind}-{det['beep_seq']}"
    return det.get("beep", "")


RESET_NOTICE = ("<span style='color:#c62828;font-weight:700'>"
                "🔄 처음부터 다시 시작해요. 눈을 뜬 상태로 정면을 봐 주세요.</span>")
LOST_NOTICE = ("<span style='color:#c62828;font-weight:700'>"
               "⚠️ 얼굴이 화면 밖으로 나가거나 자세가 크게 바뀌어 이번 시도는 취소됐어요. "
               "정면을 보고 눈을 뜬 뒤 다시 해 주세요.</span>")
NOTICE_SECONDS = 3.0


def status_html(info, target=5, beep="", notice=None):
    """크기가 고정된 상태판. 매 프레임 내용만 바뀌고 칸 크기는 그대로라 화면이 출렁이지 않는다."""
    snap = info["snap"]
    count = min(snap["count"], target)
    hold = min(snap["elapsed"] / 2.0, 1.0) * 100
    dots = "".join(f"<span style='display:inline-block;width:28px;height:28px;margin:0 4px;"
                   f"border-radius:50%;background:{'#2e7d32' if i < count else '#e0e0e0'}'></span>"
                   for i in range(target))
    if snap["completed"]:
        msg = "🎉 5회 완료! 잠깐 화면에서 눈을 떼고 쉬어 보세요."
    elif snap["needs_open"]:
        msg = "먼저 눈을 떠 주세요."
    elif snap.get("awaiting_open") and info["state"] == "mixed":
        msg = "한쪽 눈만 떴어요. 두 눈을 모두 뜨면 1회로 세요."
    elif snap.get("awaiting_open"):
        msg = "이미 2초를 채웠어요. 두 눈을 뜨면 1회로 세요."
    elif snap["elapsed"] >= 2:
        msg = "✅ 2초 지났어요. 이제 눈을 떠도 돼요. (띵 소리)"
    elif snap["elapsed"] > 0:
        msg = "그대로 감고 있어요… 소리가 나면 뜨세요."
    elif info["state"] == "mixed":
        msg = "두 눈을 모두 감아야 시간이 흘러요."
    else:
        msg = "두 눈을 감고, 띵 소리가 나면 떠 보세요."
    if notice:  # 리셋 직후 안내는 다음 프레임에 덮이지 않도록 몇 초간 유지한다
        msg = notice
    probs = (f"감음 확률 왼쪽 {info['ema'][0]:.2f} · 오른쪽 {info['ema'][1]:.2f} · 처리 {info['ms']:.0f}ms"
             if info["probs"] else "&nbsp;")
    title = REASON_KO.get(info.get("reason"), STATE_KO[info["state"]])
    return f"""
<div data-beep="{beep}" style="height:320px;box-sizing:border-box;padding:20px;border-radius:16px;
            background:#fafafa;color:#1f2933;border:1px solid #ddd;font-family:sans-serif">
  <div style="height:48px;font-size:32px;font-weight:700;color:{STATE_COLOR[info['state']]}">
    {title}</div>
  <div style="height:44px;margin-top:12px">{dots}
    <span style="font-size:22px;font-weight:700;margin-left:8px;color:#1f2933">{count} / {target}회</span></div>
  <div style="height:22px;margin-top:16px;font-size:16px">감은 시간 {snap['elapsed']:.1f}초 / 2초</div>
  <div style="height:14px;background:#e0e0e0;border-radius:7px;overflow:hidden">
    <div style="height:14px;width:{hold:.0f}%;background:{'#2e7d32' if hold >= 100 else '#c62828'}"></div></div>
  <div style="height:56px;margin-top:16px;font-size:20px">{msg}</div>
  <div style="height:20px;font-size:13px;color:#5f6b76">{probs}</div>
  <div style="height:20px;font-size:13px;color:#5f6b76">{guard_line(info)}</div>
</div>"""


def guard_line(info):
    """안전장치 기준을 맞추기 위한 숫자. 기준을 넘은 값은 빨간색으로 보여 준다."""
    from detector import MAX_PITCH, MAX_ROLL, MAX_YAW, MIN_EYE_PX
    if info.get("eye_px") is None or info.get("pose") is None:
        return "&nbsp;"

    def mark(text, bad):
        return f"<b style='color:#c62828'>{text}</b>" if bad else text

    pitch, yaw, roll = info["pose"]
    return " · ".join([
        mark(f"눈 크기 {info['eye_px']:.0f}px (최소 {MIN_EYE_PX})", info["eye_px"] < MIN_EYE_PX),
        mark(f"위아래 {pitch:+.0f}°", abs(pitch) > MAX_PITCH),
        mark(f"좌우 {yaw:+.0f}°", abs(yaw) > MAX_YAW),
        mark(f"기울기 {roll:+.0f}°", abs(roll) > MAX_ROLL),
    ])


def status_md(info, target=5):
    snap = info["snap"]
    count = min(snap["count"], target)
    bar = "●" * count + "○" * (target - count)
    lines = [f"## {STATE_KO[info['state']]}",
             f"### 진행: {bar}  **{count} / {target}회**"]
    if snap["completed"]:
        lines.append("### 🎉 5회 완료! 잠깐 화면에서 눈을 떼고 쉬어 보세요.")
    elif snap["needs_open"]:
        lines.append("먼저 눈을 떠 주세요. 눈을 뜬 상태에서 시작해요.")
    elif snap["elapsed"] > 0:
        ok = " ✅ 이제 떠도 돼요" if snap["elapsed"] >= 2 else ""
        lines.append(f"감은 시간 **{snap['elapsed']:.1f}초** / 2초{ok}")
    else:
        lines.append("눈을 감고 2초 이상 있다가 떠 보세요.")
    if info["probs"]:
        lines.append(f"<small>감음 확률 왼쪽 {info['ema'][0]:.2f} · 오른쪽 {info['ema'][1]:.2f}"
                     f" · 처리 {info['ms']:.0f}ms</small>")
    return "\n\n".join(lines)


# ---------- 실시간 웹캠 ----------
WEBCAM_MAX_GAP = 1.0  # 브라우저 웹캠은 프레임이 고르게 오지 않아 영상 파일(0.5초)보다 넉넉히 둔다
VIEW_WIDTH = 480      # 눈 인식 사진의 가로 크기(px)
INFER_THREADS = 4     # 사진 2장짜리 작은 계산은 코어를 적게 쓰는 편이 오히려 빠르다
DEBUG = False


# 다크 모드에서도 읽히도록 바탕(밝은 회색)과 글자(진한 회색) 색을 둘 다 지정한다
IDLE_TEXT = ("<span style='color:#c62828;font-weight:700;font-size:22px'>"
             "카메라를 켠 뒤, 카메라 아래 ‘녹음’ 버튼을 눌러 시작하세요.</span>")
IDLE_HTML = ("<div style='height:320px;box-sizing:border-box;padding:20px;border-radius:16px;"
             "background:#fafafa;color:#1f2933;border:1px solid #ddd;font-size:20px'>"
             + IDLE_TEXT +
             "<div style='color:#4a5568;font-size:15px;margin-top:12px'>"
             "소리를 녹음하거나 영상을 저장하지 않아요. 눈 판정을 시작하는 버튼이에요.</div></div>")


def on_frame(frame_rgb, det):
    if frame_rgb is None:
        return gr.skip(), IDLE_HTML, det
    if det is None:
        det = {"engine": EyeRestDetector(MODEL, max_gap_s=WEBCAM_MAX_GAP),
               "start": time.monotonic(), "last": None}
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    t = time.monotonic() - det["start"]
    info = det["engine"].process(bgr, t)
    if DEBUG:
        gap = 0.0 if det["last"] is None else t - det["last"]
        s = info["snap"]
        print(f"[cam] t={t:6.2f} gap={gap:.2f} state={info['state']:7s} "
              f"ema={info['ema'][0]:.2f}/{info['ema'][1]:.2f} elapsed={s['elapsed']:.2f} "
              f"count={s['count']} event={s['event']} ms={info['ms']:.0f}", flush=True)
    det["last"] = t
    view = det["engine"].draw(bgr, info)
    if view.shape[1] > VIEW_WIDTH:  # 브라우저로 돌려보낼 사진은 작게 → 전송이 빨라진다
        view = cv2.resize(view, (VIEW_WIDTH, int(view.shape[0] * VIEW_WIDTH / view.shape[1])),
                          interpolation=cv2.INTER_AREA)
    view = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
    beep = beep_token(det, info)
    now = time.monotonic()
    if now < det.get("notice_until", 0):
        notice = RESET_NOTICE
    elif now < det.get("lost_until", 0):
        notice = LOST_NOTICE
    elif info["state"] == "unknown":
        text = REASON_NOTICE.get(info.get("reason"), REASON_NOTICE["noface"])
        notice = f"<span style='color:#c62828;font-weight:700'>{text}</span>"
    else:
        notice = None
    return view, status_html(info, beep=beep, notice=notice), det


def on_reset(det):
    if det is not None:
        det["engine"].reset()
        det["ready_sent"] = False
        det["notice_until"] = time.monotonic() + NOTICE_SECONDS
    return IDLE_HTML.replace(IDLE_TEXT, RESET_NOTICE), det


# ---------- 영상 파일 ----------
def on_video(path, every):
    if not path:
        return "영상을 올려 주세요.", None, None
    engine = EyeRestDetector(MODEL)
    cap = cv2.VideoCapture(path)
    rows, events, frame_i = [], [], 0
    info = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_i += 1
        if frame_i % every:
            continue
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000  # 영상 속 촬영 시각 기준
        info = engine.process(frame, t)
        p = sum(info["ema"]) / 2 if info["probs"] else None
        rows.append({"시간(초)": round(t, 2), "감음 확률": p})
        ev = info["snap"]["event"]
        if ev:
            held = info["snap"]["last_hold"]
            events.append({"시간(초)": round(t, 2), "결과": EVENT_KO[ev],
                           "감은 시간(초)": "" if held is None else round(held, 2),
                           "누적 횟수": info["snap"]["count"]})
    cap.release()
    engine.close()
    if info is None:
        return "영상을 읽지 못했어요.", None, None
    count = min(info["snap"]["count"], 5)
    summary = (f"## 결과: **{count} / 5회** 성공\n\n"
               f"분석한 프레임 {len(rows)}개 · 얼굴을 못 찾은 프레임 "
               f"{sum(r['감음 확률'] is None for r in rows)}개")
    curve = pd.DataFrame([r for r in rows if r["감음 확률"] is not None])
    table = pd.DataFrame(events or [{"시간(초)": "", "결과": "기록된 동작 없음",
                                     "감은 시간(초)": "", "누적 횟수": 0}])
    return summary, curve, table


def build_ui(blocks_kw=None):
    with gr.Blocks(title="눈 휴식 프로그램", **(blocks_kw or {})) as demo:
        gr.Markdown("# 👁️ 눈 휴식 프로그램\n눈을 **2초 이상 감았다 뜨기**를 **5회** 하면 완료예요. "
                    "영상은 저장하지 않고 이 컴퓨터 안에서만 처리해요.")
        with gr.Tab("실시간 웹캠"):
            det = gr.State(None)
            # 카메라 · 눈 인식(횟수 1/5 표시) · 상태판을 한 줄에 두어 스크롤 없이 한눈에 보이게 한다
            with gr.Row(equal_height=False):
                with gr.Column(scale=1, min_width=260):
                    cam = gr.Image(sources=["webcam"], streaming=True,
                                   label="카메라 (켠 뒤 아래 ‘녹음’ 버튼으로 시작)",
                                   type="numpy", **WEBCAM_KW)
                with gr.Column(scale=1, min_width=260):
                    view = gr.Image(label="눈 인식 (초록 = 뜸, 빨강 = 감음)", type="numpy",
                                    interactive=False, format="jpeg")
                with gr.Column(scale=1, min_width=300):
                    status = gr.HTML(IDLE_HTML)
                    reset = gr.Button("처음부터 다시")
                    gr.Markdown("🔊 소리를 켜 두세요. 두 눈을 2초 감으면 **띵**, "
                                "성공하면 **띵동**, 5회면 멜로디, 얼굴이 화면 밖으로 나가 취소되면 **뚜—** 소리가 나요.")
            # 상태판은 칸 크기가 고정이라 글자가 바뀌어도 화면이 출렁이지 않는다
            cam.stream(on_frame, [cam, det], [view, status, det], stream_every=0.1,
                       show_progress="hidden")
            reset.click(on_reset, [det], [status, det])
        with gr.Tab("영상 파일 (데모)"):
            with gr.Row():
                video = gr.Video(label="처음 보는 영상 올리기", sources=["upload"])
                with gr.Column():
                    every = gr.Slider(1, 5, value=2, step=1, label="몇 프레임마다 판정할지 (클수록 빠름)")
                    run = gr.Button("분석하기", variant="primary")
                    summary = gr.Markdown()
            curve = gr.LinePlot(x="시간(초)", y="감음 확률", y_lim=[0, 1], label="시간별 감음 확률")
            table = gr.Dataframe(label="동작 기록")
            run.click(on_video, [video, every], [summary, curve, table])
    return demo


def main():
    global MODEL
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="resnet18", choices=["cnn", "resnet18", "vgg19_bn"])
    p.add_argument("--ckpt", default=str(DEFAULT_CKPT),
                   help="모델 파일 (기본: 저장소의 models/eye_resnet18.pt)")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--debug", action="store_true", help="웹캠 프레임마다 간격·상태를 터미널에 출력")
    args = p.parse_args()
    global DEBUG
    DEBUG = args.debug
    if not Path(args.ckpt).exists():
        raise SystemExit(f"모델 파일이 없어요: {args.ckpt}\n저장소를 최신으로 받았는지(git pull) 확인해 주세요.")
    import torch
    torch.set_num_threads(INFER_THREADS)
    MODEL = load_model(args.model, args.ckpt)
    # 소리 스크립트(head)를 넣는 곳이 Gradio 버전마다 다르다: 6 은 launch(), 5 이하는 Blocks()
    if "head" in inspect.signature(gr.Blocks.launch).parameters:
        demo, launch_kw = build_ui(), {"head": SOUND_JS}
    else:
        demo, launch_kw = build_ui({"head": SOUND_JS}), {}
    # 내 PC 에서만 열린다. share=True(외부 공유 링크)는 쓰지 않는다.
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=True, **launch_kw)


if __name__ == "__main__":
    main()
