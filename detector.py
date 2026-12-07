"""프레임 하나를 받아 눈 상태를 판정하고 횟수를 세는 공통 엔진 (Gradio 화면용).

    det = EyeRestDetector("resnet18", "checkpoints/resnet18_s0.pt")
    info = det.process(frame_bgr, t_seconds)
    info["state"], info["probs"], info["boxes"], info["snap"]  # snap = session.py 의 상태 사전
"""
import time

import cv2
import torch
from PIL import Image

from eye_crop import EyeCropper
from session import EyeSession
from train import CLOSED, build, test_tf

TH_CLOSE = 0.6  # 눈별 이동평균 감음 확률이 이 값을 넘으면 감음
TH_OPEN = 0.4   # 이 값 아래로 내려가야 다시 뜸
EMA = 0.5       # 이동평균에서 새 값의 비중


def load_model(name, ckpt):
    model = build(name, pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return model.eval()


class EyeRestDetector:
    def __init__(self, model, max_gap_s=0.5, video=True):
        self.model = model
        self.crop = EyeCropper(video=video)
        self.session = EyeSession(max_gap_s=max_gap_s)
        self.ema = [0.0, 0.0]
        self.closed = [False, False]
        self.ms = 0.0

    @torch.inference_mode()
    def _closed_probs(self, eyes):
        x = torch.stack([test_tf(Image.fromarray(cv2.cvtColor(e, cv2.COLOR_BGR2RGB)))
                         for e, _ in eyes])
        return torch.softmax(self.model(x), 1)[:, CLOSED].tolist()

    def process(self, frame_bgr, t):
        t0 = time.perf_counter()
        eyes = self.crop(frame_bgr, t * 1000)
        boxes, probs = None, None
        if eyes:
            probs = self._closed_probs(eyes)
            for i, p in enumerate(probs):
                self.ema[i] = (1 - EMA) * self.ema[i] + EMA * p
                if not self.closed[i] and self.ema[i] > TH_CLOSE:
                    self.closed[i] = True
                elif self.closed[i] and self.ema[i] < TH_OPEN:
                    self.closed[i] = False
            boxes = [b for _, b in eyes]
            a, b = self.closed
            state = "closed" if a and b else ("mixed" if a or b else "open")
        else:
            state = "unknown"
        snap = self.session.update(state, t)
        self.ms = (time.perf_counter() - t0) * 1000
        return {"state": state, "probs": probs, "ema": list(self.ema), "boxes": boxes,
                "closed": list(self.closed), "snap": snap, "ms": self.ms}

    def draw(self, frame_bgr, info, target=5):
        """눈 상자와 성공 횟수(예: 1/5)를 그린다. 자세한 한글 안내는 화면 옆 상태판에서 보여 준다."""
        out = frame_bgr.copy()
        for i, box in enumerate(info["boxes"] or []):
            color = (0, 0, 255) if info["closed"][i] else (0, 200, 0)
            cv2.rectangle(out, box[:2], box[2:], color, 3)
        snap = info["snap"]
        h, w = out.shape[:2]
        scale = max(w / 640, 0.6)
        text = f"{min(snap['count'], target)}/{target}"
        if snap["completed"]:
            text += " DONE!"
        org = (int(16 * scale), int(64 * scale))
        cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 1.8 * scale, (0, 0, 0), int(10 * scale))
        cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 1.8 * scale, (255, 255, 255), int(4 * scale))
        if snap["elapsed"] > 0:  # 감고 있는 동안 2초 막대 (영어 글꼴만 되므로 막대로 보여 준다)
            fill = min(snap["elapsed"] / 2.0, 1.0)
            x0, y0, x1 = int(16 * scale), int(84 * scale), int(216 * scale)
            cv2.rectangle(out, (x0, y0), (x1, y0 + int(16 * scale)), (60, 60, 60), -1)
            cv2.rectangle(out, (x0, y0), (x0 + int((x1 - x0) * fill), y0 + int(16 * scale)),
                          (0, 200, 0) if fill >= 1 else (0, 0, 255), -1)
        return out

    def reset(self):
        self.session.reset()
        self.ema = [0.0, 0.0]
        self.closed = [False, False]

    def close(self):
        self.crop.close()
