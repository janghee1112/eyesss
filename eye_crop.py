"""프레임에서 양쪽 눈을 잘라내는 공통 모듈 (MediaPipe Face Landmarker).

데이터 수집(camera.py collect, extract_video.py)과 실시간 인식(camera.py infer)이
모두 이 클래스 하나만 쓴다. 그래야 학습 이미지와 실제 입력이 같은 방식으로 만들어진다.
얼굴 랜드마크는 '어디를 자를지'에만 쓰고, 뜸/감음 판단은 CNN이 한다.

기울기 보정(align=True, 기본): 고개를 옆으로 기울이면 두 눈을 잇는 선이 비스듬해진다.
그 각도만큼 반대로 돌려서 자르므로, 모델은 늘 학습 때처럼 수평인 눈을 받는다.
align=False 는 예전 방식(화면 기준 똑바른 네모)으로, 1차 데이터를 그대로 재현할 때만 쓴다.
"""
import math
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

MODEL = Path(__file__).resolve().parent / "models" / "face_landmarker_v1.task"

# Face Landmarker 478점 중 눈 윤곽 8점 (화면 왼쪽 눈 / 화면 오른쪽 눈)
IMAGE_LEFT_EYE = [33, 133, 159, 145, 160, 144, 158, 153]
IMAGE_RIGHT_EYE = [362, 263, 386, 374, 385, 380, 387, 373]


class EyeCropper:
    """eyes = cropper(frame_bgr, timestamp_ms) → [(눈 이미지, (x1, y1, x2, y2)), (…)] 또는 None.

    video=True: 연속 프레임용(추적 사용, 시각이 단조 증가해야 함).
    margin: 눈 가로 길이에 더할 여유 비율 (0.6 → 가로의 1.6배 정사각형).
    align: 두 눈을 잇는 선이 수평이 되도록 돌려서 자른다.

    부르고 나면 다음 값도 채워진다 (얼굴을 못 찾으면 None).
        pose    (위아래, 좌우, 기울기) 머리 각도(도). MediaPipe 얼굴 변환 행렬에서 계산
        eye_px  두 눈 중 작은 쪽의 가로 길이(픽셀). 작을수록 멀리 있다
        quads   눈마다 실제로 자른 영역의 네 꼭짓점 (화면 표시용)
    """

    def __init__(self, video=True, margin=0.6, blendshapes=False, align=True):
        vision = mp.tasks.vision
        options = vision.FaceLandmarkerOptions(
            # 경로 대신 내용을 넘긴다: MediaPipe 가 Windows 한글 경로의 파일을 열지 못하기 때문
            base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL.read_bytes()),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
            num_faces=1,
            output_face_blendshapes=blendshapes,
            output_facial_transformation_matrixes=True,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        self.video = video
        self.margin = margin
        self.blendshapes = blendshapes
        self.align = align
        self.blink = None  # blendshapes=True 일 때 마지막 프레임의 (왼눈, 오른눈) 감음 계수
        self.pose = self.eye_px = self.quads = None
        self._last_ts = -1

    def __call__(self, frame_bgr, timestamp_ms=0):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self.video:
            ts = max(int(timestamp_ms), self._last_ts + 1)  # VIDEO 모드는 시각이 늘 증가해야 함
            self._last_ts = ts
            result = self.landmarker.detect_for_video(image, ts)
        else:
            result = self.landmarker.detect(image)
        self.blink = self.pose = self.eye_px = self.quads = None
        if not result.face_landmarks:
            return None
        if self.blendshapes and result.face_blendshapes:
            coeff = {c.category_name: float(c.score) for c in result.face_blendshapes[0]}
            self.blink = (coeff["eyeBlinkLeft"], coeff["eyeBlinkRight"])
        if result.facial_transformation_matrixes:
            rot = np.asarray(result.facial_transformation_matrixes[0])[:3, :3]
            self.pose = tuple(float(a) for a in cv2.RQDecomp3x3(rot)[0])  # (위아래, 좌우, 기울기)

        h, w = frame_bgr.shape[:2]
        lm = result.face_landmarks[0]
        pts = [np.array([[lm[i].x * w, lm[i].y * h] for i in idx]) for idx in (IMAGE_LEFT_EYE, IMAGE_RIGHT_EYE)]
        if self.align:
            return self._crop_aligned(frame_bgr, pts)
        eyes, widths = [], []
        for p in pts:
            xs, ys = p[:, 0], p[:, 1]
            cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
            widths.append(xs.max() - xs.min())
            s = widths[-1] * (1 + self.margin) / 2
            x1, y1 = int(max(cx - s, 0)), int(max(cy - s, 0))
            x2, y2 = int(min(cx + s, w)), int(min(cy + s, h))
            if x2 - x1 < 8 or y2 - y1 < 8:  # 너무 작거나 화면 밖이면 신뢰하지 않음
                return None
            eyes.append((frame_bgr[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)))
        self.eye_px = float(min(widths))
        self.quads = [np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]) for _, b in eyes]
        return eyes

    def _crop_aligned(self, frame_bgr, pts):
        h, w = frame_bgr.shape[:2]
        if any((p[:, 0] < 0).any() or (p[:, 0] >= w).any() or (p[:, 1] < 0).any() or (p[:, 1] >= h).any()
               for p in pts):
            return None  # 눈이 화면 밖으로 걸쳐 있으면 신뢰하지 않음
        # 화면 왼쪽 눈 중심 → 화면 오른쪽 눈 중심 선의 기울기. 이만큼 반대로 돌리면 수평이 된다
        (lx, ly), (rx, ry) = [(p.min(0) + p.max(0)) / 2 for p in pts]
        angle = math.degrees(math.atan2(ry - ly, rx - lx))
        eyes, quads, widths = [], [], []
        for p in pts:
            center = (p.min(0) + p.max(0)) / 2
            M = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), angle, 1.0)
            q = p @ M[:, :2].T + M[:, 2]  # 돌린 뒤의 눈 윤곽 점
            cx, cy = (q.min(0) + q.max(0)) / 2
            widths.append(q[:, 0].max() - q[:, 0].min())
            s = widths[-1] * (1 + self.margin) / 2
            side = int(round(2 * s))
            if side < 8:  # 너무 작으면 신뢰하지 않음
                return None
            M[:, 2] -= (cx - s, cy - s)  # 자를 네모의 왼쪽 위가 (0, 0)이 되도록 옮긴다
            img = cv2.warpAffine(frame_bgr, M, (side, side), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
            # 자른 네모의 네 꼭짓점을 원래 화면 좌표로 되돌린다 (표시용)
            inv = cv2.invertAffineTransform(M)
            corners = np.array([[0, 0], [side, 0], [side, side], [0, side]], dtype=float)
            quad = corners @ inv[:, :2].T + inv[:, 2]
            x1, y1 = np.clip(quad.min(0), 0, [w, h]).astype(int)
            x2, y2 = np.clip(quad.max(0), 0, [w, h]).astype(int)
            eyes.append((img, (int(x1), int(y1), int(x2), int(y2))))
            quads.append(quad.round().astype(int))
        self.eye_px = float(min(widths))
        self.quads = quads
        return eyes

    def close(self):
        self.landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
