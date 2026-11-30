"""프레임에서 양쪽 눈을 잘라내는 공통 모듈 (MediaPipe Face Landmarker).

데이터 수집(camera.py collect, extract_video.py)과 실시간 인식(camera.py infer)이
모두 이 클래스 하나만 쓴다. 그래야 학습 이미지와 실제 입력이 같은 방식으로 만들어진다.
얼굴 랜드마크는 '어디를 자를지'에만 쓰고, 뜸/감음 판단은 CNN이 한다.
"""
from pathlib import Path

import cv2
import mediapipe as mp

MODEL = Path(__file__).resolve().parent / "models" / "face_landmarker_v1.task"

# Face Landmarker 478점 중 눈 윤곽 8점 (화면 왼쪽 눈 / 화면 오른쪽 눈)
IMAGE_LEFT_EYE = [33, 133, 159, 145, 160, 144, 158, 153]
IMAGE_RIGHT_EYE = [362, 263, 386, 374, 385, 380, 387, 373]


class EyeCropper:
    """eyes = cropper(frame_bgr, timestamp_ms) → [(눈 이미지, (x1, y1, x2, y2)), (…)] 또는 None.

    video=True: 연속 프레임용(추적 사용, 시각이 단조 증가해야 함).
    margin: 눈 가로 길이에 더할 여유 비율 (0.6 → 가로의 1.6배 정사각형).
    """

    def __init__(self, video=True, margin=0.6):
        vision = mp.tasks.vision
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
            num_faces=1,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        self.video = video
        self.margin = margin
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
        if not result.face_landmarks:
            return None

        h, w = frame_bgr.shape[:2]
        lm = result.face_landmarks[0]
        eyes = []
        for idx in (IMAGE_LEFT_EYE, IMAGE_RIGHT_EYE):
            xs = [lm[i].x * w for i in idx]
            ys = [lm[i].y * h for i in idx]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            s = (max(xs) - min(xs)) * (1 + self.margin) / 2
            x1, y1 = int(max(cx - s, 0)), int(max(cy - s, 0))
            x2, y2 = int(min(cx + s, w)), int(min(cy + s, h))
            if x2 - x1 < 8 or y2 - y1 < 8:  # 너무 작거나 화면 밖이면 신뢰하지 않음
                return None
            eyes.append((frame_bgr[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)))
        return eyes

    def close(self):
        self.landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
