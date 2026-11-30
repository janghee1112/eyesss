"""In-memory, CPU-only Mac webcam inference using the trained single-eye ResNet-18."""
import ctypes
import io
import math
import subprocess
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image
from torchvision.models import resnet18

from compare import ROOT, eye_image_pixels, normalize_photos
from scripts.prepare_crops import eye_strip
from upper_eye_locator import TEMPLATES, UpperEyeLocator

MODEL = ROOT / "models/eye_resnet18_final.pt"
WINK_HEAD = ROOT / "models/eye_resnet18_wink_head.pt"
LOWER_FACE_HEAD = ROOT / "models/eye_resnet18_lower_face_head.pt"
LOCATION_HINTS = {
    -1: "얼굴을 다시 확인하고 있어요.",
    0: "얼굴이 카메라 안에 보이도록 해주세요.",
    2: "화면에 한 사람만 나오도록 해주세요.",
    3: "양쪽 눈이 모두 보이도록 해주세요.",
    4: "얼굴을 카메라 정면으로 돌려주세요.",
}


def unknown(reason):
    return dict(state="unknown", left=None, right=None, reason=reason, locator="unknown")


def eye_detail_visible(image, coords):
    """Reject uniform or very low-contrast material where an eye was proposed."""
    ax, ay, bx, by = coords
    span = math.hypot((bx - ax) * image.width, (by - ay) * image.height)
    if span < 20:
        return False
    for nx, ny in ((ax, ay), (bx, by)):
        x, y = nx * image.width, ny * image.height
        half_w, half_h = 0.18 * span, 0.07 * span
        patch = (round(x - half_w), round(y - half_h), round(x + half_w) + 1, round(y + half_h) + 1)
        if patch[0] < 0 or patch[1] < 0 or patch[2] > image.width or patch[3] > image.height:
            return False
        low, high = np.percentile(np.asarray(image.crop(patch).convert("L")), [5, 95])
        if high - low < 12:
            return False
    return True


def binocular_state(left, right):
    if left >= 0.5 and right >= 0.5:
        return "closed"
    if left < 0.5 and right < 0.5:
        return "open"
    return "mixed"


def decode_camera_jpeg(jpeg):
    try:
        with Image.open(io.BytesIO(jpeg)) as source:
            if source.format != "JPEG" or source.width * source.height > 4096 * 2160:
                raise ValueError("지원하지 않는 카메라 프레임입니다.")
            return source.convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("JPEG 프레임을 읽을 수 없습니다.") from exc


def eye_pair_pixels(image, coords):
    strip = eye_strip(image, coords)
    if strip is None:
        return None
    mid = strip.width // 2
    return [eye_image_pixels(strip.crop((x0, 0, x1, strip.height)))
            for x0, x1 in ((0, mid), (mid, strip.width))]


class EyeClassifier:
    def __init__(self, *, head_path=WINK_HEAD, fallback_head_path=LOWER_FACE_HEAD):
        self.net = resnet18(weights=None, num_classes=2)
        self.net.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
        if head_path is not None:
            self.net.fc.load_state_dict(torch.load(head_path, map_location="cpu", weights_only=True))
        self.net.eval()
        self.features = torch.nn.Sequential(*list(self.net.children())[:-1], torch.nn.Flatten(1)).eval()
        self.lower_face_head = None
        if fallback_head_path is not None:
            self.lower_face_head = deepcopy(self.net.fc)
            self.lower_face_head.load_state_dict(torch.load(fallback_head_path, map_location="cpu", weights_only=True))
        self.upper_eyes = UpperEyeLocator() if TEMPLATES.is_file() else None
        torch.set_num_threads(2)
        self._build = TemporaryDirectory(prefix="eye-rest-vision-")
        try:
            folder = Path(self._build.name)
            library = folder / "locate_eyes.dylib"
            subprocess.run([
                "clang", "-dynamiclib", "-fobjc-arc", "-O2", "-DEYE_LIVE",
                f"-fmodules-cache-path={folder / 'modules'}",
                "-framework", "Vision", "-framework", "Foundation",
                str(ROOT / "scripts/locate_eyes.m"), "-o", str(library),
            ], check=True)
            self._lib = ctypes.CDLL(str(library))
            self._locate = self._lib.locateEyesInJPEG
            self._locate.argtypes = (ctypes.c_char_p, ctypes.c_size_t,
                                      ctypes.POINTER(ctypes.c_double))
            self._locate.restype = ctypes.c_int
            self._face_box = self._lib.faceBoxInJPEG
            self._face_box.argtypes = self._locate.argtypes
            self._face_box.restype = ctypes.c_int
        except Exception:
            self.close()
            raise

    def close(self):
        self._build.cleanup()

    def mask_face_box(self, jpeg):
        box = (ctypes.c_double * 4)()
        status = self._face_box(jpeg, len(jpeg), box)
        return status, tuple(box) if status == 1 else None

    def locate(self, jpeg, image, *, face_proposal=None):
        """Return normalized eye centers, their source, and a rejection reason."""
        points = (ctypes.c_double * 4)()
        status = self._locate(jpeg, len(jpeg), points)
        if status not in (0, 1):
            return None, "unknown", LOCATION_HINTS[status]
        box_status, box = self.mask_face_box(jpeg) if face_proposal is None else face_proposal
        if box_status == 2:
            return None, "unknown", LOCATION_HINTS[2]
        if status == 1:
            coords, route = tuple(points), "vision"
        else:
            if box is None:
                return None, "unknown", LOCATION_HINTS[box_status]
            if self.upper_eyes is None:
                return None, "unknown", LOCATION_HINTS[3]
            coords, route = self.upper_eyes.locate(image, box), "upper_face"
        if coords is None or not eye_detail_visible(image, coords):
            return None, "unknown", LOCATION_HINTS[3]
        return coords, route, ""

    def _frame_eyes(self, jpeg: bytes):
        image = decode_camera_jpeg(jpeg)
        coords, route, reason = self.locate(jpeg, image)
        if coords is None:
            return None, route, reason
        eyes = eye_pair_pixels(image, coords)
        if eyes is None:
            return None, "unknown", "카메라 가운데에서 양쪽 눈을 보여주세요."
        return normalize_photos(eyes), route, ""

    def eye_inputs(self, jpeg: bytes):
        """Return the same normalized eye pixels used by the demo to training callers."""
        eyes, _, reason = self._frame_eyes(jpeg)
        return eyes, reason

    @torch.inference_mode()
    def classify(self, jpeg: bytes):
        eyes, route, reason = self._frame_eyes(jpeg)
        if eyes is None:
            return unknown(reason)
        if route == "upper_face" and self.lower_face_head is not None:
            logits = self.lower_face_head(self.features(eyes))
        else:
            logits = self.net(eyes)
        left, right = logits.softmax(1)[:, 1].tolist()
        return dict(state=binocular_state(left, right), left=left, right=right, reason="", locator=route)
