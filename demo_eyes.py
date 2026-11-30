"""Live routing for the validated mask and multiple-crop classifiers."""
import base64
from collections import Counter, OrderedDict
import ctypes
from dataclasses import dataclass, field
import hashlib
import io
import json
from pathlib import Path
import select
import subprocess
from time import monotonic

import numpy as np
from PIL import Image
import torch

from eye_corrections import (
    GLARE_COVERAGE_LIMIT, MaskTrack, eyes_inside, glare_coverage,
    glasses_closure_is_uncertain, glasses_contours_show_wink, mask_face_candidates, masked_centers,
)
from eye_landmarks import BACKBONE_WEIGHTS, EyeLandmarker, FRAME_SIZE, decode_heatmaps, eye_centers, image_batch
from glasses_detection import GlassesTrack, upper_face_pixels
from live_eyes import (
    EyeClassifier, LOCATION_HINTS, ROOT, binocular_state, decode_camera_jpeg,
    eye_detail_visible, eye_pair_pixels, normalize_photos, unknown,
)


CROP_OFFSETS = ((0, -.038), (0, .038), (-.027, 0), (.027, 0))
ROTATIONS = {90: Image.Transpose.ROTATE_90, -90: Image.Transpose.ROTATE_270}
PROBE_FRAMES = 7


class MaskDetector:
    def __init__(self, work_dir):
        work_dir = Path(work_dir)
        assets = ROOT / "models/mask"
        executable = work_dir / "mask_detector"
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(assets / "MaskModel.mlmodel"),
                        str(work_dir)], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["swiftc", "-O", "-module-cache-path", str(work_dir / "modules"),
                        str(ROOT / "scripts/mask_probe.swift"), "-o", str(executable)], check=True)
        self.process = subprocess.Popen(
            [str(executable), str(work_dir / "MaskModel.mlmodelc"), str(assets / "anchors.json"),
             "--jpeg-pipe"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        try:
            if self.response(timeout=10) != b"ready":
                raise RuntimeError("마스크 검출기를 시작할 수 없습니다.")
        except BaseException:
            self.close()
            raise

    def response(self, *, timeout=2):
        if not select.select([self.process.stdout], [], [], timeout)[0]:
            raise RuntimeError("마스크 검출기 응답이 지연됐습니다.")
        line = self.process.stdout.readline().strip()
        if not line:
            raise RuntimeError("마스크 검출기가 종료됐습니다.")
        return line

    def detect(self, jpeg):
        self.process.stdin.write(base64.b64encode(jpeg) + b"\n")
        self.process.stdin.flush()
        return json.loads(self.response())["hits"]

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()


def mask_matches_face(proposal, detections):
    status, box = proposal
    return status == 1 and bool(mask_face_candidates((box,), detections))

def nearby_eye_pixels(image, coords, *, face_box=None, span=None):
    points = np.asarray(coords).reshape(2, 2)
    size = np.asarray(image.size)
    if span is None:
        span = np.linalg.norm((points[1] - points[0]) * size)
    for offset in CROP_OFFSETS:
        shift = np.asarray(offset) * span / size
        moved = points + shift
        if face_box is not None and not eyes_inside(moved, face_box):
            continue
        eyes = eye_pair_pixels(image, moved.ravel())
        if eyes is not None:
            yield from eyes


def recentered_bare_eye_pixels(image, coords):
    size = np.asarray(image.size)
    centers = np.asarray(coords).reshape(2, 2) * size
    axis = centers[1] - centers[0]
    down = np.array((-axis[1], axis[0]))
    # The bare-face eye centers in the crop audit were above and inside the lids.
    shifted = (centers + np.stack((-.04 * axis, .04 * axis)) + .025 * down) / size
    shifted = shifted.ravel()
    photos = eye_pair_pixels(image, shifted)
    if photos is None:
        return None
    photos.extend(nearby_eye_pixels(image, shifted))
    return photos if len(photos) == 2 * (1 + len(CROP_OFFSETS)) else None


def eye_closure_scores(crop_logits):
    if len(crop_logits) == 1 + len(CROP_OFFSETS):
        # Compare the two class scores within each crop, then trim extremes per eye.
        margins = crop_logits[..., 1] - crop_logits[..., 0]
        central_margins = margins.sort(dim=0).values[1:-1]
        return central_margins.mean(dim=0).sigmoid().tolist()
    return crop_logits.mean(dim=0).softmax(dim=-1)[:, 1].tolist()


@dataclass
class LocatedEyes:
    image: Image.Image
    coords: tuple | None
    route: str
    reason: str
    masked: bool
    jpeg: bytes | None = None
    mask_box: tuple | None = None
    nearby_span: float | None = None
    face_box: tuple | None = None
    scoped_mask_coords: tuple | None = None


@dataclass
class Direction:
    selected: int | None = None
    frames: int = 0
    misses: int = 0
    evidence: Counter = field(default_factory=Counter)
    masks: dict = field(default_factory=dict)
    glasses: GlassesTrack = field(default_factory=GlassesTrack)

    def choose(self, corrected, candidates):
        if self.selected is not None:
            self.misses = 0 if corrected.coords is not None else self.misses + 1
            if self.misses >= 12:
                self.selected = None
                self.frames = self.misses = 0
                self.evidence.clear()
            return corrected

        self.frames += 1
        if corrected.coords is not None:
            self.evidence[0] += 1
        else:
            for degrees, candidate in candidates.items():
                if candidate.masked and candidate.coords is not None:
                    self.evidence[degrees] += 1
        if self.evidence[0] >= 4:
            self.selected = 0
        elif self.frames >= PROBE_FRAMES:
            ranked = self.evidence.most_common(2)
            if ranked and ranked[0][1] >= 4 and (len(ranked) == 1 or ranked[0][1] > ranked[1][1]):
                self.selected = ranked[0][0]
            else:
                self.selected = 0
        return candidates.get(self.selected, corrected)


class DemoEyeClassifier(EyeClassifier):
    def __init__(self):
        self.mask_detector = None
        super().__init__()
        try:
            self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
            self.features.to(self.device)
            self.bare_head = self.load_head("eye_resnet18_bare_classroom_head.pt")
            self.mask_head = self.load_head("mask_live_head.pt")
            self.mask_jitter_head = self.load_head("mask_jitter_head.pt")
            self.glasses_head = self.load_head("eye_resnet18_glasses_reflection_head.pt")
            frame = (ctypes.c_char_p, ctypes.c_size_t)
            doubles = ctypes.POINTER(ctypes.c_double)
            self._face_candidates = self._lib.faceCandidatesInJPEG
            self._face_candidates.argtypes = (*frame, doubles, ctypes.c_int)
            self._face_candidates.restype = ctypes.c_int
            self._scoped_eyes = self._lib.eyesInFaceJPEG
            self._scoped_eyes.argtypes = (*frame, doubles, doubles)
            self._scoped_eyes.restype = ctypes.c_int
            self._apertures = self._lib.eyeAperturesInJPEG
            self._apertures.argtypes = (*frame, ctypes.c_int, ctypes.c_int, doubles)
            self._apertures.restype = ctypes.c_int
            self.eye_landmarks = EyeLandmarker().eval().to(self.device)
            weights = torch.load(ROOT / "models/resnet18_landmark_head.pt",
                                 map_location="cpu", weights_only=True)
            self.eye_landmarks.projections.load_state_dict(weights["projections"])
            self.eye_landmarks.fusion.load_state_dict(weights["fusion"])
            wear = torch.load(ROOT / "models/glasses_wear_resnet18.pt",
                              map_location="cpu", weights_only=True)
            if hashlib.sha256(BACKBONE_WEIGHTS.read_bytes()).hexdigest() != wear["backbone_sha256"]:
                raise ValueError("안경 착용 분류기의 특징 추출 가중치가 일치하지 않습니다.")
            self.glasses_wear_head = torch.nn.Linear(512, 1).eval().to(self.device)
            self.glasses_wear_head.load_state_dict(wear["head"])
            self.glasses_threshold = wear["threshold"]
            self.directions = OrderedDict()
            self.mask_detector = MaskDetector(self._build.name)
            with torch.inference_mode():
                self.features(torch.zeros((10, 3, 80, 192), device=self.device))
                self.features(torch.zeros((2, 3, 80, 192), device=self.device))
                self.eye_landmarks(torch.zeros((1, 3, 288, 160), device=self.device))
                self.eye_landmarks.encoder(torch.zeros((1, 3, 112, 160), device=self.device))
        except BaseException:
            self.close()
            raise

    @staticmethod
    def load_head(filename):
        head = torch.nn.Linear(512, 2).eval()
        head.load_state_dict(torch.load(ROOT / "models" / filename, map_location="cpu", weights_only=True))
        return head

    def close(self):
        try:
            if self.mask_detector is not None:
                self.mask_detector.close()
                self.mask_detector = None
        finally:
            super().close()

    def face_candidates(self, jpeg):
        capacity = 12
        boxes = (ctypes.c_double * (4 * capacity))()
        count = self._face_candidates(jpeg, len(jpeg), boxes, capacity)
        return [tuple(boxes[i:i + 4]) for i in range(0, 4 * count, 4)] if 0 < count <= capacity else []

    def scoped_eye_geometry(self, jpeg, box):
        target = (ctypes.c_double * 4)(*box)
        result = (ctypes.c_double * 10)()
        if not self._scoped_eyes(jpeg, len(jpeg), target, result):
            return None
        pair = np.array(result[:]).reshape(2, 5)
        return pair[pair[:, 0].argsort()]

    def locate_frame(self, jpeg, image, track=None, captured_at=None):
        if track is None:
            track = MaskTrack()
        if captured_at is None:
            captured_at = monotonic()
        proposal = self.mask_face_box(jpeg)
        coords, route, reason = self.locate(jpeg, image, face_proposal=proposal)
        status, face = proposal
        hits = self.mask_detector.detect(jpeg) if status in (1, 2) else ()
        faces = (face,) if status == 1 else ()
        if status == 2 and (track.last_box is not None or any(hit["label"] == "mask" for hit in hits)):
            faces = self.face_candidates(jpeg)
        box = track.select_face(faces, hits, captured_at)
        if box is None:
            return LocatedEyes(image, coords, route, reason, False, jpeg, face_box=face)
        if coords is None and reason == LOCATION_HINTS[3] and mask_matches_face(proposal, hits):
            heatmaps = self.eye_landmarks(image_batch([image]).to(self.device))
            centers = eye_centers(decode_heatmaps(heatmaps)[0])
            suggested = tuple((centers / FRAME_SIZE).ravel())
            if eyes_inside(suggested, box) and eye_detail_visible(image, suggested):
                coords, route, reason = suggested, "resnet18_landmarks", ""
        geometry = self.scoped_eye_geometry(jpeg, box)
        scoped_coords = None if geometry is None else tuple(geometry[:, :2].ravel())
        # A very near face may be clipped at the forehead. Keep its existing
        # eye pair available as a fallback when the scoped crop is invalid.
        if box[2] > .38 and route in ("vision", "upper_face") and eyes_inside(coords, box):
            track.reset_centers()
            return LocatedEyes(image, coords, route, "", True, jpeg, box, face_box=box,
                               scoped_mask_coords=scoped_coords)
        corrected, nearby_span = masked_centers(geometry, coords, box, image.size, track, captured_at)
        if nearby_span is not None and not eye_detail_visible(image, corrected):
            corrected, nearby_span = scoped_coords, None
        if corrected is None or not eye_detail_visible(image, corrected):
            track.reset_centers()
            return LocatedEyes(image, None, "unknown", LOCATION_HINTS[3], True, jpeg, box, face_box=box)
        source = route if corrected == coords else "mask_face"
        return LocatedEyes(image, corrected, source, "", True, jpeg, box, nearby_span, face_box=box,
                           scoped_mask_coords=scoped_coords)

    def rotate_frame(self, image, degrees, track, captured_at):
        rotated = image.transpose(ROTATIONS[degrees])
        scale = min(1, 960 / rotated.width, 720 / rotated.height)
        if scale < 1:
            rotated = rotated.resize((round(rotated.width * scale), round(rotated.height * scale)),
                                     Image.Resampling.BILINEAR)
        jpeg = io.BytesIO()
        rotated.save(jpeg, format="JPEG", quality=87)
        data = jpeg.getvalue()
        return self.locate_frame(data, decode_camera_jpeg(data), track, captured_at)

    def find_eyes(self, jpeg, image, session_id, captured_at=None):
        if not session_id:
            return self.locate_frame(jpeg, image), 0
        direction = self.directions.setdefault(session_id, Direction())
        self.directions.move_to_end(session_id)
        if len(self.directions) > 12:
            self.directions.popitem(last=False)
        degrees = direction.selected
        if degrees in ROTATIONS:
            track = direction.masks.setdefault(degrees, MaskTrack())
            return direction.choose(self.rotate_frame(image, degrees, track, captured_at), {}), degrees
        track = direction.masks.setdefault(0, MaskTrack())
        original = self.locate_frame(jpeg, image, track, captured_at)
        candidates = {}
        if direction.selected is None and original.coords is None and original.reason != LOCATION_HINTS[2]:
            candidates = {d: self.rotate_frame(image, d, direction.masks.setdefault(d, MaskTrack()), captured_at)
                          for d in ROTATIONS}
        eyes = direction.choose(original, candidates)
        degrees = (direction.selected or 0) if eyes is not original else 0
        return eyes, degrees

    def glasses_observation(self, eyes):
        pixels = upper_face_pixels(eyes.image, eyes.face_box)
        if pixels is None:
            return None
        features = self.eye_landmarks.encoder(normalize_photos([pixels]).to(self.device))
        return self.glasses_wear_head(features).sigmoid().item() >= self.glasses_threshold

    @torch.inference_mode()
    def classify(self, jpeg, session_id=None, *, captured_at=None):
        if captured_at is None:
            captured_at = monotonic()
        eyes, degrees = self.find_eyes(jpeg, decode_camera_jpeg(jpeg), session_id, captured_at)
        observed = self.glasses_observation(eyes)
        glasses, changed = observed, False
        if session_id:
            track = self.directions[session_id].glasses
            changed = track.observe(observed, captured_at)
            glasses = track.wearing

        def unrecognized(reason):
            return dict(unknown(reason), glasses=glasses)

        if eyes.coords is None:
            return unrecognized(eyes.reason)
        # Reject glare as soon as the current frame looks like glasses, even
        # while the session is still confirming a change in wearing status.
        if glasses or observed:
            glare = glare_coverage(eyes.image, eyes.coords)
            if glare is None:
                return unrecognized(LOCATION_HINTS[3])
            if glare >= GLARE_COVERAGE_LIMIT:
                return unrecognized("안경에 반사된 빛이 눈을 가려요. 화면이나 고개 각도를 조금 바꿔 주세요.")
        # The mask classifier is selected independently of glasses. A change
        # in that separate detector must not disarm a masked eye hold.
        if not eyes.masked and (glasses is None or changed or observed is None):
            return unrecognized("안경 착용 여부를 확인하고 있어요. 먼저 눈을 떠 주세요.")
        photos = eye_pair_pixels(eyes.image, eyes.coords)
        if photos is None:
            return unrecognized("카메라 가운데에서 양쪽 눈을 보여주세요.")
        if eyes.masked:
            head = self.mask_head
            coords, span = eyes.coords, eyes.nearby_span
            scoped = eyes.scoped_mask_coords
            # The jitter-trained head was validated with face-scoped crops.
            if eyes_inside(scoped, eyes.mask_box) and eye_detail_visible(eyes.image, scoped):
                scoped_photos = eye_pair_pixels(eyes.image, scoped)
                if scoped_photos is not None:
                    photos, coords, span = scoped_photos, scoped, None
                    head = self.mask_jitter_head
            if eyes.nearby_span is not None:
                photos.extend(nearby_eye_pixels(eyes.image, coords, face_box=eyes.mask_box, span=span))
        elif eyes.route == "upper_face":
            head = self.lower_face_head
        else:
            head = self.glasses_head if glasses else self.bare_head
            shifted = recentered_bare_eye_pixels(eyes.image, eyes.coords) if not glasses and eyes.route == "vision" else None
            if shifted is None:
                photos.extend(nearby_eye_pixels(eyes.image, eyes.coords))
            else:
                photos = shifted
        features = self.features(normalize_photos(photos).to(self.device)).cpu()
        crop_logits = head(features).reshape(-1, 2, 2)
        left, right = eye_closure_scores(crop_logits)
        state = binocular_state(left, right)
        apertures = None
        uncertain = False
        if glasses and not eyes.masked and eyes.route == "vision" and (
            state == "closed" or glasses_closure_is_uncertain(left, right)
        ):
            pair = (ctypes.c_double * 2)()
            if self._apertures(eyes.jpeg, len(eyes.jpeg), *eyes.image.size, pair):
                apertures = tuple(pair)
                if glasses_contours_show_wink(apertures):
                    state = "mixed"
                elif state == "mixed" and max(apertures) <= .10:
                    uncertain = True
        return dict(state=state, left=left, right=right, reason="",
                    locator=eyes.route, masked=eyes.masked, orientation=degrees, glasses=glasses,
                    apertures=apertures, uncertain_closed=uncertain)
