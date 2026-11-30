import unittest
from unittest.mock import Mock

from PIL import Image, ImageDraw

from live_eyes import EyeClassifier, eye_detail_visible


class LowerFaceRoutingTests(unittest.TestCase):
    def setUp(self):
        self.classifier = EyeClassifier.__new__(EyeClassifier)
        self.classifier._locate = Mock(return_value=0)
        self.classifier.mask_face_box = Mock(return_value=(1, (0.2, 0.2, 0.6, 0.6)))
        self.classifier.upper_eyes = Mock()
        self.coords = (0.35, 0.5, 0.65, 0.5)
        self.classifier.upper_eyes.locate.return_value = self.coords
        self.image = Image.new("L", (200, 120), 160)
        self.draw = ImageDraw.Draw(self.image)
        for center in (70, 130):
            self.draw.line((center - 9, 60, center + 9, 60), fill=55, width=2)

    def test_both_eye_regions_must_contain_visible_detail(self):
        self.assertTrue(eye_detail_visible(self.image, self.coords))
        self.draw.rectangle((110, 45, 150, 75), fill=40)
        coords, route, _ = self.classifier.locate(b"", self.image)
        self.assertIsNone(coords)
        self.assertEqual(route, "unknown")

    def test_explicit_primary_rejections_cannot_start_a_fallback_search(self):
        for status in (-1, 2, 3, 4):
            with self.subTest(status=status):
                self.classifier._locate.return_value = status
                self.assertEqual(self.classifier.locate(b"", self.image)[1], "unknown")
        self.classifier.upper_eyes.locate.assert_not_called()

    def test_fallback_requires_exactly_one_candidate_face(self):
        for status in (-1, 0, 2):
            with self.subTest(status=status):
                self.classifier.mask_face_box.return_value = status, None
                self.assertEqual(self.classifier.locate(b"", self.image)[1], "unknown")
        self.classifier.upper_eyes.locate.assert_not_called()

    def test_primary_face_is_rejected_if_rectangle_detector_finds_multiple_people(self):
        self.classifier._locate.return_value = 1
        self.classifier.mask_face_box.return_value = 2, None
        self.assertEqual(self.classifier.locate(b"", self.image)[1], "unknown")
        self.classifier.upper_eyes.locate.assert_not_called()

    def test_fallback_needs_a_verified_eye_pair_inside_the_candidate(self):
        self.assertEqual(self.classifier.locate(b"", self.image)[:2], (self.coords, "upper_face"))
        self.classifier.upper_eyes.locate.return_value = None
        self.assertEqual(self.classifier.locate(b"", self.image)[1], "unknown")
