from io import BytesIO
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw
import torch

from eye_corrections import GLARE_COVERAGE_LIMIT, MaskTrack, glare_coverage, glasses_contours_show_wink
from demo_eyes import (
    DemoEyeClassifier, Direction, LocatedEyes, eye_closure_scores, mask_matches_face,
    recentered_bare_eye_pixels,
)
from glasses_detection import GlassesTrack
from live_eyes import LOCATION_HINTS, binocular_state, eye_pair_pixels


class DemoEyeScoreTests(unittest.TestCase):
    @staticmethod
    def crop_logits(scores):
        probabilities = torch.tensor(scores)
        return torch.stack((torch.zeros_like(probabilities), probabilities.logit()), dim=-1)

    def test_one_outlying_crop_does_not_make_both_closed_look_like_a_wink(self):
        logits = self.crop_logits([
            [.98, .060], [.99, .848], [.98, .594], [.99, .464], [.98, .497],
        ])
        self.assertEqual(binocular_state(*logits.mean(dim=0).softmax(-1)[:, 1].tolist()), "mixed")
        self.assertEqual(binocular_state(*eye_closure_scores(logits)), "closed")

    def test_a_wink_stays_mixed_with_an_outlying_crop_on_either_eye(self):
        logits = self.crop_logits([
            [.98, .99], [.99, .05], [.95, .15], [.09, .01], [.98, .04],
        ])
        for eyes in (logits, logits.flip(dims=(1,))):
            self.assertEqual(binocular_state(*eye_closure_scores(eyes)), "mixed")

    def test_fewer_than_five_crops_keep_their_ordinary_average(self):
        logits = self.crop_logits([[.9, .06], [.8, .15], [.6, .50], [.05, .85]])
        for crops in (logits[:1], logits):
            scores = eye_closure_scores(crops)
            expected = crops.mean(dim=0).softmax(-1)[:, 1].tolist()
            for seen, wanted in zip(scores, expected):
                self.assertAlmostEqual(seen, wanted, places=6)


class DemoRoutingTests(unittest.TestCase):
    def test_bare_vision_uses_recentered_crops_and_keeps_originals_near_edges(self):
        image = Image.new("RGB", (200, 120), (140, 140, 140))
        buffer = BytesIO()
        image.save(buffer, format="JPEG")
        jpeg = buffer.getvalue()
        eyes = LocatedEyes(image, (.34, .50, .66, .50), "vision", "", False, jpeg)
        demo = DemoEyeClassifier.__new__(DemoEyeClassifier)
        demo.device = "cpu"
        demo.find_eyes = Mock(return_value=(eyes, 0))
        demo.glasses_observation = Mock(side_effect=[False, False, True])
        demo.features = Mock()
        demo.bare_head = Mock(return_value=torch.tensor([[3., 0.]] * 10))
        demo.glasses_head = Mock(return_value=torch.tensor([[3., 0.]] * 10))

        with patch("demo_eyes.recentered_bare_eye_pixels", wraps=recentered_bare_eye_pixels) as recenter, \
             patch("demo_eyes.normalize_photos") as normalize:
            self.assertEqual(demo.classify(jpeg)["state"], "open")
            self.assertEqual(len(normalize.call_args.args[0]), 10)
            self.assertEqual(recenter.call_count, 1)
            recenter.return_value = None
            self.assertEqual(demo.classify(jpeg)["state"], "open")
            self.assertEqual(len(normalize.call_args.args[0]), 10)
            self.assertEqual(demo.classify(jpeg)["state"], "open")
            self.assertEqual(recenter.call_count, 2)
            self.assertEqual(demo.bare_head.call_count, 2)
            demo.glasses_head.assert_called_once()

        self.assertIsNone(recentered_bare_eye_pixels(image, (.04, .50, .36, .50)))

    def test_mask_inference_continues_when_glasses_confirmation_changes(self):
        image = Image.new("RGB", (200, 120), (140, 140, 140))
        buffer = BytesIO()
        image.save(buffer, format="JPEG")
        jpeg = buffer.getvalue()
        eyes = LocatedEyes(image, (.34, .50, .66, .50), "vision", "", True, jpeg)
        demo = DemoEyeClassifier.__new__(DemoEyeClassifier)
        demo.device = "cpu"
        demo.directions = {"mask": Direction()}
        demo.find_eyes = Mock(return_value=(eyes, 0))
        demo.features = Mock(return_value=torch.zeros(2, 512))
        demo.mask_head = Mock(return_value=torch.tensor([[0., 3.], [0., 3.]]))
        demo.glasses_observation = Mock(side_effect=[None, False, False, False, True, True, True, False, False, False])
        seen = [demo.classify(jpeg, "mask", captured_at=i / 10) for i in range(10)]
        self.assertEqual([row["glasses"] for row in seen],
                         [None, None, None, False, False, False, True, True, True, False])
        self.assertTrue(all(row["state"] == "closed" and row["masked"] for row in seen))
        self.assertEqual(demo.mask_head.call_count, 10)

    def test_mask_head_follows_the_crop_that_was_validated_with_it(self):
        image = Image.new("RGB", (200, 120), (140, 140, 140))
        buffer = BytesIO()
        image.save(buffer, format="JPEG")
        jpeg = buffer.getvalue()
        original = (.34, .50, .66, .50)
        scoped = (.35, .49, .65, .49)
        face = (.15, .25, .70, .60)
        eyes = LocatedEyes(image, original, "mask_face", "", True, jpeg, face, 58,
                           face_box=face, scoped_mask_coords=scoped)
        demo = DemoEyeClassifier.__new__(DemoEyeClassifier)
        demo.device = "cpu"
        demo.find_eyes = Mock(return_value=(eyes, 0))
        demo.glasses_observation = Mock(return_value=False)
        demo.features = Mock(return_value=torch.zeros(2, 512))
        demo.mask_head = Mock(return_value=torch.tensor([[0., 3.], [0., 3.]]))
        demo.mask_jitter_head = Mock(return_value=torch.tensor([[3., 0.], [3., 0.]]))

        with patch("demo_eyes.eye_detail_visible", return_value=True) as visible, \
             patch("demo_eyes.eye_pair_pixels", wraps=eye_pair_pixels) as crop, \
             patch("demo_eyes.nearby_eye_pixels", return_value=[]) as nearby:
            self.assertEqual(demo.classify(jpeg)["state"], "open")
            crop.assert_called_with(image, scoped)
            nearby.assert_called_with(image, scoped, face_box=face, span=None)
            demo.mask_head.assert_not_called()

            visible.return_value = False
            self.assertEqual(demo.classify(jpeg)["state"], "closed")
            crop.assert_called_with(image, original)
            nearby.assert_called_with(image, original, face_box=face, span=58)
            demo.mask_jitter_head.assert_called_once()
            demo.mask_head.assert_called_once()

    def test_wink_correction_needs_a_clear_difference_between_eyelids(self):
        self.assertFalse(glasses_contours_show_wink((.071, .077)))
        self.assertFalse(glasses_contours_show_wink((.007, .038)))
        self.assertFalse(glasses_contours_show_wink(None))
        self.assertTrue(glasses_contours_show_wink((.018, .071)))
        self.assertTrue(glasses_contours_show_wink((.071, .018)))

    def test_glasses_track_ignores_an_outlier_and_can_switch_both_ways(self):
        track = GlassesTrack()
        observations = [False, False, False, True, False, True, True, True, False, False, False]
        transitions = []
        for index, wearing in enumerate(observations):
            if track.observe(wearing, index / 12):
                transitions.append((index, track.wearing))
        self.assertEqual(transitions, [(7, True), (10, False)])
        self.assertFalse(track.observe(True, 2))
        self.assertIsNone(track.wearing)

    def test_mask_must_overlap_the_single_candidate_face(self):
        detection = [{"label": "mask", "box": [.2, .3, .6, .7]}]
        self.assertTrue(mask_matches_face((1, (.2, .3, .4, .4)), detection))
        self.assertFalse(mask_matches_face((1, (.7, .3, .2, .4)), detection))
        self.assertFalse(mask_matches_face((2, None), detection))
        self.assertFalse(mask_matches_face((1, (.2, .3, .4, .4)), []))

    def test_only_a_mask_with_missing_eyes_uses_the_new_locator(self):
        demo = DemoEyeClassifier.__new__(DemoEyeClassifier)
        demo.device = "cpu"
        demo.mask_face_box = Mock(return_value=(1, (.2, .3, .4, .4)))
        demo.mask_detector = Mock()
        demo.mask_detector.detect.return_value = [{"label": "mask", "box": [.2, .3, .6, .7]}]
        demo.locate = Mock(return_value=(None, "unknown", LOCATION_HINTS[4]))
        demo.scoped_eye_geometry = Mock(return_value=None)
        demo.eye_landmarks = Mock()
        image = Image.new("RGB", (100, 100))
        self.assertEqual(demo.locate_frame(b"", image).route, "unknown")
        demo.eye_landmarks.assert_not_called()
        demo.locate.return_value = ((.32, .48, .53, .48), "vision", "")
        located = demo.locate_frame(b"", image)
        self.assertEqual(located.route, "vision")
        self.assertTrue(located.masked)
        demo.eye_landmarks.assert_not_called()
        demo.locate.return_value = (None, "unknown", LOCATION_HINTS[3])
        demo.mask_detector.detect.return_value = []
        located = demo.locate_frame(b"", image)
        self.assertEqual(located.route, "unknown")
        self.assertFalse(located.masked)
        demo.eye_landmarks.assert_not_called()

    def test_mask_box_ignores_an_unmatched_portrait_and_expires_on_mask_removal(self):
        track = MaskTrack()
        face = (.2, .3, .4, .4)
        portrait = (.7, .3, .2, .2)
        mask = {"label": "mask", "box": [.2, .3, .6, .7]}
        target = track.select_face((face, portrait), [mask], 0)
        self.assertIsNotNone(target)
        self.assertEqual(track.select_face((face, portrait), [], .1), target)
        unmasked = {**mask, "label": "no_mask"}
        self.assertIsNone(track.select_face((face, portrait), [unmasked], .14))
        track.select_face((face, portrait), [mask], 1)
        self.assertIsNone(track.select_face((portrait,), [], 1.1))

    def test_glare_in_one_eye_counts_but_bright_pixels_outside_the_eyes_do_not(self):
        image = Image.new("RGB", (200, 120), (150, 150, 150))
        draw = ImageDraw.Draw(image)
        draw.rectangle((100, 5, 189, 27), fill="white")
        coords = (.34, .5, .66, .5)
        self.assertLess(glare_coverage(image, coords), GLARE_COVERAGE_LIMIT)
        draw.rectangle((128, 57, 139, 63), fill="white")
        self.assertGreater(glare_coverage(image, coords), GLARE_COVERAGE_LIMIT)

    def test_direction_needs_consistent_evidence(self):
        search = Direction()
        original = LocatedEyes(None, None, "unknown", "", False)
        rotated = LocatedEyes(None, (.3, .5, .7, .5), "resnet18_landmarks", "", True)
        for _ in range(6):
            self.assertIs(search.choose(original, {90: rotated}), original)
        self.assertIs(search.choose(original, {90: rotated}), rotated)
        self.assertEqual(search.selected, 90)
        self.assertIsNone(Direction().selected)


if __name__ == "__main__":
    unittest.main()
