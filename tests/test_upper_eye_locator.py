import unittest

import numpy as np
from PIL import Image, ImageDraw

from upper_eye_locator import TEMPLATES, UpperEyeLocator


class UpperEyeLocatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.locator = UpperEyeLocator()
        with np.load(TEMPLATES, allow_pickle=False) as data:
            cls.upper = Image.fromarray(data["upper"][0])

    def test_moving_and_scaling_the_eye_region_moves_the_estimate(self):
        for x, y, scale in [(70, 70, 2), (160, 39, 1.5)]:
            with self.subTest(offset=(x, y), scale=scale):
                image = Image.new("L", (420, 280), 128)
                size = tuple(round(n * scale) for n in self.upper.size)
                image.paste(self.upper.resize(size, Image.Resampling.BICUBIC), (x, y))
                cx, cy = x + 31*scale, y + 22*scale
                span = 32*scale
                box = ((cx-span)/image.width, (cy-.72*span)/image.height,
                       2*span/image.width, 2.2*span/image.height)
                found = self.locator.locate(image, box)
                self.assertIsNotNone(found)
                expected = [cx-span/2, cy, cx+span/2, cy]
                np.testing.assert_allclose(np.array(found) * np.tile(image.size, 2), expected, atol=4)

                # Keep the face proposal and the right eye, hide the left aperture.
                ImageDraw.Draw(image).rectangle((cx-.93*span, cy-.33*span,
                                                cx-.13*span, cy+.34*span), fill=70)
                self.assertIsNone(self.locator.locate(image, box))

    def test_a_face_box_on_a_blank_image_does_not_imply_visible_eyes(self):
        self.assertIsNone(self.locator.locate(Image.new("L", (320, 240), 100),
                                              (.2, .3, .4, .6)))
