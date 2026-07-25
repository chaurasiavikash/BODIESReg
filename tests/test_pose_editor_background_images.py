import unittest

import numpy as np

from utils_python.utils_pose_editor import (
    background_image_for_display,
    xz_display_x_from_model_x,
    xz_model_x_from_display_x,
)


class PoseEditorBackgroundImageTests(unittest.TestCase):
    def test_front_background_image_is_unchanged_for_display(self):
        image = np.array(
            [
                [[1, 0, 0], [2, 0, 0], [3, 0, 0]],
                [[4, 0, 0], [5, 0, 0], [6, 0, 0]],
            ]
        )

        displayed = background_image_for_display(image, 'xz')

        self.assertIs(displayed, image)

    def test_side_background_image_is_unchanged_for_display(self):
        image = np.array(
            [
                [[1, 0, 0], [2, 0, 0], [3, 0, 0]],
                [[4, 0, 0], [5, 0, 0], [6, 0, 0]],
            ]
        )

        displayed = background_image_for_display(image, 'yz')

        self.assertIs(displayed, image)

    def test_front_xz_display_x_is_mirrored_when_camera_facing(self):
        self.assertEqual(xz_display_x_from_model_x(2.5, True), -2.5)
        self.assertEqual(xz_display_x_from_model_x(-1.0, True), 1.0)

    def test_front_xz_drag_x_is_mirrored_back_to_model_when_camera_facing(self):
        self.assertEqual(xz_model_x_from_display_x(2.5, True), -2.5)
        self.assertEqual(xz_model_x_from_display_x(-1.0, True), 1.0)

    def test_front_xz_x_is_unchanged_without_camera_facing_image(self):
        self.assertEqual(xz_display_x_from_model_x(2.5, False), 2.5)
        self.assertEqual(xz_model_x_from_display_x(2.5, False), 2.5)


if __name__ == "__main__":
    unittest.main()
