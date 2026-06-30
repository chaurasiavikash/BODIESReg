import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from utils_python.utils_pose_detection import create_projection_image


class PoseProjectionTests(unittest.TestCase):
    def test_positive_depth_surface_is_drawn_in_front(self):
        vertices = np.array(
            [
                [-1.0, -1.0, -1.0],
                [1.0, -1.0, -1.0],
                [0.0, -1.0, 1.0],
                [-1.0, 1.0, -1.0],
                [1.0, 1.0, -1.0],
                [0.0, 1.0, 1.0],
            ]
        )
        colors = np.array(
            [
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        )
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        mesh_bounds = {
            "center": np.zeros(3),
            "max_dim": 2.0,
        }

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "projection.png"
            create_projection_image(
                vertices,
                colors,
                "xz",
                output_path,
                resolution=100,
                mesh_bounds=mesh_bounds,
                add_calibration=False,
                faces=faces,
            )
            image = plt.imread(output_path)

        center_color = image[image.shape[0] // 2, image.shape[1] // 2, :3]
        self.assertGreater(center_color[1], center_color[0])


if __name__ == "__main__":
    unittest.main()
