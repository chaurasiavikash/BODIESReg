"""Regression tests for scan-unit detection and inverse unit restoration."""

import unittest

import numpy as np

from utils_python.utils_transform import (
    apply_inverse_transformation,
    detect_mesh_unit_and_scale_to_meters,
)


def _body_extent_points(extent):
    """Create enough points for stable first-to-99th percentile extent."""
    axis = np.linspace(0.0, float(extent), 1001)
    return np.column_stack((np.zeros_like(axis), np.zeros_like(axis), axis))


class UnitDetectionTests(unittest.TestCase):
    def test_meter_extents(self):
        for extent in (1.0, 1.7, 2.4):
            with self.subTest(extent=extent):
                unit, scale = detect_mesh_unit_and_scale_to_meters(
                    _body_extent_points(extent)
                )
                self.assertEqual(unit, "m")
                self.assertEqual(scale, 1.0)

    def test_centimeter_extents(self):
        for extent in (100.0, 170.0, 240.0):
            with self.subTest(extent=extent):
                unit, scale = detect_mesh_unit_and_scale_to_meters(
                    _body_extent_points(extent)
                )
                self.assertEqual(unit, "cm")
                self.assertEqual(scale, 0.01)

    def test_millimeter_extents(self):
        for extent in (1000.0, 1700.0, 2400.0):
            with self.subTest(extent=extent):
                unit, scale = detect_mesh_unit_and_scale_to_meters(
                    _body_extent_points(extent)
                )
                self.assertEqual(unit, "mm")
                self.assertEqual(scale, 0.001)

    def test_explicit_unit_override(self):
        unit, scale = detect_mesh_unit_and_scale_to_meters(
            _body_extent_points(170.0), input_unit="mm"
        )
        self.assertEqual(unit, "mm")
        self.assertEqual(scale, 0.001)

    def test_implausible_auto_extent_raises(self):
        with self.assertRaisesRegex(ValueError, "Set INPUT_UNIT explicitly"):
            detect_mesh_unit_and_scale_to_meters(_body_extent_points(5.0))

    def test_inverse_transform_restores_original_units(self):
        raw_vertices = _body_extent_points(1700.0)
        scale = 0.001
        meter_vertices = raw_vertices * scale
        source_centroid = meter_vertices.mean(axis=0)
        aligned_vertices = meter_vertices - source_centroid

        transform = {
            "target_centroid": np.zeros(3),
            "source_centroid": source_centroid,
            "rotation_matrix1": np.eye(3),
            "rotation_matrix2": np.eye(3),
            "rotation_matrix3": np.eye(3),
            "scale_factor": 1.0,
            "mass_scale_factor": 1.0,
            "minmax_translation": np.zeros(3),
            "unit_scale_to_meters": scale,
        }

        restored = apply_inverse_transformation(aligned_vertices, transform)
        np.testing.assert_allclose(restored, raw_vertices, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
