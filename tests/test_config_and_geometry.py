import json
import tempfile
import unittest
from pathlib import Path

from arm_software.config import ConfigError, WorkspaceSpec, default_config_path, load_config
from arm_software.geometry import (
    NominalCalibration,
    image_yaw_from_px_edge,
    normalize_square_yaw,
)


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(default_config_path())

    def test_demo_config_has_three_fixed_bins(self):
        self.assertEqual(self.config.class_ids, ("yellow", "green", "blue"))
        self.assertEqual(len(self.config.bins), 3)
        for class_id in self.config.class_ids:
            color = self.config.color(class_id)
            self.assertEqual(self.config.bin(color.bin_id).bin_id, color.bin_id)
        self.assertEqual(self.config.calibration.id, "SIM-NOMINAL-50MM")
        self.assertEqual(self.config.cube.side_mm, 50.0)
        self.assertTrue(all(block.side_mm == 50.0 for block in self.config.synthetic_blocks))
        self.assertEqual(self.config.calibration.pixels_per_mm, 1.2)
        self.assertEqual(
            (self.config.field.x_span_mm, self.config.field.y_span_mm, self.config.field.max_height_mm),
            (700.0, 500.0, 400.0),
        )
        self.assertEqual(
            (
                self.config.workspace.x_min_mm,
                self.config.workspace.x_max_mm,
                self.config.workspace.y_min_mm,
                self.config.workspace.y_max_mm,
            ),
            (-350.0, 350.0, -250.0, 250.0),
        )
        self.assertEqual(self.config.camera_eval.min_cube_side_px, 20.0)
        self.assertEqual(self.config.camera_eval.requested_width, 1920)

    def test_bad_workspace_is_rejected(self):
        data = json.loads(Path(default_config_path()).read_text(encoding="utf-8"))
        data["workspace"]["x_min_mm"] = 500.0
        data["workspace"]["x_max_mm"] = 100.0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(path)

    def test_color_must_reference_existing_bin(self):
        data = json.loads(Path(default_config_path()).read_text(encoding="utf-8"))
        data["colors"][0]["bin_id"] = "missing"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(path)

    def test_workspace_must_fit_in_declared_field(self):
        data = json.loads(Path(default_config_path()).read_text(encoding="utf-8"))
        data["workspace"]["x_max_mm"] = 400.0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(path)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(default_config_path())
        self.calibration = NominalCalibration(self.config.calibration)

    def test_round_trip_mm_px(self):
        u, v = self.calibration.mm_to_px(-150.0, -170.0)
        self.assertAlmostEqual(u, 844.0, places=6)
        self.assertAlmostEqual(v, 620.0, places=6)
        x, y = self.calibration.px_to_mm(u, v)
        self.assertAlmostEqual(x, -150.0, places=6)
        self.assertAlmostEqual(y, -170.0, places=6)

    def test_axes_match_plan(self):
        # +X is forward (up in the top view), +Y is left.
        self.assertLess(self.calibration.mm_to_px(10.0, 0.0)[1], self.calibration.origin[1])
        self.assertLess(self.calibration.mm_to_px(0.0, 10.0)[0], self.calibration.origin[0])
        self.assertGreater(self.calibration.mm_to_px(0.0, -10.0)[0], self.calibration.origin[0])

    def test_yaw_round_trip_for_square(self):
        for yaw in (0.0, 18.0, 35.5, 45.0, 62.0, 89.5):
            dx, dy = self.calibration.yaw_to_px_axis(yaw)
            recovered = self.calibration.yaw_from_px_edge(dx, dy)
            error = abs(((recovered - yaw + 45.0) % 90.0) - 45.0)
            self.assertLess(error, 1e-6, msg=f"yaw {yaw}")

    def test_yaw_is_alias_modulo_ninety(self):
        self.assertAlmostEqual(normalize_square_yaw(90.0), 0.0)
        self.assertAlmostEqual(normalize_square_yaw(108.0), 18.0)
        self.assertAlmostEqual(normalize_square_yaw(-18.0), 72.0)
        # An unoriented square at 90 deg is the same closing axis as 0 deg.
        self.assertAlmostEqual(image_yaw_from_px_edge(0.0, -1.0), 0.0)
        self.assertAlmostEqual(image_yaw_from_px_edge(1.0, 0.0), 0.0)

    def test_rotated_square_corners(self):
        corners = self.calibration.rotated_rect_corners_mm((-150.0, -170.0), (50.0, 50.0), 18.0)
        self.assertEqual(len(corners), 4)
        for index, first in enumerate(corners):
            second = corners[(index + 1) % 4]
            distance = ((first[0] - second[0]) ** 2 + (first[1] - second[1]) ** 2) ** 0.5
            self.assertAlmostEqual(distance, 50.0, places=6)

    def test_workspace_spec_is_plain_data(self):
        workspace = WorkspaceSpec(125.0, 290.0, -210.0, 210.0)
        self.assertLess(workspace.x_min_mm, workspace.x_max_mm)


if __name__ == "__main__":
    unittest.main()
