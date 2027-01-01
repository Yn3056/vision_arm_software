import unittest
from dataclasses import replace

import cv2
import numpy as np

from arm_software.config import WorkspaceSpec, default_config_path, load_config
from arm_software.demo_scene import make_synthetic_scene
from arm_software.geometry import NominalCalibration
from arm_software.vision import analyze_nominal, label_sample


class VisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(default_config_path())
        cls.calibration = NominalCalibration(cls.config.calibration)
        cls.image = make_synthetic_scene(cls.config, cls.calibration)

    def test_detects_all_three_classes_and_maps_them(self):
        result = analyze_nominal(
            self.image, self.config, self.calibration, frame_id=7, stamp_ms=12345
        )
        self.assertEqual(result.mode, "nominal_mock")
        self.assertEqual(result.frame_id, 7)
        self.assertEqual(result.stamp_ms, 12345)
        self.assertEqual(result.calib_id, "SIM-NOMINAL-50MM")
        self.assertEqual([target.class_id for target in result.targets], ["yellow", "green", "blue"])
        expected = {
            "yellow": (-150.0, -170.0, 18.0),
            "green": (45.0, 155.0, 36.0),
            "blue": (-80.0, 20.0, 62.0),
        }
        for index, target in enumerate(result.targets, start=1):
            self.assertEqual(target.target_id, index)
            self.assertEqual(target.frame_id, 7)
            self.assertEqual(target.stamp_ms, 12345)
            self.assertEqual(target.calib_id, "SIM-NOMINAL-50MM")
            self.assertTrue(target.valid)
            x, y, yaw = expected[target.class_id]
            self.assertLess(abs(target.x_mm - x), 0.12)
            self.assertLess(abs(target.y_mm - y), 0.12)
            angular_error = abs(((target.yaw_deg - yaw + 45.0) % 90.0) - 45.0)
            self.assertLess(angular_error, 1.0)
            detection = result.detections[index - 1]
            self.assertEqual(detection.class_id, target.class_id)
            self.assertEqual(detection.center_mm, (target.x_mm, target.y_mm))
            self.assertEqual(detection.bin_id, target.class_id)
            self.assertGreater(detection.side_px, 60.5)
            self.assertLess(detection.side_px, 64.0)
            self.assertGreater(detection.confidence, 0.9)
            self.assertGreater(detection.squareness, 0.98)
            self.assertGreater(detection.solidity, 0.9)

    def test_sample_labels_are_pixel_only(self):
        result = label_sample(self.image, self.config, frame_id=2, stamp_ms=500)
        self.assertEqual(result.mode, "sample_only")
        self.assertEqual(result.calib_id, "UN-CALIBRATED")
        self.assertEqual(result.targets, ())
        self.assertEqual(len(result.detections), 3)
        for detection in result.detections:
            self.assertIsNone(detection.center_mm)
            self.assertEqual(detection.bin_id, detection.class_id)

    def test_sample_labels_work_at_another_resolution(self):
        smaller = cv2.resize(self.image, (640, 440), interpolation=cv2.INTER_AREA)
        result = label_sample(smaller, self.config, frame_id=3)
        self.assertEqual(len(result.detections), 3)
        self.assertTrue(all(item.center_mm is None for item in result.detections))

    def test_downscaled_projection_about_twenty_pixels_still_detected(self):
        # A lower-resolution camera still projects the 50 mm cube to a usable
        # region.  At 400x275 the 60 px synthetic cube becomes about 20 px.
        small = cv2.resize(self.image, (400, 275), interpolation=cv2.INTER_AREA)
        result = label_sample(small, self.config, frame_id=8)
        self.assertEqual([item.class_id for item in result.detections], ["yellow", "green", "blue"])
        self.assertTrue(all(19.0 <= item.side_px <= 20.5 for item in result.detections))

    def test_targets_outside_pick_area_are_not_emitted(self):
        limited = replace(self.config, workspace=WorkspaceSpec(0.0, 200.0, -100.0, 200.0))
        result = analyze_nominal(self.image, limited, self.calibration, frame_id=4)
        self.assertEqual([target.class_id for target in result.targets], ["green"])
        self.assertEqual(len(result.detections), 1)

    def test_gray_frame_has_no_detection(self):
        blank = np.full((120, 160, 3), 225, dtype=np.uint8)
        result = label_sample(blank, self.config, frame_id=5)
        self.assertEqual(result.detections, ())
        self.assertEqual(result.targets, ())

    def test_wrong_resolution_is_rejected_for_nominal_analysis(self):
        with self.assertRaises(ValueError):
            analyze_nominal(self.image[:100, :100], self.config, self.calibration, frame_id=1)


if __name__ == "__main__":
    unittest.main()
