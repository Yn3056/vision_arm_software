import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from arm_software.camera import backend_code
from arm_software.camera_eval import (
    compare_camera_reports,
    evaluate_camera,
    frame_quality_metrics,
)
from arm_software.config import default_config_path, load_config
from arm_software.demo_scene import make_synthetic_scene
from arm_software.geometry import NominalCalibration
from arm_software.pipeline import VisionPipeline


class _RepeatingSource:
    """Deterministic stand-in for a live camera; no hardware in unit tests."""

    def __init__(self, frame: np.ndarray, limit: int = 50000):
        self.frame = frame
        self.limit = limit
        self.reads = 0
        self.released = False

    def read(self):
        if self.released or self.reads >= self.limit:
            return False, None
        self.reads += 1
        return True, self.frame.copy()

    def describe(self):
        return {
            "source": "synthetic:reference",
            "requested_backend": "none",
            "actual_backend": "synthetic",
            "opened": True,
            "requested": {"width": self.frame.shape[1], "height": self.frame.shape[0], "fps": 30.0},
            "negotiated": {
                "width_px": self.frame.shape[1],
                "height_px": self.frame.shape[0],
                "reported_fps": 30.0,
                "fourcc": "TEST",
            },
        }

    def release(self):
        self.released = True


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(default_config_path())
        cls.calibration = NominalCalibration(cls.config.calibration)
        cls.frame = make_synthetic_scene(cls.config, cls.calibration)

    def test_uncalibrated_mode_is_real_pixel_detection_only(self):
        pipeline = VisionPipeline(self.config, mode="uncalibrated")
        result = pipeline.analyze(self.frame, frame_id=4, stamp_ms=500)
        self.assertEqual(result.mode, "sample_only")
        self.assertEqual(result.calib_id, "UN-CALIBRATED")
        self.assertEqual(len(result.detections), 3)
        self.assertEqual(result.targets, ())
        self.assertTrue(all(item.center_mm is None for item in result.detections))

    def test_nominal_mode_keeps_the_same_detector_and_emits_contract(self):
        pipeline = VisionPipeline(self.config, mode="nominal_mock")
        result = pipeline.analyze(self.frame, frame_id=1, stamp_ms=900)
        self.assertEqual(result.mode, "nominal_mock")
        self.assertEqual(result.calib_id, "SIM-NOMINAL-50MM")
        self.assertEqual([item.class_id for item in result.targets], ["yellow", "green", "blue"])
        self.assertEqual(len(result.targets), len(result.detections))

    def test_pipeline_rejects_non_bgr_input(self):
        pipeline = VisionPipeline(self.config)
        with self.assertRaises(ValueError):
            pipeline.analyze(np.zeros((10, 10), dtype=np.uint8), frame_id=1)

    def test_backend_names_are_validated(self):
        self.assertIsInstance(backend_code("auto"), int)
        with self.assertRaises(ValueError):
            backend_code("unknown-backend")


class CameraEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(default_config_path())
        cls.calibration = NominalCalibration(cls.config.calibration)
        cls.target_frame = make_synthetic_scene(cls.config, cls.calibration)

    def test_quality_metrics_reason_about_dark_and_clipped_frames(self):
        dark = np.full((40, 50, 3), 4, dtype=np.uint8)
        dark_metrics = frame_quality_metrics(dark)
        self.assertLess(dark_metrics["brightness_mean"], 10.0)
        white = np.full((40, 50, 3), 255, dtype=np.uint8)
        white_metrics = frame_quality_metrics(white)
        self.assertGreater(white_metrics["overexposed_fraction"], 0.99)
        self.assertAlmostEqual(white_metrics["sharpness_laplacian_var"], 0.0)

    def test_synthetic_50mm_stream_passes_shortlist(self):
        with tempfile.TemporaryDirectory() as directory:
            source = _RepeatingSource(self.target_frame)
            artifacts = evaluate_camera(
                source,
                self.config,
                directory,
                label="synthetic_reference",
                show=False,
                sample_seconds=0.12,
            )
            report = artifacts.report
            self.assertTrue(source.released)
            self.assertEqual(report["schema"], "camera_eval/v1")
            self.assertGreaterEqual(report["sampling"]["frames_measured"], 5)
            self.assertEqual(report["status"], "shortlist")
            self.assertTrue(report["checks"]["sensor_ok"])
            self.assertTrue(report["checks"]["recognition_ok"])
            for class_id in ("yellow", "green", "blue"):
                stats = report["classes"][class_id]
                self.assertEqual(stats["presence_ratio"], 1.0)
                self.assertGreater(stats["apparent_side_px"]["mean"], 40.0)
                self.assertLess(stats["center_jitter_px_rms"], 0.01)
                self.assertLess(stats["orientation_jitter_deg_std"], 0.01)
                self.assertGreater(stats["estimated_mm_per_px_if_square"], 0.0)
            self.assertTrue(artifacts.report_path.is_file())
            self.assertTrue(artifacts.raw_snapshot_path.is_file())
            self.assertTrue(artifacts.annotated_snapshot_path.is_file())
            stored = json.loads(artifacts.report_path.read_text(encoding="utf-8"))
            self.assertEqual(stored["status"], "shortlist")

    def test_camera_without_targets_is_not_a_false_pass_or_false_reject(self):
        # Bright neutral checker texture: good exposure/sharpness but no colour.
        size = 480
        yy, xx = np.indices((size, size))
        checker = ((xx // 12 + yy // 12) % 2 * 70 + 120).astype(np.uint8)
        texture = np.dstack((checker, checker, checker))
        with tempfile.TemporaryDirectory() as directory:
            artifacts = evaluate_camera(
                _RepeatingSource(texture, limit=20000),
                self.config,
                directory,
                show=False,
                sample_seconds=0.08,
            )
            report = artifacts.report
            self.assertEqual(report["detections"]["frames_with_any"], 0)
            self.assertTrue(report["checks"]["sensor_ok"])
            self.assertFalse(report["checks"]["recognition_ok"])
            self.assertEqual(report["status"], "sensor_ok_no_targets")

    def test_comparison_markdown_lists_candidate_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            report_dir = Path(directory) / "camera_a"
            artifacts = evaluate_camera(
                _RepeatingSource(self.target_frame),
                self.config,
                report_dir,
                label="laptop_builtin",
                sample_seconds=0.08,
            )
            output = Path(directory) / "comparison.md"
            markdown = compare_camera_reports([artifacts.report_path], output)
            self.assertIn("laptop_builtin", markdown)
            self.assertIn("可进入候选", markdown)
            self.assertIn("62.", markdown)  # apparent side px near 62 for the 50 mm cube
            self.assertTrue(output.is_file())

    def test_unusable_camera_report_is_explicit(self):
        source = _RepeatingSource(self.target_frame, limit=0)
        with tempfile.TemporaryDirectory() as directory:
            artifacts = evaluate_camera(
                source, self.config, directory, show=False, sample_seconds=0.03
            )
            self.assertEqual(artifacts.report["status"], "unusable")
            self.assertFalse(artifacts.report["checks"]["sensor_ok"])
            self.assertIsNone(artifacts.raw_snapshot_path)


if __name__ == "__main__":
    unittest.main()
