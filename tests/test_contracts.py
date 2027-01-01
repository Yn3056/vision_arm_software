import json
import tempfile
import unittest
from pathlib import Path

from arm_software.config import default_config_path, load_config
from arm_software.contracts import (
    CONTRACT_FIELDS,
    ContractError,
    VisionTarget,
    ingest_jsonl,
    ingest_records,
    semantic_issues,
    target_is_actionable,
)


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(default_config_path())
        self.raw = {
            "frame_id": 152,
            "target_id": 3,
            "class_id": "yellow",
            "valid": True,
            "x_mm": -150.0,
            "y_mm": -170.0,
            "yaw_deg": 17.5,
            "stamp_ms": 35120,
            "calib_id": "SIM-NOMINAL-50MM",
        }
        self.target = VisionTarget.from_mapping(self.raw)

    def test_round_trip_has_exact_fields(self):
        self.assertEqual(tuple(self.target.to_dict()), CONTRACT_FIELDS)
        self.assertEqual(VisionTarget.from_mapping(self.target.to_dict()), self.target)
        self.assertEqual(json.loads(self.target.to_json_line()), self.target.to_dict())

    def test_schema_rejects_malformed_records(self):
        cases = {}
        missing = dict(self.raw)
        missing.pop("yaw_deg")
        cases["missing"] = missing
        cases["extra"] = dict(self.raw, debug="not on the wire")
        cases["bool_id"] = dict(self.raw, frame_id=True)
        cases["negative"] = dict(self.raw, target_id=-1)
        cases["nan"] = dict(self.raw, x_mm=float("nan"))
        cases["valid_string"] = dict(self.raw, valid="true")
        cases["empty_class"] = dict(self.raw, class_id="")
        cases["empty_calib"] = dict(self.raw, calib_id="")
        for name, raw in cases.items():
            with self.subTest(name=name), self.assertRaises(ContractError):
                VisionTarget.from_mapping(raw)

    def test_good_target_is_actionable(self):
        self.assertEqual(semantic_issues(self.target, self.config, now_ms=36000), ())
        self.assertTrue(target_is_actionable(self.target, self.config, now_ms=36000))

    def test_invalid_false_blocks_action(self):
        target = VisionTarget.from_mapping(dict(self.raw, valid=False))
        self.assertIn("valid_false", semantic_issues(target, self.config, now_ms=36000))

    def test_unknown_class_and_bad_calibration(self):
        target = VisionTarget.from_mapping(
            dict(self.raw, class_id="red", calib_id="OTHER")
        )
        issues = semantic_issues(target, self.config, now_ms=36000)
        self.assertIn("unknown_class", issues)
        self.assertIn("calib_mismatch", issues)

    def test_workspace_and_yaw_bounds(self):
        far = VisionTarget.from_mapping(dict(self.raw, x_mm=999.0, y_mm=-999.0))
        issues = semantic_issues(far, self.config, now_ms=36000)
        self.assertIn("x_out_of_workspace", issues)
        self.assertIn("y_out_of_workspace", issues)
        turned = VisionTarget.from_mapping(dict(self.raw, yaw_deg=90.0))
        self.assertIn("yaw_out_of_range", semantic_issues(turned, self.config, now_ms=36000))

    def test_freshness_edge_cases_and_replay(self):
        at_limit = semantic_issues(self.target, self.config, now_ms=35120 + 3000, max_age_ms=3000)
        self.assertNotIn("stale", at_limit)
        stale = semantic_issues(self.target, self.config, now_ms=35120 + 3001, max_age_ms=3000)
        self.assertIn("stale", stale)
        future = semantic_issues(self.target, self.config, now_ms=35119)
        self.assertIn("stamp_in_future", future)
        replay = semantic_issues(
            self.target, self.config, now_ms=10_000_000, max_age_ms=3000, replay=True
        )
        self.assertEqual(replay, ())

    def test_ingest_keeps_good_and_rejects_bad(self):
        raw_good = dict(self.raw)
        raw_stale = dict(self.raw, target_id=4, stamp_ms=1)
        raw_bad = dict(self.raw)
        raw_bad.pop("frame_id")
        result = ingest_records([raw_good, raw_stale, raw_bad], self.config, now_ms=36000)
        self.assertEqual(len(result.accepted), 1)
        self.assertEqual(len(result.rejected), 2)
        self.assertEqual(result.rejected[0]["reasons"], ["stale"])

    def test_jsonl_ingest_reports_malformed_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "targets.jsonl"
            path.write_text(
                self.target.to_json_line() + "\n" + "{this is not json}\n", encoding="utf-8"
            )
            result = ingest_jsonl(path, self.config, replay=True)
            self.assertEqual(len(result.accepted), 1)
            self.assertEqual(len(result.rejected), 1)
            self.assertTrue(result.rejected[0]["reasons"][0].startswith("schema:invalid_json"))

    def test_yaw_rounding_never_emits_90(self):
        almost_ninety = VisionTarget.from_mapping(dict(self.raw, yaw_deg=89.9997))
        self.assertEqual(almost_ninety.to_dict()["yaw_deg"], 0.0)


if __name__ == "__main__":
    unittest.main()
