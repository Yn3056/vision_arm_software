import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from arm_software.config import default_config_path, load_config
from arm_software.contracts import VisionTarget
from arm_software.demo_scene import make_synthetic_scene
from arm_software.geometry import NominalCalibration
from arm_software.render import render_annotation, render_simulation_frame
from arm_software.simulation import (
    PlanExecutionError,
    build_plan,
    execute_plan,
    execute_targets,
    run_summary,
    state_after,
)
from arm_software.vision import analyze_nominal
from arm_software.workflows import run_demo, simulate_file


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(default_config_path())
        cls.calibration = NominalCalibration(cls.config.calibration)
        cls.image = make_synthetic_scene(cls.config, cls.calibration)
        cls.result = analyze_nominal(cls.image, cls.config, cls.calibration, frame_id=1)
        cls.targets = list(cls.result.targets)

    def test_plan_has_the_agreed_pick_place_sequence(self):
        plan = build_plan(self.targets[0], self.config, cycle=1)
        self.assertEqual(
            [step.phase for step in plan.steps],
            [
                "to_target_above",
                "descend_to_grasp",
                "close_gripper",
                "lift_to_travel",
                "to_bin_above",
                "descend_to_release",
                "open_gripper",
                "retract_from_bin",
                "return_to_observation",
            ],
        )
        self.assertEqual([step.action for step in plan.steps].count("move"), 7)
        self.assertEqual(plan.bin_id, "yellow")
        self.assertGreater(plan.total_sim_ms, 0)
        self.assertEqual(sum(step.sim_ms for step in plan.steps), plan.total_sim_ms)

    def test_gripper_state_changes_only_at_grasp_and_release(self):
        plan = build_plan(self.targets[0], self.config, cycle=1)
        pose0, gripper0, holding0 = state_after(plan, 0)
        self.assertEqual(pose0, self.config.motion.observation_pose_mm)
        self.assertEqual(gripper0, "open")
        self.assertIsNone(holding0)
        pose3, gripper3, holding3 = state_after(plan, 3)
        self.assertEqual(gripper3, "closed")
        self.assertEqual(holding3, "yellow")
        self.assertEqual(pose3[2], self.config.motion.grasp_z_mm)
        pose7, gripper7, holding7 = state_after(plan, 7)
        self.assertEqual(gripper7, "open")
        self.assertIsNone(holding7)
        self.assertEqual(pose7[2], self.config.motion.release_z_mm)
        pose9, gripper9, holding9 = state_after(plan, 9)
        self.assertEqual(pose9, self.config.motion.observation_pose_mm)
        self.assertEqual(gripper9, "open")
        self.assertIsNone(holding9)

    def test_execute_three_targets_produces_three_complete_cycles(self):
        run = execute_targets(self.targets, self.config)
        self.assertEqual(len(run.cycles), 3)
        self.assertEqual(len(run.logs), 27)
        self.assertEqual(run.rejected, ())
        for cycle, report in enumerate(run.cycles, start=1):
            self.assertEqual(report.plan.cycle, cycle)
            self.assertEqual(report.result, "simulated_ok")
            self.assertEqual(len(report.logs), 9)
            closing = next(row for row in report.logs if row["phase"] == "close_gripper")
            self.assertEqual(closing["holding"], report.plan.target.class_id)
            self.assertEqual(closing["gripper"], "closed")
            self.assertEqual(report.logs[-1]["gripper"], "open")
            self.assertIsNone(report.logs[-1]["holding"])
            self.assertEqual(report.logs[-1]["pose_mm"], [-300.0, 0.0, 330.0])
            self.assertEqual(report.logs[-1]["sim_elapsed_ms"], report.plan.total_sim_ms)
        summary = run_summary(run, self.config)
        self.assertEqual(summary["processed_count"], 3)
        self.assertEqual(summary["mode"], "offline_mock")
        self.assertEqual(summary["rejected_count"], 0)

    def test_duplicate_target_is_not_executed_twice(self):
        run = execute_targets([self.targets[0], self.targets[0]], self.config)
        self.assertEqual(len(run.cycles), 1)
        self.assertEqual(run.rejected[0]["reasons"], ["duplicate_target"])

    def test_invalid_target_is_not_executed(self):
        raw = self.targets[0].to_dict()
        raw["valid"] = False
        invalid = VisionTarget.from_mapping(raw)
        run = execute_targets([invalid], self.config)
        self.assertEqual(run.cycles, ())
        self.assertIn("valid_false", run.rejected[0]["reasons"])
        with self.assertRaises(ValueError):
            build_plan(invalid, self.config)

    def test_plan_executor_rejects_double_close(self):
        plan = build_plan(self.targets[0], self.config)
        second_close = replace(plan.steps[2], index=4)
        broken = replace(plan, steps=plan.steps[:3] + (second_close,))
        with self.assertRaises(PlanExecutionError):
            execute_plan(broken, self.config)

    def test_renderers_return_composite_cards(self):
        annotated = render_annotation(self.image, self.result, self.config)
        self.assertEqual(annotated.shape, (880, 1720, 3))
        self.assertGreater(float(annotated[:, :1280].std()), 10.0)
        plan = build_plan(self.targets[0], self.config)
        first = render_simulation_frame(
            self.image, self.config, self.calibration, plan, 0, vision_result=self.result, total_cycles=3
        )
        final = render_simulation_frame(
            self.image, self.config, self.calibration, plan, 9, vision_result=self.result, total_cycles=3
        )
        self.assertEqual(first.shape, final.shape)
        self.assertFalse((first == final).all())


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.config_path = default_config_path()

    def test_demo_writes_all_expected_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            artifacts = run_demo(self.config_path, directory)
            self.assertEqual(len(artifacts.result.targets), 3)
            self.assertEqual(len(artifacts.run.cycles), 3)
            self.assertTrue(artifacts.raw_image_path.is_file())
            self.assertTrue(artifacts.annotated_path.is_file())
            self.assertEqual(len(artifacts.simulation_frame_paths), 3)
            lines = artifacts.observations_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 3)
            wire = [VisionTarget.from_mapping(json.loads(line)) for line in lines]
            self.assertEqual([item.class_id for item in wire], ["yellow", "green", "blue"])
            logs = artifacts.log_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(logs), 27)
            summary = json.loads(artifacts.summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["processed_count"], 3)
            self.assertEqual(summary["mode"], "offline_mock")

    def test_saved_file_replay_requires_explicit_offline_flag_for_old_stamps(self):
        with tempfile.TemporaryDirectory() as directory:
            demo = run_demo(self.config_path, Path(directory) / "demo")
            # The generated stamp is still fresh in this process.
            fresh = simulate_file(
                demo.observations_path,
                demo.raw_image_path,
                self.config_path,
                Path(directory) / "fresh",
                replay=False,
                max_age_ms=60_000,
            )
            self.assertEqual(len(fresh.run.cycles), 3)
            self.assertEqual(fresh.freshness_mode, "checked")
            # Pretend the file is old by choosing a zero age limit for the check.
            stale = simulate_file(
                demo.observations_path,
                demo.raw_image_path,
                self.config_path,
                Path(directory) / "stale",
                replay=False,
                max_age_ms=-1,
            )
            self.assertEqual(len(stale.run.cycles), 0)
            self.assertEqual(len(stale.ingest_rejected), 3)
            replay = simulate_file(
                demo.observations_path,
                demo.raw_image_path,
                self.config_path,
                Path(directory) / "replay",
                replay=True,
            )
            self.assertEqual(len(replay.run.cycles), 3)
            self.assertEqual(replay.freshness_mode, "offline_replay_unchecked")


if __name__ == "__main__":
    unittest.main()
