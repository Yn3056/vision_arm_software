"""Mock pick-and-place state machine for weeks 1-2.

Nothing in this module computes joint angles, talks to servos, or claims real
cycle time.  It turns contract targets plus mock poses into a deterministic
sequence of moves/gripper actions and produces replayable JSONL logs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .config import AppConfig
from .contracts import VisionTarget, semantic_issues


@dataclass(frozen=True)
class PlanStep:
    index: int
    phase: str
    action: str  # "move", "close_gripper" or "open_gripper"
    title: str
    pose_mm: tuple[float, float, float]
    gripper_after: str  # "open" or "closed"
    holding_after: str | None
    sim_ms: int


@dataclass(frozen=True)
class PickPlacePlan:
    cycle: int
    target: VisionTarget
    bin_id: str
    start_pose_mm: tuple[float, float, float]
    steps: tuple[PlanStep, ...]

    @property
    def total_sim_ms(self) -> int:
        return sum(step.sim_ms for step in self.steps)


@dataclass(frozen=True)
class CycleReport:
    plan: PickPlacePlan
    logs: tuple[dict[str, Any], ...]
    result: str


@dataclass(frozen=True)
class SimulationRun:
    cycles: tuple[CycleReport, ...]
    rejected: tuple[dict[str, Any], ...]

    @property
    def logs(self) -> list[dict[str, Any]]:
        return [record for cycle in self.cycles for record in cycle.logs]


class PlanExecutionError(RuntimeError):
    """The simulated plant refused an inconsistent plan step."""


def _distance_mm(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt(sum((left - right) ** 2 for left, right in zip(a, b)))


def build_plan(target: VisionTarget, config: AppConfig, cycle: int = 1) -> PickPlacePlan:
    """Build: observe -> above target -> grasp -> lift -> bin -> release -> observe."""

    issues = semantic_issues(target, config)
    if issues:
        raise ValueError(f"target is not actionable: {', '.join(issues)}")
    color = config.color(target.class_id)
    bin_spec = config.bin(color.bin_id)
    motion = config.motion
    observation = motion.observation_pose_mm
    target_xy = (target.x_mm, target.y_mm)
    bin_xy = bin_spec.center_mm
    travel_z = motion.travel_z_mm
    grasp_z = motion.grasp_z_mm
    release_z = motion.release_z_mm
    class_id = target.class_id

    raw_steps: list[tuple[str, str, str, tuple[float, float, float], str, str | None]] = [
        ("to_target_above", "move", "MOVE TO TARGET ABOVE", (*target_xy, travel_z), "open", None),
        ("descend_to_grasp", "move", "DESCEND TO GRASP", (*target_xy, grasp_z), "open", None),
        ("close_gripper", "close_gripper", "CLOSE GRIPPER", (*target_xy, grasp_z), "closed", class_id),
        ("lift_to_travel", "move", "LIFT TO TRAVEL HEIGHT", (*target_xy, travel_z), "closed", class_id),
        ("to_bin_above", "move", "MOVE TO BIN ABOVE", (*bin_xy, travel_z), "closed", class_id),
        ("descend_to_release", "move", "DESCEND TO RELEASE", (*bin_xy, release_z), "closed", class_id),
        ("open_gripper", "open_gripper", "OPEN GRIPPER", (*bin_xy, release_z), "open", None),
        ("retract_from_bin", "move", "RETRACT FROM BIN", (*bin_xy, travel_z), "open", None),
        ("return_to_observation", "move", "RETURN TO OBSERVATION", observation, "open", None),
    ]

    steps: list[PlanStep] = []
    previous = observation
    for index, (phase, action, title, pose, gripper_after, holding_after) in enumerate(raw_steps, start=1):
        if action == "move":
            # Estimate only: this number is for the mock clock, never a timing claim.
            duration = max(1, round(_distance_mm(previous, pose) / motion.speed_mm_s * 1000.0))
        else:
            duration = motion.gripper_ms
        steps.append(
            PlanStep(
                index=index,
                phase=phase,
                action=action,
                title=title,
                pose_mm=pose,
                gripper_after=gripper_after,
                holding_after=holding_after,
                sim_ms=duration,
            )
        )
        previous = pose
    return PickPlacePlan(
        cycle=cycle,
        target=target,
        bin_id=color.bin_id,
        start_pose_mm=observation,
        steps=tuple(steps),
    )


def state_after(
    plan: PickPlacePlan, completed_steps: int
) -> tuple[tuple[float, float, float], str, str | None]:
    """Return simulated (pose, gripper, held class) after *completed_steps*."""

    count = max(0, min(completed_steps, len(plan.steps)))
    if count == 0:
        return (plan.start_pose_mm, "open", None)
    step = plan.steps[count - 1]
    return (step.pose_mm, step.gripper_after, step.holding_after)


def execute_plan(plan: PickPlacePlan, config: AppConfig) -> CycleReport:
    """Run one generated plan on the mock plant, enforcing gripper invariants."""

    pose = plan.start_pose_mm
    gripper = "open"
    holding: str | None = None
    elapsed_ms = 0
    logs: list[dict[str, Any]] = []
    for step in plan.steps:
        if step.action == "move":
            # Horizontal/vertical moves are free-space mock moves; there is no IK
            # or collision model in weeks 1-2.
            pose = step.pose_mm
            gripper = step.gripper_after
            holding = step.holding_after
        elif step.action == "close_gripper":
            if gripper != "open" or holding is not None:
                raise PlanExecutionError("cannot close an already closed/busy gripper")
            if _distance_mm(pose, step.pose_mm) > 1e-6:
                raise PlanExecutionError("gripper must be at its target grasp pose before closing")
            gripper = "closed"
            holding = plan.target.class_id
        elif step.action == "open_gripper":
            if gripper != "closed" or holding != plan.target.class_id:
                raise PlanExecutionError("gripper is not holding this target")
            if _distance_mm(pose, step.pose_mm) > 1e-6:
                raise PlanExecutionError("gripper must be at the release pose before opening")
            gripper = "open"
            holding = None
        else:
            raise PlanExecutionError(f"unknown action: {step.action}")
        if (gripper, holding, pose) != (step.gripper_after, step.holding_after, step.pose_mm):
            raise PlanExecutionError("plan state does not match simulated plant state")
        elapsed_ms += step.sim_ms
        logs.append(
            {
                "source": "offline_mock",
                "cycle": plan.cycle,
                "frame_id": plan.target.frame_id,
                "target_id": plan.target.target_id,
                "class_id": plan.target.class_id,
                "bin_id": plan.bin_id,
                "step": step.index,
                "phase": step.phase,
                "action": step.action,
                "pose_mm": [round(value, 3) for value in pose],
                "gripper": gripper,
                "holding": holding,
                "sim_step_ms": step.sim_ms,
                "sim_elapsed_ms": elapsed_ms,
                "result": "simulated_ok",
            }
        )
    return CycleReport(plan=plan, logs=tuple(logs), result="simulated_ok")


def execute_targets(targets: list[VisionTarget] | tuple[VisionTarget, ...], config: AppConfig) -> SimulationRun:
    """Execute each unique actionable target as one mock pick-place cycle."""

    reports: list[CycleReport] = []
    rejected: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for target in targets:
        key = (target.frame_id, target.target_id)
        if key in seen:
            rejected.append({"target": target.to_dict(), "reasons": ["duplicate_target"]})
            continue
        issues = semantic_issues(target, config)
        if issues:
            rejected.append({"target": target.to_dict(), "reasons": list(issues)})
            continue
        seen.add(key)
        plan = build_plan(target, config, cycle=len(reports) + 1)
        reports.append(execute_plan(plan, config))
    return SimulationRun(cycles=tuple(reports), rejected=tuple(rejected))


def _round_pose(pose: tuple[float, float, float]) -> list[float]:
    return [round(value, 3) for value in pose]


def run_summary(run: SimulationRun, config: AppConfig) -> dict[str, Any]:
    cycles: list[dict[str, Any]] = []
    for report in run.cycles:
        plan = report.plan
        cycles.append(
            {
                "cycle": plan.cycle,
                "result": report.result,
                "target": plan.target.to_dict(),
                "bin_id": plan.bin_id,
                "start_pose_mm": _round_pose(plan.start_pose_mm),
                "total_sim_ms": plan.total_sim_ms,
                "steps": [
                    {
                        "step": step.index,
                        "phase": step.phase,
                        "action": step.action,
                        "pose_mm": _round_pose(step.pose_mm),
                        "gripper_after": step.gripper_after,
                        "holding_after": step.holding_after,
                        "sim_ms": step.sim_ms,
                    }
                    for step in plan.steps
                ],
            }
        )
    return {
        "mode": "offline_mock",
        "tool_phase": "micro_cube_vision",
        "calibration_id": config.calibration.id,
        "processed_count": len(run.cycles),
        "rejected_count": len(run.rejected),
        "rejected": list(run.rejected),
        "cycles": cycles,
        "disclaimer": (
            "Coordinates and Z heights are simulated config values. "
            "No IK, servo I/O, real timing, vision calibration or safety certification is implied."
        ),
    }
