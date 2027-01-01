"""File-producing workflows used by the command line interface."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import AppConfig, default_config_path, load_config
from .contracts import DEFAULT_MAX_AGE_MS, VisionTarget, ingest_jsonl
from .demo_scene import make_synthetic_scene
from .geometry import NominalCalibration
from .io_utils import IMAGE_SUFFIXES, imread_color, imwrite_any
from .render import render_annotation, render_simulation_frame
from .simulation import SimulationRun, execute_targets, run_summary
from .vision import Detection, VisionResult, analyze_nominal, label_sample, monotonic_ms

import numpy as np


def write_json(path: str | Path, payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target


def write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(record, ensure_ascii=False, separators=(",", ":")) for record in records]
    target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return target


def _detection_payload(detection: Detection) -> dict[str, Any]:
    return {
        "target_id": detection.target_id,
        "class_id": detection.class_id,
        "bin_id": detection.bin_id,
        "center_px": [round(detection.center_px[0], 3), round(detection.center_px[1], 3)],
        "center_mm": None
        if detection.center_mm is None
        else [round(detection.center_mm[0], 3), round(detection.center_mm[1], 3)],
        "yaw_deg": round(detection.yaw_deg, 3),
        "area_px": round(detection.area_px, 2),
        "size_px": [round(detection.size_px[0], 3), round(detection.size_px[1], 3)],
        "side_px": round(detection.side_px, 3),
        "squareness": round(detection.squareness, 4),
        "solidity": round(detection.solidity, 4),
        "fill_ratio": round(detection.fill_ratio, 4),
        "confidence": round(detection.confidence, 4),
    }


@dataclass(frozen=True)
class DemoArtifacts:
    config: AppConfig
    image: np.ndarray
    result: VisionResult
    run: SimulationRun
    output_dir: Path
    raw_image_path: Path
    annotated_path: Path
    observations_path: Path
    simulation_frame_paths: tuple[Path, ...]
    log_path: Path
    summary_path: Path


def run_demo(
    config_path: str | Path | None = None,
    output_dir: str | Path = "outputs/demo",
) -> DemoArtifacts:
    """Generate the synthetic scene, label it, then execute every detected target."""

    config = load_config(default_config_path() if config_path is None else config_path)
    calibration = NominalCalibration(config.calibration)
    output = Path(output_dir)
    raw_path = output / "raw" / "desk_demo.png"
    image = make_synthetic_scene(config, calibration)
    imwrite_any(raw_path, image)
    # Analyse the saved PNG so a later replay starts from identical pixels.
    image = imread_color(raw_path)
    result = analyze_nominal(image, config, calibration, frame_id=1)
    if not result.targets:
        raise RuntimeError(
            "synthetic demo produced no detections; check detector HSV ranges or min_area_px"
        )

    annotations_dir = output / "annotations"
    annotated_path = output / "annotated" / "desk_demo_labeled.jpg"
    annotated = render_annotation(image, result, config)
    imwrite_any(annotated_path, annotated, jpeg_quality=94)
    observations_path = annotations_dir / "observations.jsonl"
    observations_path.parent.mkdir(parents=True, exist_ok=True)
    observations_path.write_text(
        "\n".join(target.to_json_line() for target in result.targets) + "\n", encoding="utf-8"
    )
    write_json(
        annotations_dir / "vision_labels.json",
        {
            "mode": "nominal_mock",
            "mock_only": True,
            "frame_id": result.frame_id,
            "stamp_ms": result.stamp_ms,
            "calibration_id": result.calib_id,
            "note": "Nominal offline mapping; not a real camera calibration.",
            "targets": [target.to_dict() for target in result.targets],
            "detections": [_detection_payload(item) for item in result.detections],
        },
    )

    run = execute_targets(result.targets, config)
    simulation_dir = output / "simulation"
    frame_paths: list[Path] = []
    for report in run.cycles:
        plan = report.plan
        name = f"sim_target_{plan.cycle:02d}_{plan.target.class_id}.jpg"
        frame = render_simulation_frame(
            image,
            config,
            calibration,
            plan,
            len(plan.steps),
            vision_result=result,
            total_cycles=len(run.cycles),
        )
        path = simulation_dir / name
        imwrite_any(path, frame, jpeg_quality=94)
        frame_paths.append(path)

    log_path = output / "logs" / "simulation_log.jsonl"
    write_jsonl(log_path, run.logs)
    summary_path = write_json(output / "simulation_summary.json", run_summary(run, config))
    return DemoArtifacts(
        config=config,
        image=image,
        result=result,
        run=run,
        output_dir=output,
        raw_image_path=raw_path,
        annotated_path=annotated_path,
        observations_path=observations_path,
        simulation_frame_paths=tuple(frame_paths),
        log_path=log_path,
        summary_path=summary_path,
    )


@dataclass(frozen=True)
class SimulateArtifacts:
    config: AppConfig
    image: np.ndarray
    result: VisionResult
    run: SimulationRun
    output_dir: Path
    frame_paths: tuple[Path, ...]
    log_path: Path
    summary_path: Path
    ingest_rejected: tuple[dict[str, Any], ...]
    freshness_mode: str


def simulate_file(
    input_path: str | Path,
    image_path: str | Path,
    config_path: str | Path | None = None,
    output_dir: str | Path = "outputs/replay",
    *,
    replay: bool = False,
    max_age_ms: int = DEFAULT_MAX_AGE_MS,
) -> SimulateArtifacts:
    """Ingest a target JSONL, reject unsafe records, and simulate the accepted ones."""

    config = load_config(default_config_path() if config_path is None else config_path)
    calibration = NominalCalibration(config.calibration)
    now_ms = monotonic_ms()
    ingestion = ingest_jsonl(
        input_path, config, now_ms=now_ms, max_age_ms=max_age_ms, replay=replay
    )
    run = execute_targets(list(ingestion.accepted), config)
    image = imread_color(image_path)
    expected_shape = (calibration.height_px, calibration.width_px)
    if image.shape[:2] != expected_shape:
        raise ValueError(
            f"simulation background must be {calibration.width_px}x{calibration.height_px}; "
            f"got {image.shape[1]}x{image.shape[0]}"
        )
    # The scene analysis is only for drawing boxes/yaw.  The wire targets above
    # remain the authoritative input to the controller mock.
    vision_result = analyze_nominal(image, config, calibration, frame_id=1)
    output = Path(output_dir)
    frame_paths: list[Path] = []
    for report in run.cycles:
        plan = report.plan
        path = output / "simulation" / f"sim_target_{plan.cycle:02d}_{plan.target.class_id}.jpg"
        frame = render_simulation_frame(
            image,
            config,
            calibration,
            plan,
            len(plan.steps),
            vision_result=vision_result,
            total_cycles=len(run.cycles),
        )
        imwrite_any(path, frame, jpeg_quality=94)
        frame_paths.append(path)
    log_path = write_jsonl(output / "logs" / "simulation_log.jsonl", run.logs)
    summary = run_summary(run, config)
    summary["freshness_mode"] = "offline_replay_unchecked" if replay else "checked"
    summary["max_age_ms"] = max_age_ms if not replay else None
    summary["ingest_rejected_count"] = len(ingestion.rejected)
    summary["ingest_rejected"] = list(ingestion.rejected)
    summary["input"] = str(Path(input_path))
    summary["image"] = str(Path(image_path))
    summary_path = write_json(output / "simulation_summary.json", summary)
    return SimulateArtifacts(
        config=config,
        image=image,
        result=vision_result,
        run=run,
        output_dir=output,
        frame_paths=tuple(frame_paths),
        log_path=log_path,
        summary_path=summary_path,
        ingest_rejected=ingestion.rejected,
        freshness_mode="offline_replay_unchecked" if replay else "checked",
    )


def _expand_inputs(inputs: list[str]) -> list[Path]:
    paths: list[Path] = []
    seen: set[str] = set()
    for raw in inputs:
        item = Path(raw)
        if item.is_dir():
            candidates = sorted(
                child
                for child in item.iterdir()
                if child.is_file() and child.suffix.lower() in IMAGE_SUFFIXES
            )
        elif item.is_file():
            candidates = [item]
        else:
            raise FileNotFoundError(f"input does not exist: {raw}")
        for candidate in candidates:
            key = str(candidate.resolve()).lower()
            if key not in seen:
                seen.add(key)
                paths.append(candidate)
    return paths


@dataclass(frozen=True)
class SampleArtifacts:
    config: AppConfig
    output_dir: Path
    annotated_paths: tuple[Path, ...]
    labels_path: Path
    summary_path: Path
    results: tuple[tuple[Path, VisionResult], ...]


def annotate_samples(
    inputs: list[str | Path],
    config_path: str | Path | None = None,
    output_dir: str | Path = "outputs/samples",
) -> SampleArtifacts:
    """Label real sample photos in pixel terms, without inventing millimetres."""

    config = load_config(default_config_path() if config_path is None else config_path)
    paths = _expand_inputs([str(item) for item in inputs])
    if not paths:
        raise ValueError("no supported images were found in the supplied inputs")
    output = Path(output_dir)
    annotated_dir = output / "annotated"
    labels: list[dict[str, Any]] = []
    annotated_paths: list[Path] = []
    results: list[tuple[Path, VisionResult]] = []
    used_names: set[str] = set()
    for frame_id, path in enumerate(paths, start=1):
        image = imread_color(path)
        result = label_sample(image, config, frame_id=frame_id)
        stem = path.stem
        candidate = f"{stem}_labeled.jpg"
        suffix = 2
        while candidate.lower() in used_names:
            candidate = f"{stem}_labeled_{suffix}.jpg"
            suffix += 1
        used_names.add(candidate.lower())
        annotated_path = annotated_dir / candidate
        rendered = render_annotation(image, result, config)
        imwrite_any(annotated_path, rendered, jpeg_quality=93)
        annotated_paths.append(annotated_path)
        results.append((path, result))
        for detection in result.detections:
            labels.append(
                {
                    "schema": "sample_labels/v1",
                    "frame_id": frame_id,
                    "image": str(path),
                    "target_id": detection.target_id,
                    "class_id": detection.class_id,
                    "bin_id": detection.bin_id,
                    "center_px": [round(detection.center_px[0], 3), round(detection.center_px[1], 3)],
                    "yaw_image_deg": round(detection.yaw_deg, 3),
                    "area_px": round(detection.area_px, 2),
                    "side_px": round(detection.side_px, 3),
                    "squareness": round(detection.squareness, 4),
                    "solidity": round(detection.solidity, 4),
                    "fill_ratio": round(detection.fill_ratio, 4),
                    "confidence": round(detection.confidence, 4),
                }
            )
    labels_path = write_jsonl(output / "sample_labels.jsonl", labels)
    summary_path = write_json(
        output / "samples_summary.json",
        {
            "mode": "sample_only",
            "calibrated": False,
            "note": "Pixel-plane labels for early sample collection; no contract target or mm value is produced.",
            "frames": [
                {
                    "frame_id": index,
                    "image": str(path),
                    "detections": len(result.detections),
                    "result_mode": result.mode,
                }
                for index, (path, result) in enumerate(results, start=1)
            ],
        },
    )
    return SampleArtifacts(
        config=config,
        output_dir=output,
        annotated_paths=tuple(annotated_paths),
        labels_path=labels_path,
        summary_path=summary_path,
        results=tuple(results),
    )
