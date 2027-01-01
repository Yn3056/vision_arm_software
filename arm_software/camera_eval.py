"""Repeatable camera shortlist test for the 50 mm yellow/green/blue task.

The scorecard separates two questions:

1. Is the camera stream usable at all? (frames, FPS, exposure, sharpness, latency)
2. Can the vision pipeline see the 50 mm cubes? (presence, apparent side length,
   centre jitter, orientation jitter, per colour)

A report with no cubes in view is explicitly "sensor_ok_no_targets", never a
pass/fail claim about recognition.  Keep lighting, distance and cube positions
identical when comparing candidate cameras.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from .config import AppConfig
from .io_utils import imwrite_any
from .pipeline import VisionPipeline
from .preview import DesktopPreview, PreviewUnavailable
from .render import render_annotation
from .vision import Detection, VisionResult, monotonic_ms


@dataclass(frozen=True)
class CameraEvalArtifacts:
    report: dict[str, Any]
    report_path: Path
    raw_snapshot_path: Path | None
    annotated_snapshot_path: Path | None


@dataclass
class _ClassTrack:
    counts: list[int] = field(default_factory=list)
    centers: list[tuple[float, float]] = field(default_factory=list)
    orientations: list[float] = field(default_factory=list)
    sides: list[float] = field(default_factory=list)
    areas: list[float] = field(default_factory=list)
    confidences: list[float] = field(default_factory=list)


def frame_quality_metrics(frame_bgr: np.ndarray) -> dict[str, float]:
    """Cheap per-frame exposure/blur indicators used only for camera screening."""

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    values = gray.astype(np.float32)
    return {
        "brightness_mean": float(values.mean()),
        "overexposed_fraction": float(np.mean(values >= 250.0)),
        "underexposed_fraction": float(np.mean(values <= 10.0)),
        "sharpness_laplacian_var": float(cv2.Laplacian(values, cv2.CV_32F).var()),
    }


def _mean_or_none(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _rounded(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(float(value), digits)


def _live_preview(
    frame: np.ndarray,
    result: VisionResult,
    config: AppConfig,
    frames: int,
    elapsed_s: float,
    latency_ms: float,
    duration_s: float,
) -> np.ndarray:
    preview = frame.copy()
    height, width = preview.shape[:2]
    for det in result.detections:
        pts = np.round(np.asarray(det.corners_px, dtype=np.float64)).astype(np.int32)
        cv2.polylines(preview, [pts], True, (35, 35, 40), 4, cv2.LINE_AA)
        cv2.polylines(preview, [pts], True, (232, 72, 232), 2, cv2.LINE_AA)
        cv2.circle(preview, (int(round(det.center_px[0])), int(round(det.center_px[1]))), 3, (255, 255, 255), -1, cv2.LINE_AA)
        text = f"{det.class_id} side={det.side_px:.1f}px conf={det.confidence:.2f}"
        tx = max(2, min(int(det.center_px[0] + 8), max(2, width - 230)))
        ty = max(16, int(det.center_px[1] - 8))
        cv2.putText(preview, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 35), 3, cv2.LINE_AA)
        cv2.putText(preview, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (250, 250, 250), 1, cv2.LINE_AA)
    overlay = preview.copy()
    cv2.rectangle(overlay, (0, 0), (width, 44), (25, 28, 32), -1)
    cv2.addWeighted(overlay, 0.82, preview, 0.18, 0, preview)
    fps = frames / elapsed_s if elapsed_s > 0 else 0.0
    hud = (
        f"CAMERA TEST  {elapsed_s:4.1f}/{duration_s:4.1f}s   fps {fps:4.1f}"
        f"   detections {len(result.detections)}   vox {latency_ms:5.1f} ms   q: quit"
    )
    cv2.putText(preview, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (242, 243, 246), 1, cv2.LINE_AA)
    return preview


def _summarize_class(track: _ClassTrack, frame_count: int, cube_side_mm: float) -> dict[str, Any]:
    present = len(track.centers)
    result: dict[str, Any] = {
        "frames_present": present,
        "presence_ratio": (present / frame_count) if frame_count else 0.0,
        "mean_count_per_frame": float(np.mean(track.counts)) if track.counts else 0.0,
        "max_count_in_one_frame": int(max(track.counts)) if track.counts else 0,
        "apparent_side_px": None,
        "area_px": None,
        "shape_confidence_mean": _rounded(_mean_or_none(track.confidences)),
        "center_jitter_px_rms": None,
        "center_max_deviation_px": None,
        "orientation_jitter_deg_std": None,
        "orientation_max_deviation_deg": None,
        "estimated_mm_per_px_if_square": None,
    }
    if not track.centers:
        return result
    sides = np.asarray(track.sides, dtype=np.float64)
    result["apparent_side_px"] = {
        "mean": round(float(sides.mean()), 3),
        "std": round(float(sides.std()), 3),
        "min": round(float(sides.min()), 3),
        "max": round(float(sides.max()), 3),
    }
    areas = np.asarray(track.areas, dtype=np.float64)
    result["area_px"] = {
        "mean": round(float(areas.mean()), 3),
        "std": round(float(areas.std()), 3),
    }
    centers = np.asarray(track.centers, dtype=np.float64)
    mean_center = centers.mean(axis=0)
    deviation = np.linalg.norm(centers - mean_center, axis=1)
    result["center_jitter_px_rms"] = round(float(np.sqrt(np.mean(deviation**2))), 3)
    result["center_max_deviation_px"] = round(float(deviation.max()), 3)
    angles = np.asarray(track.orientations, dtype=np.float64)
    four_theta = np.deg2rad(angles * 4.0)
    mean_theta = np.rad2deg(np.arctan2(np.sin(four_theta).mean(), np.cos(four_theta).mean())) / 4.0 % 90.0
    wrapped = ((angles - mean_theta + 45.0) % 90.0) - 45.0
    result["orientation_jitter_deg_std"] = round(float(np.sqrt(np.mean(wrapped**2))), 3)
    result["orientation_max_deviation_deg"] = round(float(np.abs(wrapped).max()), 3)
    result["estimated_mm_per_px_if_square"] = round(float(cube_side_mm / sides.mean()), 5)
    return result


def _class_checks(stats: dict[str, Any], config: AppConfig) -> dict[str, bool]:
    cfg = config.camera_eval
    present = stats["frames_present"] > 0
    side = stats["apparent_side_px"]
    return {
        "present": bool(present),
        "presence_ok": bool(stats["presence_ratio"] >= cfg.min_presence_ratio),
        "side_px_ok": bool(side is not None and side["mean"] >= cfg.min_cube_side_px),
        "center_stable": bool(
            present and stats["center_jitter_px_rms"] is not None
            and stats["center_jitter_px_rms"] <= cfg.max_center_jitter_px
        ),
        "orientation_stable": bool(
            present and stats["orientation_jitter_deg_std"] is not None
            and stats["orientation_jitter_deg_std"] <= cfg.max_orientation_jitter_deg
        ),
    }


def evaluate_camera(
    source: Any,
    config: AppConfig,
    output_dir: str | Path,
    *,
    label: str | None = None,
    show: bool = False,
    sample_seconds: float | None = None,
) -> CameraEvalArtifacts:
    """Read live frames, run the real pixel detector, and write a JSON scorecard.

    ``source`` only needs ``read() -> (ok, frame)``, ``describe() -> dict`` and
    ``release()``.  That makes the same evaluator work for a laptop webcam,
    another UVC camera, or a recorded video used as a deterministic stand-in.
    """

    if sample_seconds is not None and sample_seconds <= 0:
        raise ValueError("sample_seconds must be > 0")
    eval_cfg = config.camera_eval
    duration_s = float(sample_seconds if sample_seconds is not None else eval_cfg.sample_seconds)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    info = source.describe()
    label = label or str(info.get("source", "camera"))
    pipeline = VisionPipeline(config, mode="uncalibrated")
    tracks = {class_id: _ClassTrack() for class_id in config.class_ids}

    frame_id = 0
    frames_with_any = 0
    failed_reads = 0
    latencies: list[float] = []
    read_times: list[float] = []
    quality_rows: list[dict[str, float]] = []
    best_frame: np.ndarray | None = None
    best_result: VisionResult | None = None
    best_score: tuple[float, ...] | None = None
    aborted = False
    show_active = show
    window = "micro-cube camera test - q/Esc: stop"
    desktop_preview: DesktopPreview | None = None
    warmup_ok = 0
    warnings: list[str] = []
    try:
        for _ in range(eval_cfg.warmup_frames):
            ok, _frame = source.read()
            if not ok:
                break
            warmup_ok += 1
        if warmup_ok < eval_cfg.warmup_frames:
            warnings.append(
                f"only {warmup_ok}/{eval_cfg.warmup_frames} warm-up frames could be read"
            )
        if show_active:
            try:
                desktop_preview = DesktopPreview(window, max_width=960, max_height=660)
            except PreviewUnavailable as exc:
                show_active = False
                warnings.append(f"desktop preview unavailable; measurement continued without it ({exc})")
        start = time.perf_counter()
        while time.perf_counter() - start < duration_s:
            read_start = time.perf_counter()
            ok, frame = source.read()
            read_ms = (time.perf_counter() - read_start) * 1000.0
            if not ok or frame is None:
                failed_reads += 1
                if failed_reads >= 3:
                    break
                continue
            failed_reads = 0
            frame_id += 1
            stamp_ms = monotonic_ms()
            vision_start = time.perf_counter_ns()
            result = pipeline.analyze(frame, frame_id=frame_id, stamp_ms=stamp_ms)
            latency_ms = (time.perf_counter_ns() - vision_start) / 1_000_000.0
            quality = frame_quality_metrics(frame)
            latencies.append(latency_ms)
            read_times.append(read_ms)
            quality_rows.append(quality)
            if result.detections:
                frames_with_any += 1
            grouped: dict[str, list[Detection]] = {class_id: [] for class_id in config.class_ids}
            for detection in result.detections:
                grouped[detection.class_id].append(detection)
            for class_id, track in tracks.items():
                items = grouped[class_id]
                track.counts.append(len(items))
                if not items:
                    continue
                primary = max(items, key=lambda item: item.area_px)
                track.centers.append(primary.center_px)
                track.orientations.append(primary.yaw_deg)
                track.sides.append(primary.side_px)
                track.areas.append(primary.area_px)
                track.confidences.append(primary.confidence)
            score = (
                float(len(result.detections)),
                float(sum(item.confidence for item in result.detections)),
                -quality["overexposed_fraction"],
                quality["sharpness_laplacian_var"],
            )
            if best_score is None or score > best_score:
                best_score = score
                best_frame = frame.copy()
                best_result = result
            if show_active:
                try:
                    elapsed_now = time.perf_counter() - start
                    preview = _live_preview(frame, result, config, frame_id, elapsed_now, latency_ms, duration_s)
                    assert desktop_preview is not None
                    desktop_preview.show(preview)
                    key = desktop_preview.pump(1)
                    if key in ("\x1b", "q"):
                        aborted = True
                        break
                except PreviewUnavailable as exc:
                    show_active = False
                    warnings.append(f"desktop preview stopped unexpectedly; measurement continued ({exc})")
        elapsed = max(1e-9, time.perf_counter() - start)
    finally:
        source.release()
        if desktop_preview is not None:
            desktop_preview.close()

    frame_count = len(latencies)
    actual_fps = frame_count / elapsed if frame_count else 0.0
    if frame_count:
        latency_summary: dict[str, float | None] = {
            "mean": round(float(np.mean(latencies)), 3),
            "p95": round(float(np.percentile(latencies, 95)), 3),
            "max": round(float(np.max(latencies)), 3),
        }
        quality_summary: dict[str, float | None] = {
            "brightness_mean": round(float(np.mean([row["brightness_mean"] for row in quality_rows])), 3),
            "overexposed_fraction_mean": round(float(np.mean([row["overexposed_fraction"] for row in quality_rows])), 5),
            "underexposed_fraction_mean": round(float(np.mean([row["underexposed_fraction"] for row in quality_rows])), 5),
            "sharpness_laplacian_median": round(float(np.median([row["sharpness_laplacian_var"] for row in quality_rows])), 3),
        }
    else:
        latency_summary = {"mean": None, "p95": None, "max": None}
        quality_summary = {
            "brightness_mean": None,
            "overexposed_fraction_mean": None,
            "underexposed_fraction_mean": None,
            "sharpness_laplacian_median": None,
        }
    classes = {
        class_id: _summarize_class(track, frame_count, config.cube.side_mm)
        for class_id, track in tracks.items()
    }
    sensor_checks = {
        "frames_received": bool(frame_count > 0),
        "fps_ok": bool(frame_count > 0 and actual_fps >= eval_cfg.min_fps),
        "latency_p95_ok": bool(
            latency_summary["p95"] is not None and latency_summary["p95"] <= eval_cfg.max_latency_p95_ms
        ),
        "brightness_ok": bool(
            quality_summary["brightness_mean"] is not None
            and quality_summary["brightness_mean"] >= eval_cfg.min_brightness
        ),
        "exposure_ok": bool(
            frame_count > 0
            and quality_summary["overexposed_fraction_mean"] <= eval_cfg.max_overexposed_fraction
            and quality_summary["underexposed_fraction_mean"] <= eval_cfg.max_underexposed_fraction
        ),
        "sharpness_ok": bool(
            quality_summary["sharpness_laplacian_median"] is not None
            and quality_summary["sharpness_laplacian_median"] >= eval_cfg.min_sharpness
        ),
    }
    sensor_ok = all(sensor_checks.values())
    failed_sensor_checks = [name for name, passed in sensor_checks.items() if not passed]
    if failed_sensor_checks:
        warnings.append("sensor checks failed: " + ", ".join(failed_sensor_checks))
    recognition_checks = {class_id: _class_checks(stats, config) for class_id, stats in classes.items()}
    recognition_ok = all(all(checks.values()) for checks in recognition_checks.values())
    if not frame_count:
        status = "unusable"
    elif not sensor_ok:
        status = "rejected_sensor"
    elif not frames_with_any:
        status = "sensor_ok_no_targets"
    elif recognition_ok:
        status = "shortlist"
    else:
        status = "review_detections"

    negotiated = info.get("negotiated", {})
    requested = info.get("requested", {})
    if frames_with_any and status != "shortlist":
        warnings.append("some cubes were seen but not all per-colour stability/size criteria passed")
    if aborted:
        warnings.append("test stopped early by user; treat metrics as partial")
    raw_path: Path | None = None
    annotated_path: Path | None = None
    if best_frame is not None and best_result is not None:
        raw_path = output / "raw_snapshot.jpg"
        annotated_path = output / "annotated_snapshot.jpg"
        imwrite_any(raw_path, best_frame, jpeg_quality=94)
        imwrite_any(annotated_path, render_annotation(best_frame, best_result, config), jpeg_quality=93)
    report_path = output / "camera_report.json"
    report: dict[str, Any] = {
        "schema": "camera_eval/v1",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "label": label,
        "source": info,
        "target": {
            "cube_side_mm": config.cube.side_mm,
            "class_ids": list(config.class_ids),
            "calibration_id": config.calibration.id,
            "calibrated_mm_output": False,
        },
        "sampling": {
            "configured_seconds": duration_s,
            "warmup_frames_requested": eval_cfg.warmup_frames,
            "warmup_frames_read": warmup_ok,
            "measured_seconds": round(elapsed, 4),
            "frames_measured": frame_count,
            "failed_reads_after_warmup": failed_reads,
            "aborted_by_user": aborted,
            "display_enabled": show_active,
        },
        "runtime": {
            "actual_fps_including_processing": round(actual_fps, 3),
            "capture_read_ms_mean": _rounded(_mean_or_none(read_times)),
            "vision_latency_ms": latency_summary,
        },
        "image_quality": quality_summary,
        "detections": {
            "frames_with_any": frames_with_any,
            "ratio": round(frames_with_any / frame_count, 4) if frame_count else 0.0,
        },
        "classes": classes,
        "checks": {
            "sensor": sensor_checks,
            "sensor_ok": sensor_ok,
            "recognition": recognition_checks,
            "recognition_ok": recognition_ok,
        },
        "status": status,
        "warnings": warnings,
        "thresholds": asdict(eval_cfg),
        "artifacts": {
            "report": report_path.name,
            "raw_snapshot": raw_path.name if raw_path is not None else None,
            "annotated_snapshot": annotated_path.name if annotated_path is not None else None,
        },
        "disclaimer": (
            "Screening scorecard, not a metrology certificate. Apparent side_px and "
            "estimated_mm_per_px assume a frontal square view of the 50 mm cube; only an "
            "independent calibration can measure real mm error. Compare cameras with "
            "identical lighting, working distance and cube placement."
        ),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return CameraEvalArtifacts(report, report_path, raw_path, annotated_path)


_STATUS_TEXT = {
    "shortlist": "可进入候选",
    "sensor_ok_no_targets": "相机正常，但未看到方块，需放样件复测",
    "review_detections": "有检测但未全部达标，需人工复核",
    "rejected_sensor": "画面/帧率/延迟有项目未达标",
    "unusable": "读不到画面",
}


def compare_camera_reports(report_paths: Iterable[str | Path], output_path: str | Path | None = None) -> str:
    """Render a Markdown shortlist table from saved camera_report.json files."""

    reports: list[dict[str, Any]] = []
    for raw_path in report_paths:
        path = Path(raw_path)
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(report, dict) and report.get("schema") == "camera_eval/v1":
            reports.append(report)
    if not reports:
        raise ValueError("no camera_report.json (schema camera_eval/v1) was found")
    reports.sort(key=lambda item: str(item.get("label", "")))

    def cell_class(report: dict[str, Any], class_id: str) -> str:
        stats = report.get("classes", {}).get(class_id)
        if not stats or not stats.get("apparent_side_px"):
            return "未见"
        side = stats["apparent_side_px"]["mean"]
        jitter = stats["center_jitter_px_rms"]
        return f"{stats['presence_ratio'] * 100:.0f}% / {side:.1f}px / {jitter:.2f}px"

    lines = [
        "# 摄像头选型对比",
        "",
        "同一光照、拍摄距离、背景和方块摆放条件下运行同一套 `camera-test` 后再比较。",
        "",
        "每色三列的含义：**出现帧比例 / 小方块表观边长均值(px) / 中心抖动 RMS(px)**。",
        "",
        "| 相机 | 实测分辨率 | 实测 FPS | 清晰度 | 延迟 P95(ms) | 黄 | 绿 | 蓝 | 结论 |",
        "|---|---:|---:|---:|---:|---|---|---|---|",
    ]
    for report in reports:
        runtime = report.get("runtime", {})
        quality = report.get("image_quality", {})
        source = report.get("source", {})
        info = source.get("negotiated", {})
        resolution = f"{info.get('width_px')}×{info.get('height_px')}"
        fps = runtime.get("actual_fps_including_processing")
        sharp = quality.get("sharpness_laplacian_median")
        p95 = runtime.get("vision_latency_ms", {}).get("p95")
        lines.append(
            "| {label} | {res} | {fps} | {sharp} | {p95} | {yellow} | {green} | {blue} | {status} |".format(
                label=report.get("label", "?"),
                res=resolution,
                fps=f"{fps:.1f}" if fps is not None else "-",
                sharp=f"{sharp:.1f}" if sharp is not None else "-",
                p95=f"{p95:.2f}" if p95 is not None else "-",
                yellow=cell_class(report, "yellow"),
                green=cell_class(report, "green"),
                blue=cell_class(report, "blue"),
                status=_STATUS_TEXT.get(report.get("status", ""), report.get("status", "?")),
            )
        )
    lines.extend(
        [
            "",
            "## 结论怎么读",
            "",
            "- `可进入候选`：相机画面达标，且三种颜色都满足出现率、最小表观边长和稳定度门槛。",
            "- `相机正常，但未看到方块`：先确认三色 50 mm 方块确实在视场、清晰对焦，再复测；不能据此判定相机识别能力。",
            "- `有检测但未全部达标`：看对应颜色的边长、中心/角度抖动，调整工作距离、光照、曝光或 HSV 后复测。",
            "- 表观边长只是像素分辨率代理量；`estimated_mm_per_px_if_square` 不是标定结果。",
            "",
            "详细数值和每张图的原始/标注快照见各相机输出目录的 `camera_report.json`。",
            "",
        ]
    )
    markdown = "\n".join(lines)
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(markdown, encoding="utf-8")
    return markdown
