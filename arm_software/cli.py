"""Command line entry point for the 50 mm cube vision toolkit."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .camera import VideoSource, probe_cameras
from .camera_eval import compare_camera_reports, evaluate_camera
from .config import ConfigError, default_config_path, load_config
from .contracts import DEFAULT_MAX_AGE_MS, ingest_jsonl
from .geometry import NominalCalibration
from .io_utils import imread_color, imwrite_any
from .preview import DesktopPreview, PreviewUnavailable
from .render import render_simulation_frame
from .simulation import SimulationRun
from .vision import VisionResult, monotonic_ms
from .workflows import (
    DemoArtifacts,
    SimulateArtifacts,
    annotate_samples,
    run_demo,
    simulate_file,
)


def _print_error(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)


def _config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        type=Path,
        default=default_config_path(),
        help="JSON configuration (default: config/demo.json)",
    )


def _show_static(images: list[Path]) -> None:
    """Best-effort Tk preview; saving artifacts never depends on a GUI."""

    try:
        with DesktopPreview("Vision preview", max_width=1280, max_height=800) as preview:
            for index, path in enumerate(images, start=1):
                try:
                    image = imread_color(path)
                except ValueError:
                    continue
                preview.set_title(f"Vision preview {index}/{len(images)} - any key: next, q: quit")
                preview.show(image)
                key = preview.wait(0)
                if key in ("\x1b", "q"):
                    break
    except PreviewUnavailable as exc:
        print(f"Preview unavailable (images were still saved): {exc}")


def _play_simulation(
    image: np.ndarray,
    config,
    result: VisionResult,
    run: SimulationRun,
) -> None:
    """Animate the mock states in one desktop window. q or Esc stops playback."""

    window = "Offline pick-and-place mock - q/Esc: stop"
    calibration = NominalCalibration(config.calibration)
    try:
        with DesktopPreview(window, max_width=1290, max_height=720) as preview:
            for report in run.cycles:
                plan = report.plan
                for completed in range(0, len(plan.steps) + 1):
                    frame = render_simulation_frame(
                        image,
                        config,
                        calibration,
                        plan,
                        completed,
                        vision_result=result,
                        total_cycles=len(run.cycles),
                    )
                    preview.show(frame)
                    if completed == 0:
                        delay = 480
                    else:
                        delay = max(260, min(800, int(plan.steps[completed - 1].sim_ms * 0.65)))
                    if preview.pump(delay) in ("\x1b", "q"):
                        return
                if preview.pump(500) in ("\x1b", "q"):
                    return
    except PreviewUnavailable as exc:
        print(f"Live preview unavailable (frames were still saved): {exc}")


def _cmd_demo(args: argparse.Namespace) -> int:
    artifacts = run_demo(args.config, args.output)
    print("DEMO COMPLETE - 50 mm yellow/green/blue, 700x500x400 mm venue, offline mock only")
    print(f"config        : {args.config}")
    print(f"raw image     : {artifacts.raw_image_path}")
    print(f"annotated     : {artifacts.annotated_path}")
    print(f"contract JSONL: {artifacts.observations_path}  ({len(artifacts.result.targets)} targets)")
    for target in artifacts.result.targets:
        print(
            f"  frame {target.frame_id:04d} / target {target.target_id:02d}: "
            f"{target.class_id:<5} X={target.x_mm:7.2f} Y={target.y_mm:7.2f} "
            f"yaw={target.yaw_deg:5.1f} -> bin {artifacts.config.color(target.class_id).bin_id}"
        )
    for path in artifacts.simulation_frame_paths:
        print(f"sim frame     : {path}")
    print(f"log           : {artifacts.log_path}  ({len(artifacts.run.logs)} step records)")
    print(f"summary       : {artifacts.summary_path}")
    print("Next: add --show to animate the mock motion in an OpenCV window.")
    if args.show:
        _play_simulation(artifacts.image, artifacts.config, artifacts.result, artifacts.run)
    return 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    artifacts: SimulateArtifacts = simulate_file(
        args.input,
        args.image,
        args.config,
        args.output,
        replay=args.replay,
        max_age_ms=args.max_age_ms,
    )
    print("OFFLINE REPLAY COMPLETE")
    print(f"freshness     : {artifacts.freshness_mode}")
    print(f"accepted      : {len(artifacts.run.cycles)}")
    print(f"rejected      : {len(artifacts.ingest_rejected) + len(artifacts.run.rejected)}")
    for issue in artifacts.ingest_rejected:
        print(f"  REJECT record {issue['record']}: {', '.join(issue['reasons'])}")
    for issue in artifacts.run.rejected:
        print(f"  REJECT target: {', '.join(issue['reasons'])}")
    for path in artifacts.frame_paths:
        print(f"sim frame     : {path}")
    print(f"log           : {artifacts.log_path}")
    print(f"summary       : {artifacts.summary_path}")
    if args.show and artifacts.run.cycles:
        _play_simulation(artifacts.image, artifacts.config, artifacts.result, artifacts.run)
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    result = ingest_jsonl(
        args.input,
        config,
        now_ms=monotonic_ms(),
        max_age_ms=args.max_age_ms,
        replay=args.replay,
    )
    print(f"ACCEPTED: {len(result.accepted)}")
    for target in result.accepted:
        print(f"  OK  frame {target.frame_id} target {target.target_id} {target.class_id}")
    print(f"REJECTED: {len(result.rejected)}")
    for issue in result.rejected:
        print(f"  NO  record {issue['record']}: {', '.join(issue['reasons'])}")
    if args.replay:
        print("NOTE stale timestamps are ignored only because --replay was supplied.")
    return 0 if not result.rejected else 1


def _cmd_samples(args: argparse.Namespace) -> int:
    artifacts = annotate_samples(args.inputs, args.config, args.output)
    print("SAMPLE LABELS COMPLETE - uncalibrated pixel labels only")
    for path, result in artifacts.results:
        print(f"[frame {result.frame_id:04d}] {path}: {len(result.detections)} contour(s)")
        for det in result.detections:
            print(
                f"  #{det.target_id} {det.class_id:<5} center_px=({det.center_px[0]:.1f}, "
                f"{det.center_px[1]:.1f}) yaw_image={det.yaw_deg:.1f} deg"
            )
    print(f"annotated     : {artifacts.output_dir / 'annotated'}")
    print(f"labels        : {artifacts.labels_path}")
    print(f"summary       : {artifacts.summary_path}")
    if args.show:
        _show_static(list(artifacts.annotated_paths))
    return 0


def _cmd_capture(args: argparse.Namespace) -> int:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    window = "Micro-cube sample capture - SPACE/s: save, q/Esc: quit"
    saved = 0
    stamp = time.strftime("%Y%m%d_%H%M%S")
    source: VideoSource | None = None
    try:
        source = VideoSource(
            camera=args.camera,
            backend=args.backend,
            width=args.width,
            height=args.height,
            fps=args.fps,
        )
        if not source.opened:
            _print_error(
                f"cannot open camera index {args.camera}; check camera-scan or use a photo in samples"
            )
            return 2
        with DesktopPreview(window, max_width=960, max_height=640) as desktop_preview:
            while True:
                ok, frame = source.read()
                if not ok or frame is None:
                    _print_error("camera stopped returning frames")
                    break
                preview_frame = frame.copy()
                cv2.rectangle(preview_frame, (0, 0), (preview_frame.shape[1], 42), (25, 28, 32), -1)
                cv2.putText(
                    preview_frame,
                    f"SPACE/s: save   q/Esc: quit   saved: {saved}   camera: {args.camera}",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (240, 243, 246),
                    1,
                    cv2.LINE_AA,
                )
                desktop_preview.show(preview_frame)
                key = desktop_preview.pump(1)
                if key in ("\x1b", "q"):
                    break
                if key in (" ", "s"):
                    saved += 1
                    path = output / f"{args.prefix}_{stamp}_{saved:02d}.jpg"
                    imwrite_any(path, frame, jpeg_quality=93)
                    print(f"saved {path}")
                    if args.count and saved >= args.count:
                        break
    except PreviewUnavailable as exc:
        _print_error(f"camera preview unavailable: {exc}")
        return 2
    finally:
        if source is not None:
            source.release()
    print(f"captured {saved} frame(s) in {output}")
    if saved:
        print("Next: python -m arm_software samples --input", output, "--show")
    return 0


def _cmd_camera_scan(args: argparse.Namespace) -> int:
    probes = probe_cameras(args.max_index, backend=args.backend)
    opened = [probe for probe in probes if probe.opened]
    print(f"CAMERA SCAN 0..{args.max_index}  backend={args.backend}  accessible={len(opened)}")
    for probe in probes:
        if probe.opened:
            print(
                f"  camera {probe.index}: OPEN  {probe.width_px}x{probe.height_px}  "
                f"reported_fps={probe.reported_fps}  backend={probe.backend}"
            )
        else:
            reason = f"  ({probe.error})" if probe.error else ""
            print(f"  camera {probe.index}: unavailable{reason}")
    if opened:
        print(f"Next: python -m arm_software camera-test --camera {opened[0].index} --show")
        return 0
    _print_error("no accessible camera was found; close other camera apps or try --backend dshow")
    return 1


def _cmd_camera_test(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    eval_cfg = config.camera_eval
    width = eval_cfg.requested_width if args.width is None else args.width
    height = eval_cfg.requested_height if args.height is None else args.height
    fps = eval_cfg.requested_fps if args.fps is None else args.fps
    duration = eval_cfg.sample_seconds if args.duration is None else args.duration
    source = VideoSource(
        camera=None if args.video is not None else args.camera,
        path=args.video,
        backend=args.backend,
        width=width,
        height=height,
        fps=fps,
    )
    if not source.opened:
        source.release()
        _print_error("camera/video could not be opened; run camera-scan or try --backend dshow")
        return 2
    label = args.label or Path(args.output).name or source.source_label
    artifacts = evaluate_camera(
        source,
        config,
        args.output,
        label=label,
        show=args.show,
        sample_seconds=duration,
    )
    report = artifacts.report
    runtime = report["runtime"]
    quality = report["image_quality"]
    negotiated = report["source"]["negotiated"]
    print(f"CAMERA TEST COMPLETE  status={report['status']}")
    print(f"label         : {report['label']}")
    print(f"source        : {report['source']['source']} ({report['source']['actual_backend']})")
    print(
        f"negotiated    : {negotiated['width_px']}x{negotiated['height_px']} "
        f"reported_fps={negotiated['reported_fps']} fourcc={negotiated['fourcc']!r}"
    )
    print(
        f"measured      : {report['sampling']['frames_measured']} frames / "
        f"{report['sampling']['measured_seconds']:.2f} s -> "
        f"{runtime['actual_fps_including_processing']:.2f} fps"
    )
    latency = runtime["vision_latency_ms"]
    print(
        f"vision latency: mean={latency['mean']} ms  p95={latency['p95']} ms  "
        f"max={latency['max']} ms"
    )
    print(
        f"image quality : brightness={quality['brightness_mean']}  "
        f"overexposed={quality['overexposed_fraction_mean']}  "
        f"underexposed={quality['underexposed_fraction_mean']}  "
        f"sharpness={quality['sharpness_laplacian_median']}"
    )
    for class_id, stats in report["classes"].items():
        side = stats["apparent_side_px"]
        if side is None:
            print(f"  {class_id:<6}: not seen")
        else:
            print(
                f"  {class_id:<6}: presence={stats['presence_ratio'] * 100:.0f}%  "
                f"side_mean={side['mean']:.2f} px  "
                f"center_jitter={stats['center_jitter_px_rms']:.3f} px  "
                f"yaw_jitter={stats['orientation_jitter_deg_std']:.2f} deg"
            )
    for warning in report["warnings"]:
        print(f"WARNING: {warning}")
    print(f"report        : {artifacts.report_path}")
    if artifacts.annotated_snapshot_path is not None:
        print(f"snapshots     : {artifacts.raw_snapshot_path} ; {artifacts.annotated_snapshot_path}")
    return 0


def _cmd_camera_compare(args: argparse.Namespace) -> int:
    report_paths: list[Path] = []
    for raw in args.inputs:
        path = Path(raw)
        if path.is_dir():
            report_paths.extend(path.rglob("camera_report.json"))
        elif path.is_file():
            report_paths.append(path)
        else:
            raise FileNotFoundError(f"input does not exist: {raw}")
    markdown = compare_camera_reports(report_paths, args.output)
    print(markdown)
    if args.output is not None:
        print(f"comparison saved: {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m arm_software",
        description="50 mm yellow/green/blue cube vision in a 700x500x400 mm venue: camera selection, tuning, contract, mock pick-place.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="generate synthetic samples and a full mock run")
    _config_argument(demo)
    demo.add_argument("--output", type=Path, default=Path("outputs/demo"), help="output directory")
    demo.add_argument("--show", action="store_true", help="animate mock states in an OpenCV window")
    demo.set_defaults(handler=_cmd_demo)

    simulate = subparsers.add_parser("simulate", help="replay contract JSONL on a nominal background")
    _config_argument(simulate)
    simulate.add_argument("--input", type=Path, required=True, help="vision target JSONL")
    simulate.add_argument("--image", type=Path, required=True, help="nominal-resolution background image")
    simulate.add_argument("--output", type=Path, default=Path("outputs/replay"), help="output directory")
    simulate.add_argument("--replay", action="store_true", help="offline replay: validate fields but ignore stamp age")
    simulate.add_argument("--max-age-ms", type=int, default=DEFAULT_MAX_AGE_MS, help="maximum live coordinate age")
    simulate.add_argument("--show", action="store_true", help="animate accepted mock cycles in an OpenCV window")
    simulate.set_defaults(handler=_cmd_simulate)

    validate = subparsers.add_parser("validate", help="check JSONL records against the shared contract")
    _config_argument(validate)
    validate.add_argument("--input", type=Path, required=True, help="vision target JSONL")
    validate.add_argument("--replay", action="store_true", help="ignore monotonic timestamp age for offline files")
    validate.add_argument("--max-age-ms", type=int, default=DEFAULT_MAX_AGE_MS)
    validate.set_defaults(handler=_cmd_validate)

    samples = subparsers.add_parser(
        "samples", aliases=["annotate"], help="label real sample photos: colour, centre, orientation"
    )
    _config_argument(samples)
    samples.add_argument("--input", dest="inputs", nargs="+", required=True, help="image files and/or directories")
    samples.add_argument("--output", type=Path, default=Path("outputs/samples"), help="output directory")
    samples.add_argument("--show", action="store_true", help="show annotated images, any key advances")
    samples.set_defaults(handler=_cmd_samples)

    capture = subparsers.add_parser("capture", help="optional webcam capture of raw sample photos")
    _config_argument(capture)
    capture.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default 0)")
    capture.add_argument("--backend", choices=("auto", "dshow", "msmf"), default="auto")
    capture.add_argument("--width", type=int, default=None)
    capture.add_argument("--height", type=int, default=None)
    capture.add_argument("--fps", type=float, default=None)
    capture.add_argument("--output", type=Path, default=Path("outputs/captures"))
    capture.add_argument("--prefix", default="sample", help="filename prefix")
    capture.add_argument("--count", type=int, default=0, help="stop after N saved photos; 0 = manual quit")
    capture.set_defaults(handler=_cmd_capture)

    scan = subparsers.add_parser("camera-scan", help="probe camera indices and show first-frame resolution")
    scan.add_argument("--max-index", type=int, default=4, help="try indices 0..max-index inclusive")
    scan.add_argument("--backend", choices=("auto", "dshow", "msmf"), default="auto")
    scan.set_defaults(handler=_cmd_camera_scan)

    camera_test = subparsers.add_parser(
        "camera-test", help="score a camera on exposure, sharpness, latency and 50 mm cube recognition"
    )
    _config_argument(camera_test)
    camera_test.add_argument("--camera", type=int, default=0)
    camera_test.add_argument("--video", type=Path, default=None, help="evaluate a recorded video instead of a live camera")
    camera_test.add_argument("--backend", choices=("auto", "dshow", "msmf"), default="auto")
    camera_test.add_argument("--label", default=None, help="candidate name shown in camera-compare")
    camera_test.add_argument("--width", type=int, default=None, help="requested width; default from config camera_eval")
    camera_test.add_argument("--height", type=int, default=None)
    camera_test.add_argument("--fps", type=float, default=None)
    camera_test.add_argument("--duration", type=float, default=None, help="measured seconds; default from config")
    camera_test.add_argument("--output", type=Path, default=Path("outputs/camera_eval/camera_0"))
    camera_test.add_argument("--show", action="store_true", help="show a live overlay while testing (may lower FPS)")
    camera_test.set_defaults(handler=_cmd_camera_test)

    compare = subparsers.add_parser("camera-compare", help="build a Markdown shortlist from camera-test reports")
    compare.add_argument("--input", dest="inputs", nargs="+", default=[Path("outputs/camera_eval")], help="report files or directories")
    compare.add_argument("--output", type=Path, default=Path("outputs/camera_eval/comparison.md"))
    compare.set_defaults(handler=_cmd_camera_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (ConfigError, ValueError, FileNotFoundError, RuntimeError) as exc:
        _print_error(str(exc))
        return 2
