"""Load and validate the editable JSON configuration."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """The configuration file is malformed or internally inconsistent."""


def _mapping(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{where} must be an object")
    return value


def _sequence(value: Any, where: str) -> list[Any]:
    if not isinstance(value, list):
        raise ConfigError(f"{where} must be a list")
    return value


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ConfigError(f"{where} must be finite")
    return number


def _integer(value: Any, where: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where} must be an integer")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{where} must be >= {minimum}")
    return value


def _pair(value: Any, where: str) -> tuple[float, float]:
    items = _sequence(value, where)
    if len(items) != 2:
        raise ConfigError(f"{where} must have exactly 2 items")
    return (_number(items[0], f"{where}[0]"), _number(items[1], f"{where}[1]"))


def _triple(value: Any, where: str) -> tuple[float, float, float]:
    items = _sequence(value, where)
    if len(items) != 3:
        raise ConfigError(f"{where} must have exactly 3 items")
    return tuple(_number(item, f"{where}[{index}]") for index, item in enumerate(items))  # type: ignore[return-value]


@dataclass(frozen=True)
class CalibrationSpec:
    id: str
    width_px: int
    height_px: int
    origin_px: tuple[float, float]
    pixels_per_mm: float
    x_axis_px: tuple[float, float]
    y_axis_px: tuple[float, float]
    note: str


@dataclass(frozen=True)
class WorkspaceSpec:
    x_min_mm: float
    x_max_mm: float
    y_min_mm: float
    y_max_mm: float


@dataclass(frozen=True)
class FieldSpec:
    """Venue envelope used by the nominal top-view demo.

    [可修改] 当前按 X×Y×Z = 700×500×400 mm；改场地后同步改
    config/demo.json -> field、workspace、calibration 和 synthetic.blocks。
    """

    x_span_mm: float
    y_span_mm: float
    max_height_mm: float


@dataclass(frozen=True)
class DetectorSpec:
    """Small-target shape gates.

    [可修改] 这些值控制 50 mm 方块在 HSV 分割之后能否进入结果：
    先改 config/demo.json，不要先改这里。字段含义见 docs/tuning_guide.md。
    """

    blur_kernel: int
    morph_kernel: int
    min_area_px: float
    max_area_px: float | None
    min_side_px: float
    max_side_px: float | None
    min_squareness: float
    min_solidity: float
    min_fill_ratio: float


@dataclass(frozen=True)
class ColorSpec:
    class_id: str
    bin_id: str
    bgr: tuple[int, int, int]
    hsv_ranges: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...]


@dataclass(frozen=True)
class BinSpec:
    bin_id: str
    center_mm: tuple[float, float]
    size_mm: tuple[float, float]


@dataclass(frozen=True)
class MotionSpec:
    observation_pose_mm: tuple[float, float, float]
    travel_z_mm: float
    grasp_z_mm: float
    release_z_mm: float
    speed_mm_s: float
    gripper_ms: int
    note: str


@dataclass(frozen=True)
class SyntheticBlock:
    class_id: str
    x_mm: float
    y_mm: float
    yaw_deg: float
    side_mm: float


@dataclass(frozen=True)
class CubeSpec:
    """Physical target definition, used for pixel-size sanity checks.

    [可修改] 当前任务方块为 50 mm x 50 mm x 50 mm；换样件时改 config/demo.json -> cube.side_mm。
    """

    side_mm: float


@dataclass(frozen=True)
class CameraEvalSpec:
    """Thresholds used by the camera-shortlist scorecard.

    [可修改] 场地要求/安装距离确定后，改 config/demo.json 的 camera_eval。
    """

    requested_width: int
    requested_height: int
    requested_fps: float
    sample_seconds: float
    warmup_frames: int
    min_fps: float
    min_cube_side_px: float
    max_center_jitter_px: float
    max_orientation_jitter_deg: float
    min_presence_ratio: float
    max_latency_p95_ms: float
    min_brightness: float
    max_overexposed_fraction: float
    max_underexposed_fraction: float
    min_sharpness: float


@dataclass(frozen=True)
class AppConfig:
    schema_version: str
    calibration: CalibrationSpec
    field: FieldSpec
    workspace: WorkspaceSpec
    detector: DetectorSpec
    colors: tuple[ColorSpec, ...]
    bins: tuple[BinSpec, ...]
    motion: MotionSpec
    synthetic_blocks: tuple[SyntheticBlock, ...]
    cube: CubeSpec
    camera_eval: CameraEvalSpec

    def color(self, class_id: str) -> ColorSpec:
        for color in self.colors:
            if color.class_id == class_id:
                return color
        raise KeyError(class_id)

    def bin(self, bin_id: str) -> BinSpec:
        for bin_spec in self.bins:
            if bin_spec.bin_id == bin_id:
                return bin_spec
        raise KeyError(bin_id)

    @property
    def class_ids(self) -> tuple[str, ...]:
        return tuple(color.class_id for color in self.colors)


def _parse_calibration(raw: Any) -> CalibrationSpec:
    item = _mapping(raw, "calibration")
    axes: list[tuple[float, float]] = []
    for key in ("x_axis_px", "y_axis_px"):
        axis = _pair(item.get(key), f"calibration.{key}")
        norm = math.hypot(*axis)
        if not math.isclose(norm, 1.0, abs_tol=1e-6):
            raise ConfigError(f"calibration.{key} must be a unit direction")
        axes.append(axis)
    if not math.isclose(
        axes[0][0] * axes[1][0] + axes[0][1] * axes[1][1], 0.0, abs_tol=1e-6
    ):
        raise ConfigError("calibration x_axis_px and y_axis_px must be perpendicular")
    scale = _number(item.get("pixels_per_mm"), "calibration.pixels_per_mm")
    if scale <= 0:
        raise ConfigError("calibration.pixels_per_mm must be > 0")
    return CalibrationSpec(
        id=str(item.get("id", "")),
        width_px=_integer(item.get("width_px"), "calibration.width_px", 1),
        height_px=_integer(item.get("height_px"), "calibration.height_px", 1),
        origin_px=_pair(item.get("origin_px"), "calibration.origin_px"),
        pixels_per_mm=scale,
        x_axis_px=axes[0],
        y_axis_px=axes[1],
        note=str(item.get("note", "")),
    )


def _parse_hsv_ranges(raw: Any, where: str) -> tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...]:
    ranges: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = []
    for index, raw_range in enumerate(_sequence(raw, where)):
        pair_items = _sequence(raw_range, f"{where}[{index}]")
        if len(pair_items) != 2:
            raise ConfigError(f"{where}[{index}] must be [[low HSV], [high HSV]]")
        bounds: list[tuple[int, int, int]] = []
        for bound_index, raw_bound in enumerate(pair_items):
            bound = _sequence(raw_bound, f"{where}[{index}][{bound_index}]")
            if len(bound) != 3:
                raise ConfigError(f"{where}[{index}][{bound_index}] must have 3 values")
            h = _integer(bound[0], f"{where}[{index}][{bound_index}][0]", 0)
            s = _integer(bound[1], f"{where}[{index}][{bound_index}][1]", 0)
            v = _integer(bound[2], f"{where}[{index}][{bound_index}][2]", 0)
            if h > 179 or s > 255 or v > 255:
                raise ConfigError(f"{where}[{index}][{bound_index}] is outside OpenCV HSV bounds")
            bounds.append((h, s, v))
        if any(low > high for low, high in zip(bounds[0], bounds[1])):
            raise ConfigError(f"{where}[{index}] low bound must not exceed high bound")
        ranges.append((bounds[0], bounds[1]))
    if not ranges:
        raise ConfigError(f"{where} must not be empty")
    return tuple(ranges)


def _parse_bgr(raw: Any, where: str) -> tuple[int, int, int]:
    items = _sequence(raw, where)
    if len(items) != 3:
        raise ConfigError(f"{where} must have 3 values")
    values = tuple(_integer(item, f"{where}[{index}]", 0) for index, item in enumerate(items))
    if any(value > 255 for value in values):
        raise ConfigError(f"{where} values must be <= 255")
    return values  # type: ignore[return-value]


def load_config(path: str | Path) -> AppConfig:
    """Read *path* and return a validated configuration."""

    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid JSON in {path}: {exc}") from exc
    data = _mapping(raw, "root")
    calibration = _parse_calibration(data.get("calibration"))
    if not calibration.id.strip():
        raise ConfigError("calibration.id must not be empty")

    workspace_raw = _mapping(data.get("workspace"), "workspace")
    workspace = WorkspaceSpec(
        x_min_mm=_number(workspace_raw.get("x_min_mm"), "workspace.x_min_mm"),
        x_max_mm=_number(workspace_raw.get("x_max_mm"), "workspace.x_max_mm"),
        y_min_mm=_number(workspace_raw.get("y_min_mm"), "workspace.y_min_mm"),
        y_max_mm=_number(workspace_raw.get("y_max_mm"), "workspace.y_max_mm"),
    )
    if workspace.x_min_mm >= workspace.x_max_mm or workspace.y_min_mm >= workspace.y_max_mm:
        raise ConfigError("workspace minimum must be smaller than maximum on both axes")

    field_raw = _mapping(data.get("field"), "field")
    field = FieldSpec(
        x_span_mm=_number(field_raw.get("x_span_mm"), "field.x_span_mm"),
        y_span_mm=_number(field_raw.get("y_span_mm"), "field.y_span_mm"),
        max_height_mm=_number(field_raw.get("max_height_mm"), "field.max_height_mm"),
    )
    if min(field.x_span_mm, field.y_span_mm, field.max_height_mm) <= 0:
        raise ConfigError("field spans and max_height_mm must be > 0")
    if (
        workspace.x_min_mm < -field.x_span_mm / 2.0
        or workspace.x_max_mm > field.x_span_mm / 2.0
        or workspace.y_min_mm < -field.y_span_mm / 2.0
        or workspace.y_max_mm > field.y_span_mm / 2.0
    ):
        raise ConfigError("workspace must lie inside the declared field")

    detector_raw = _mapping(data.get("detector"), "detector")
    blur = _integer(detector_raw.get("blur_kernel"), "detector.blur_kernel", 1)
    morph = _integer(detector_raw.get("morph_kernel"), "detector.morph_kernel", 1)
    if blur % 2 == 0 or morph % 2 == 0:
        raise ConfigError("detector kernels must be odd")
    min_area = _number(detector_raw.get("min_area_px"), "detector.min_area_px")
    if min_area <= 0:
        raise ConfigError("detector.min_area_px must be > 0")
    max_area_raw = detector_raw.get("max_area_px")
    max_area = None if max_area_raw is None else _number(max_area_raw, "detector.max_area_px")
    if max_area is not None and max_area <= min_area:
        raise ConfigError("detector.max_area_px must be greater than min_area_px")
    min_side = _number(detector_raw.get("min_side_px", 1.0), "detector.min_side_px")
    max_side_raw = detector_raw.get("max_side_px")
    max_side = None if max_side_raw is None else _number(max_side_raw, "detector.max_side_px")
    if min_side <= 0 or (max_side is not None and max_side <= min_side):
        raise ConfigError("detector side bounds must satisfy 0 < min_side_px < max_side_px")
    shape_gates: dict[str, float] = {}
    for key in ("min_squareness", "min_solidity", "min_fill_ratio"):
        value = _number(detector_raw.get(key, 0.0), f"detector.{key}")
        if not 0.0 <= value <= 1.0:
            raise ConfigError(f"detector.{key} must be within [0, 1]")
        shape_gates[key] = value
    detector = DetectorSpec(
        blur_kernel=blur,
        morph_kernel=morph,
        min_area_px=min_area,
        max_area_px=max_area,
        min_side_px=min_side,
        max_side_px=max_side,
        min_squareness=shape_gates["min_squareness"],
        min_solidity=shape_gates["min_solidity"],
        min_fill_ratio=shape_gates["min_fill_ratio"],
    )

    colors: list[ColorSpec] = []
    for index, raw_color in enumerate(_sequence(data.get("colors"), "colors")):
        item = _mapping(raw_color, f"colors[{index}]")
        class_id = item.get("class_id")
        bin_id = item.get("bin_id")
        if not isinstance(class_id, str) or not class_id.strip():
            raise ConfigError(f"colors[{index}].class_id must be a non-empty string")
        if not isinstance(bin_id, str) or not bin_id.strip():
            raise ConfigError(f"colors[{index}].bin_id must be a non-empty string")
        colors.append(
            ColorSpec(
                class_id=class_id,
                bin_id=bin_id,
                bgr=_parse_bgr(item.get("bgr"), f"colors[{index}].bgr"),
                hsv_ranges=_parse_hsv_ranges(item.get("hsv_ranges"), f"colors[{index}].hsv_ranges"),
            )
        )
    if not colors:
        raise ConfigError("colors must not be empty")
    if len({color.class_id for color in colors}) != len(colors):
        raise ConfigError("colors.class_id values must be unique")

    bins: list[BinSpec] = []
    for index, raw_bin in enumerate(_sequence(data.get("bins"), "bins")):
        item = _mapping(raw_bin, f"bins[{index}]")
        bin_id = item.get("bin_id")
        if not isinstance(bin_id, str) or not bin_id.strip():
            raise ConfigError(f"bins[{index}].bin_id must be a non-empty string")
        size = _pair(item.get("size_mm"), f"bins[{index}].size_mm")
        if size[0] <= 0 or size[1] <= 0:
            raise ConfigError(f"bins[{index}].size_mm must be positive")
        bins.append(
            BinSpec(
                bin_id=bin_id,
                center_mm=_pair(item.get("center_mm"), f"bins[{index}].center_mm"),
                size_mm=size,
            )
        )
    if len({bin_spec.bin_id for bin_spec in bins}) != len(bins):
        raise ConfigError("bins.bin_id values must be unique")
    bin_ids = {bin_spec.bin_id for bin_spec in bins}
    for color in colors:
        if color.bin_id not in bin_ids:
            raise ConfigError(f"color {color.class_id!r} references unknown bin {color.bin_id!r}")

    motion_raw = _mapping(data.get("motion"), "motion")
    motion = MotionSpec(
        observation_pose_mm=_triple(motion_raw.get("observation_pose_mm"), "motion.observation_pose_mm"),
        travel_z_mm=_number(motion_raw.get("travel_z_mm"), "motion.travel_z_mm"),
        grasp_z_mm=_number(motion_raw.get("grasp_z_mm"), "motion.grasp_z_mm"),
        release_z_mm=_number(motion_raw.get("release_z_mm"), "motion.release_z_mm"),
        speed_mm_s=_number(motion_raw.get("speed_mm_s"), "motion.speed_mm_s"),
        gripper_ms=_integer(motion_raw.get("gripper_ms"), "motion.gripper_ms", 0),
        note=str(motion_raw.get("note", "")),
    )
    if motion.speed_mm_s <= 0:
        raise ConfigError("motion.speed_mm_s must be > 0")
    if min(motion.travel_z_mm, motion.grasp_z_mm, motion.release_z_mm) < 0:
        raise ConfigError("simulated Z heights must be >= 0")
    if motion.grasp_z_mm >= motion.travel_z_mm or motion.release_z_mm >= motion.travel_z_mm:
        raise ConfigError("grasp/release mock heights must be below travel_z_mm")

    blocks: list[SyntheticBlock] = []
    synthetic_raw = _mapping(data.get("synthetic", {}), "synthetic")
    for index, raw_block in enumerate(_sequence(synthetic_raw.get("blocks", []), "synthetic.blocks")):
        item = _mapping(raw_block, f"synthetic.blocks[{index}]")
        class_id = item.get("class_id")
        if not isinstance(class_id, str) or class_id not in {color.class_id for color in colors}:
            raise ConfigError(f"synthetic.blocks[{index}].class_id is not a configured color")
        side = _number(item.get("side_mm"), f"synthetic.blocks[{index}].side_mm")
        if side <= 0:
            raise ConfigError(f"synthetic.blocks[{index}].side_mm must be positive")
        blocks.append(
            SyntheticBlock(
                class_id=class_id,
                x_mm=_number(item.get("x_mm"), f"synthetic.blocks[{index}].x_mm"),
                y_mm=_number(item.get("y_mm"), f"synthetic.blocks[{index}].y_mm"),
                yaw_deg=_number(item.get("yaw_deg"), f"synthetic.blocks[{index}].yaw_deg"),
                side_mm=side,
            )
        )

    cube_raw = _mapping(data.get("cube"), "cube")
    cube_side = _number(cube_raw.get("side_mm"), "cube.side_mm")
    if cube_side <= 0:
        raise ConfigError("cube.side_mm must be > 0")
    cube = CubeSpec(side_mm=cube_side)

    camera_raw = _mapping(data.get("camera_eval"), "camera_eval")
    camera_eval = CameraEvalSpec(
        requested_width=_integer(camera_raw.get("requested_width"), "camera_eval.requested_width", 1),
        requested_height=_integer(camera_raw.get("requested_height"), "camera_eval.requested_height", 1),
        requested_fps=_number(camera_raw.get("requested_fps"), "camera_eval.requested_fps"),
        sample_seconds=_number(camera_raw.get("sample_seconds"), "camera_eval.sample_seconds"),
        warmup_frames=_integer(camera_raw.get("warmup_frames"), "camera_eval.warmup_frames", 0),
        min_fps=_number(camera_raw.get("min_fps"), "camera_eval.min_fps"),
        min_cube_side_px=_number(camera_raw.get("min_cube_side_px"), "camera_eval.min_cube_side_px"),
        max_center_jitter_px=_number(camera_raw.get("max_center_jitter_px"), "camera_eval.max_center_jitter_px"),
        max_orientation_jitter_deg=_number(
            camera_raw.get("max_orientation_jitter_deg"), "camera_eval.max_orientation_jitter_deg"
        ),
        min_presence_ratio=_number(camera_raw.get("min_presence_ratio"), "camera_eval.min_presence_ratio"),
        max_latency_p95_ms=_number(camera_raw.get("max_latency_p95_ms"), "camera_eval.max_latency_p95_ms"),
        min_brightness=_number(camera_raw.get("min_brightness"), "camera_eval.min_brightness"),
        max_overexposed_fraction=_number(
            camera_raw.get("max_overexposed_fraction"), "camera_eval.max_overexposed_fraction"
        ),
        max_underexposed_fraction=_number(
            camera_raw.get("max_underexposed_fraction"), "camera_eval.max_underexposed_fraction"
        ),
        min_sharpness=_number(camera_raw.get("min_sharpness"), "camera_eval.min_sharpness"),
    )
    if camera_eval.requested_fps <= 0 or camera_eval.sample_seconds <= 0 or camera_eval.min_fps <= 0:
        raise ConfigError("camera_eval fps and sample_seconds must be > 0")
    for key in (
        "min_cube_side_px",
        "max_center_jitter_px",
        "max_orientation_jitter_deg",
        "max_latency_p95_ms",
        "min_brightness",
        "max_overexposed_fraction",
        "max_underexposed_fraction",
        "min_sharpness",
    ):
        if getattr(camera_eval, key) < 0:
            raise ConfigError(f"camera_eval.{key} must be >= 0")
    if not 0.0 <= camera_eval.min_presence_ratio <= 1.0:
        raise ConfigError("camera_eval.min_presence_ratio must be within [0, 1]")

    return AppConfig(
        schema_version=str(data.get("schema_version", "1.0")),
        calibration=calibration,
        field=field,
        workspace=workspace,
        detector=detector,
        colors=tuple(colors),
        bins=tuple(bins),
        motion=motion,
        synthetic_blocks=tuple(blocks),
        cube=cube,
        camera_eval=camera_eval,
    )


def default_config_path() -> Path:
    """Return the demo config shipped next to the package."""

    return Path(__file__).resolve().parent.parent / "config" / "demo.json"
