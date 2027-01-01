"""The shared vision -> controller data contract and its validators."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import AppConfig


CONTRACT_FIELDS = (
    "frame_id",
    "target_id",
    "class_id",
    "valid",
    "x_mm",
    "y_mm",
    "yaw_deg",
    "stamp_ms",
    "calib_id",
)
DEFAULT_MAX_AGE_MS = 3000


class ContractError(ValueError):
    """A record does not match the wire contract."""

    def __init__(self, code: str, message: str | None = None):
        self.code = code
        super().__init__(message or code)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class VisionTarget:
    """One vision target in the JSONL wire format."""

    frame_id: int
    target_id: int
    class_id: str
    valid: bool
    x_mm: float
    y_mm: float
    yaw_deg: float
    stamp_ms: int
    calib_id: str

    def to_dict(self) -> dict[str, Any]:
        yaw = round(self.yaw_deg, 3)
        # 89.9996 deg is equivalent to 0 deg for a square.  Wrap after
        # rounding so a serialized value can never fall outside [0, 90).
        if yaw >= 90.0:
            yaw = 0.0
        return {
            "frame_id": self.frame_id,
            "target_id": self.target_id,
            "class_id": self.class_id,
            "valid": self.valid,
            "x_mm": round(self.x_mm, 3),
            "y_mm": round(self.y_mm, 3),
            "yaw_deg": yaw,
            "stamp_ms": self.stamp_ms,
            "calib_id": self.calib_id,
        }

    def to_json_line(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_mapping(cls, raw: Any) -> "VisionTarget":
        if not isinstance(raw, Mapping):
            raise ContractError("schema:not_object", "target record must be a JSON object")
        unknown = sorted(set(raw) - set(CONTRACT_FIELDS))
        if unknown:
            raise ContractError(f"schema:extra_fields:{','.join(unknown)}")
        missing = [field for field in CONTRACT_FIELDS if field not in raw]
        if missing:
            raise ContractError(f"schema:missing_fields:{','.join(missing)}")
        for field in ("frame_id", "target_id", "stamp_ms"):
            value = raw[field]
            if not _is_int(value) or value < 0:
                raise ContractError(f"schema:{field}_must_be_nonnegative_int")
        for field in ("x_mm", "y_mm", "yaw_deg"):
            value = raw[field]
            if not _is_number(value) or not math.isfinite(float(value)):
                raise ContractError(f"schema:{field}_must_be_finite_number")
        if not isinstance(raw["class_id"], str) or not raw["class_id"]:
            raise ContractError("schema:class_id_must_be_nonempty_string")
        if not isinstance(raw["calib_id"], str) or not raw["calib_id"]:
            raise ContractError("schema:calib_id_must_be_nonempty_string")
        if not isinstance(raw["valid"], bool):
            raise ContractError("schema:valid_must_be_bool")
        return cls(
            frame_id=raw["frame_id"],
            target_id=raw["target_id"],
            class_id=raw["class_id"],
            valid=raw["valid"],
            x_mm=float(raw["x_mm"]),
            y_mm=float(raw["y_mm"]),
            yaw_deg=float(raw["yaw_deg"]),
            stamp_ms=raw["stamp_ms"],
            calib_id=raw["calib_id"],
        )


def semantic_issues(
    target: VisionTarget,
    config: AppConfig,
    now_ms: int | None = None,
    max_age_ms: int = DEFAULT_MAX_AGE_MS,
    replay: bool = False,
) -> tuple[str, ...]:
    """Return actionable-rejection reason codes for an otherwise valid record."""

    issues: list[str] = []
    if not target.valid:
        issues.append("valid_false")
    if target.class_id not in config.class_ids:
        issues.append("unknown_class")
    else:
        # A configured class must also own a configured fixed bin.
        try:
            config.bin(config.color(target.class_id).bin_id)
        except KeyError:
            issues.append("unmapped_bin")
    if target.calib_id != config.calibration.id:
        issues.append("calib_mismatch")
    if not (0.0 <= target.yaw_deg < 90.0):
        issues.append("yaw_out_of_range")
    workspace = config.workspace
    if not (workspace.x_min_mm <= target.x_mm <= workspace.x_max_mm):
        issues.append("x_out_of_workspace")
    if not (workspace.y_min_mm <= target.y_mm <= workspace.y_max_mm):
        issues.append("y_out_of_workspace")
    if not replay and now_ms is not None:
        age_ms = now_ms - target.stamp_ms
        if age_ms < 0:
            issues.append("stamp_in_future")
        elif age_ms > max_age_ms:
            issues.append("stale")
    return tuple(issues)


def target_is_actionable(
    target: VisionTarget,
    config: AppConfig,
    now_ms: int | None = None,
    max_age_ms: int = DEFAULT_MAX_AGE_MS,
    replay: bool = False,
) -> bool:
    return not semantic_issues(target, config, now_ms, max_age_ms, replay)


@dataclass(frozen=True)
class IngestResult:
    accepted: tuple[VisionTarget, ...]
    rejected: tuple[dict[str, Any], ...]


def ingest_records(
    records: Iterable[Any],
    config: AppConfig,
    now_ms: int | None = None,
    max_age_ms: int = DEFAULT_MAX_AGE_MS,
    replay: bool = False,
) -> IngestResult:
    accepted: list[VisionTarget] = []
    rejected: list[dict[str, Any]] = []
    for index, raw in enumerate(records):
        try:
            target = VisionTarget.from_mapping(raw)
        except ContractError as exc:
            rejected.append({"record": index, "reasons": [str(exc)], "raw": raw})
            continue
        issues = semantic_issues(target, config, now_ms, max_age_ms, replay)
        if issues:
            rejected.append({"record": index, "reasons": list(issues), "raw": target.to_dict()})
        else:
            accepted.append(target)
    return IngestResult(tuple(accepted), tuple(rejected))


def load_jsonl(path: str | Path) -> tuple[list[Any], list[dict[str, Any]]]:
    """Parse JSONL while keeping malformed lines as explicit rejections."""

    records: list[Any] = []
    rejected: list[dict[str, Any]] = []
    text = Path(path).read_text(encoding="utf-8-sig")
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            rejected.append(
                {"record": line_number, "reasons": [f"schema:invalid_json:{exc.msg}"], "raw": line}
            )
            continue
        records.append(raw)
    return records, rejected


def ingest_jsonl(
    path: str | Path,
    config: AppConfig,
    now_ms: int | None = None,
    max_age_ms: int = DEFAULT_MAX_AGE_MS,
    replay: bool = False,
) -> IngestResult:
    records, malformed = load_jsonl(path)
    result = ingest_records(records, config, now_ms, max_age_ms, replay)
    # ``load_jsonl`` indexes physical lines; append malformed-line evidence.
    rejected = list(result.rejected) + malformed
    return IngestResult(result.accepted, tuple(rejected))
