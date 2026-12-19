"""Immutable scientific point-cloud contract."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import IntEnum
from hashlib import sha256
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray


class NodeKind(IntEnum):
    INTERIOR = 0
    WALL = 1
    FARFIELD = 2
    BL = 3
    GHOST = 4
    FEATURE = 5
    CORNER = 6


@dataclass(frozen=True)
class CloudMetadata:
    schema_version: str
    case_id: str
    method_id: str
    seed: int
    dimension: int
    config_sha256: str
    git_commit: str

    def __post_init__(self) -> None:
        if self.schema_version != "2.0":
            raise ValueError("cloud schema_version must be '2.0'")
        if not self.case_id.strip() or not self.method_id.strip():
            raise ValueError("case_id and method_id must not be empty")
        if self.dimension not in (2, 3):
            raise ValueError("cloud dimension must be 2 or 3")
        if len(self.config_sha256) != 64:
            raise ValueError("config_sha256 must contain 64 hexadecimal characters")
        int(self.config_sha256, 16)
        if self.git_commit != "unavailable":
            if len(self.git_commit) != 40:
                raise ValueError("git_commit must contain 40 hexadecimal characters")
            int(self.git_commit, 16)


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str
    count: int


@dataclass(frozen=True)
class CloudValidationReport:
    valid: bool
    node_count: int
    counts_by_kind: dict[str, int]
    errors: tuple[ValidationIssue, ...]

    @property
    def error_codes(self) -> tuple[str, ...]:
        return tuple(issue.code for issue in self.errors)


class CloudValidationError(ValueError):
    def __init__(self, report: CloudValidationReport) -> None:
        self.report = report
        details = "; ".join(f"{item.code}: {item.message}" for item in report.errors)
        super().__init__(f"invalid node cloud: {details}")


@dataclass(frozen=True)
class NodeCloud:
    xyz: NDArray[np.float64]
    kind: NDArray[np.int8]
    boundary_tag: NDArray[np.int32]
    normal_domain: NDArray[np.float64]
    normal_body: NDArray[np.float64]
    h: NDArray[np.float64]
    metric: NDArray[np.float64]
    layer: NDArray[np.int16]
    parent: NDArray[np.int64]
    weight: NDArray[np.float64]
    sdf: NDArray[np.float64]
    ids: NDArray[np.int64]
    metadata: CloudMetadata

    _ARRAY_FIELDS: ClassVar[tuple[str, ...]] = (
        "xyz",
        "kind",
        "boundary_tag",
        "normal_domain",
        "normal_body",
        "h",
        "metric",
        "layer",
        "parent",
        "weight",
        "sdf",
        "ids",
    )

    def __post_init__(self) -> None:
        for name in self._ARRAY_FIELDS:
            value = getattr(self, name)
            if not isinstance(value, np.ndarray):
                report = _single_error_report(
                    "invalid_array_type", f"{name} must be a numpy array", 1
                )
                raise CloudValidationError(report)
            owned = np.array(value, copy=True, order="C")
            owned.setflags(write=False)
            object.__setattr__(self, name, owned)
        report = _validate_cloud(self)
        if not report.valid:
            raise CloudValidationError(report)

    @property
    def logical_sha256(self) -> str:
        digest = sha256()
        metadata_json = json.dumps(
            asdict(self.metadata), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        digest.update(metadata_json.encode("utf-8"))
        for name in self._ARRAY_FIELDS:
            array = getattr(self, name)
            digest.update(name.encode("ascii"))
            digest.update(array.dtype.str.encode("ascii"))
            digest.update(json.dumps(array.shape).encode("ascii"))
            digest.update(array.tobytes(order="C"))
        return digest.hexdigest()


def _single_error_report(code: str, message: str, count: int) -> CloudValidationReport:
    return CloudValidationReport(
        valid=False,
        node_count=0,
        counts_by_kind={},
        errors=(ValidationIssue(code=code, message=message, count=count),),
    )


def _append_issue(issues: list[ValidationIssue], code: str, message: str, count: int) -> None:
    if count:
        issues.append(ValidationIssue(code=code, message=message, count=int(count)))


def _validate_cloud(cloud: NodeCloud) -> CloudValidationReport:
    issues: list[ValidationIssue] = []
    if cloud.xyz.ndim != 2 or cloud.xyz.shape[1:] != (3,):
        return _single_error_report("invalid_xyz_shape", "xyz must have shape (N, 3)", 1)
    node_count = cloud.xyz.shape[0]
    expected_shapes = {
        "kind": (node_count,),
        "boundary_tag": (node_count,),
        "normal_domain": (node_count, 3),
        "normal_body": (node_count, 3),
        "h": (node_count,),
        "metric": (node_count, 3, 3),
        "layer": (node_count,),
        "parent": (node_count,),
        "weight": (node_count,),
        "sdf": (node_count,),
        "ids": (node_count,),
    }
    expected_dtypes = {
        "xyz": np.dtype(np.float64),
        "kind": np.dtype(np.int8),
        "boundary_tag": np.dtype(np.int32),
        "normal_domain": np.dtype(np.float64),
        "normal_body": np.dtype(np.float64),
        "h": np.dtype(np.float64),
        "metric": np.dtype(np.float64),
        "layer": np.dtype(np.int16),
        "parent": np.dtype(np.int64),
        "weight": np.dtype(np.float64),
        "sdf": np.dtype(np.float64),
        "ids": np.dtype(np.int64),
    }
    for name, shape in expected_shapes.items():
        actual = getattr(cloud, name)
        _append_issue(
            issues,
            "invalid_array_shape",
            f"{name} must have shape {shape}, got {actual.shape}",
            int(actual.shape != shape),
        )
    for name, expected_dtype in expected_dtypes.items():
        actual = getattr(cloud, name)
        _append_issue(
            issues,
            "invalid_array_dtype",
            f"{name} must use dtype {expected_dtype}, got {actual.dtype}",
            int(actual.dtype != expected_dtype),
        )
    if any(issue.code in {"invalid_array_shape", "invalid_array_dtype"} for issue in issues):
        return CloudValidationReport(False, node_count, {}, tuple(issues))

    float_fields = ("xyz", "normal_domain", "normal_body", "h", "metric", "weight", "sdf")
    for name in float_fields:
        array = getattr(cloud, name)
        _append_issue(
            issues,
            f"nonfinite_{name}",
            f"{name} contains non-finite values",
            int(np.count_nonzero(~np.isfinite(array))),
        )
    _append_issue(
        issues,
        "nonpositive_h",
        "h must be strictly positive",
        int(np.count_nonzero(cloud.h <= 0.0)),
    )
    _append_issue(
        issues,
        "nonpositive_weight",
        "weight must be strictly positive",
        int(np.count_nonzero(cloud.weight <= 0.0)),
    )
    duplicate_count = node_count - np.unique(cloud.ids).size
    _append_issue(issues, "duplicate_ids", "ids must be unique", duplicate_count)

    valid_kind_values = np.array([kind.value for kind in NodeKind], dtype=np.int8)
    invalid_kind = ~np.isin(cloud.kind, valid_kind_values)
    _append_issue(
        issues,
        "invalid_node_kind",
        "kind contains values outside NodeKind",
        int(np.count_nonzero(invalid_kind)),
    )
    id_set = set(int(value) for value in cloud.ids)
    invalid_parent_count = sum(
        int(parent != -1 and int(parent) not in id_set) for parent in cloud.parent
    )
    _append_issue(
        issues,
        "invalid_parent",
        "parent must be -1 or reference an existing stable id",
        invalid_parent_count,
    )

    finite_metrics = np.all(np.isfinite(cloud.metric), axis=(1, 2))
    symmetric_metrics = np.all(
        np.isclose(cloud.metric, np.swapaxes(cloud.metric, 1, 2), rtol=1e-12, atol=1e-14),
        axis=(1, 2),
    )
    spd = np.zeros(node_count, dtype=bool)
    candidate_indices = np.flatnonzero(finite_metrics & symmetric_metrics)
    if candidate_indices.size:
        eigenvalues = np.linalg.eigvalsh(cloud.metric[candidate_indices])
        spd[candidate_indices] = np.all(eigenvalues > 0.0, axis=1)
    _append_issue(
        issues,
        "non_spd_metric",
        "each metric must be finite, symmetric, and positive definite",
        int(np.count_nonzero(~spd)),
    )

    if cloud.metadata.dimension == 2:
        nonzero_z = np.abs(cloud.xyz[:, 2]) > 1e-14
        _append_issue(
            issues,
            "nonzero_2d_z",
            "two-dimensional clouds must have z=0",
            int(np.count_nonzero(nonzero_z)),
        )
        z_coupling = np.max(
            np.abs(
                np.stack(
                    (
                        cloud.metric[:, 0, 2],
                        cloud.metric[:, 1, 2],
                        cloud.metric[:, 2, 0],
                        cloud.metric[:, 2, 1],
                    ),
                    axis=1,
                )
            ),
            axis=1,
        )
        noncanonical_metric = (z_coupling > 1e-14) | (np.abs(cloud.metric[:, 2, 2] - 1.0) > 1e-14)
        _append_issue(
            issues,
            "noncanonical_2d_metric",
            "two-dimensional metrics must have a decoupled unit z direction",
            int(np.count_nonzero(noncanonical_metric)),
        )

    boundary_values = np.array(
        [NodeKind.WALL, NodeKind.FARFIELD, NodeKind.FEATURE, NodeKind.CORNER], dtype=np.int8
    )
    boundary_mask = np.isin(cloud.kind, boundary_values)
    if np.any(boundary_mask):
        domain_norm = np.linalg.norm(cloud.normal_domain[boundary_mask], axis=1)
        body_norm = np.linalg.norm(cloud.normal_body[boundary_mask], axis=1)
        opposite_error = np.linalg.norm(
            cloud.normal_domain[boundary_mask] + cloud.normal_body[boundary_mask], axis=1
        )
        inconsistent = (
            (np.abs(domain_norm - 1.0) > 1e-10)
            | (np.abs(body_norm - 1.0) > 1e-10)
            | (opposite_error > 1e-10)
        )
        _append_issue(
            issues,
            "inconsistent_boundary_normals",
            "boundary normal_domain and normal_body must be unit and opposite",
            int(np.count_nonzero(inconsistent)),
        )

    counts_by_kind = {
        kind.name: int(np.count_nonzero(cloud.kind == kind.value)) for kind in NodeKind
    }
    return CloudValidationReport(
        valid=not issues,
        node_count=node_count,
        counts_by_kind=counts_by_kind,
        errors=tuple(issues),
    )


def validate_cloud(cloud: NodeCloud) -> CloudValidationReport:
    """Return a structured report for an already constructed cloud."""

    return _validate_cloud(cloud)
