"""Authenticated center-frozen affine metrics for two-dimensional RBF-FD rows."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Any

import numpy as np
from numpy.typing import NDArray


def _readonly(value: Any, dtype: Any) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True, order="C")
    result.setflags(write=False)
    return result


def _digest_arrays(prefix: bytes, *items: tuple[np.ndarray, str]) -> str:
    digest = sha256(prefix)
    for value, dtype in items:
        canonical = np.ascontiguousarray(value, dtype=dtype)
        digest.update(np.asarray(canonical.shape, dtype="<i8").tobytes())
        digest.update(canonical.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class LocalAffine:
    """One immutable ``y = B (x-c)`` row context bound to a metric field."""

    B: NDArray[np.float64]
    anchor_id: int
    context_digest: str

    def __post_init__(self) -> None:
        matrix = _readonly(self.B, np.float64)
        if matrix.shape != (2, 2) or not np.all(np.isfinite(matrix)):
            raise ValueError("LocalAffine B must be a finite 2x2 matrix")
        if float(np.linalg.det(matrix)) <= 0.0:
            raise ValueError("LocalAffine B must have positive determinant")
        if isinstance(self.anchor_id, bool) or not isinstance(self.anchor_id, (int, np.integer)):
            raise ValueError("LocalAffine anchor_id must be an integer")
        if not isinstance(self.context_digest, str) or len(self.context_digest) != 64:
            raise ValueError("LocalAffine context_digest must be a SHA-256 hex digest")
        try:
            int(self.context_digest, 16)
        except ValueError as exc:
            raise ValueError("LocalAffine context_digest must be a SHA-256 hex digest") from exc
        object.__setattr__(self, "B", matrix)
        object.__setattr__(self, "anchor_id", int(self.anchor_id))

    @property
    def metric(self) -> NDArray[np.float64]:
        value = self.B.T @ self.B
        value.setflags(write=False)
        return value

    @property
    def identity(self) -> str:
        return _digest_arrays(
            b"meshless-local-affine-v1\0" + self.context_digest.encode("ascii"),
            (np.asarray([self.anchor_id], dtype=np.int64), "<i8"),
            (self.B, "<f8"),
        )


@dataclass(frozen=True, slots=True)
class MetricField:
    """Immutable pilot-anchor SPD field with deterministic Euclidean extension."""

    anchor_ids: NDArray[np.int64]
    anchor_xy: NDArray[np.float64]
    matrices: NDArray[np.float64]

    def __post_init__(self) -> None:
        ids = _readonly(self.anchor_ids, np.int64)
        xy = _readonly(self.anchor_xy, np.float64)
        matrices = _readonly(self.matrices, np.float64)
        if ids.ndim != 1 or not len(ids) or len(np.unique(ids)) != len(ids):
            raise ValueError("MetricField anchor_ids must be nonempty and unique")
        if xy.shape != (len(ids), 2) or not np.all(np.isfinite(xy)):
            raise ValueError("MetricField anchor_xy must be finite with shape (N, 2)")
        if matrices.shape != (len(ids), 2, 2) or not np.all(np.isfinite(matrices)):
            raise ValueError("MetricField matrices must be finite with shape (N, 2, 2)")
        if not np.allclose(matrices, matrices.swapaxes(1, 2), rtol=1e-12, atol=1e-14):
            raise ValueError("MetricField matrices must be symmetric")
        if np.any(np.linalg.eigvalsh(matrices) <= 0.0):
            raise ValueError("MetricField matrices must be positive definite")
        object.__setattr__(self, "anchor_ids", ids)
        object.__setattr__(self, "anchor_xy", xy)
        object.__setattr__(self, "matrices", matrices)

    @property
    def digest(self) -> str:
        return _digest_arrays(
            b"meshless-metric-field-v1\0",
            (self.anchor_ids, "<i8"),
            (self.anchor_xy, "<f8"),
            (self.matrices, "<f8"),
        )

    def anchor_index(self, center: Any) -> int:
        point = np.asarray(center, dtype=np.float64)
        if point.shape != (2,) or not np.all(np.isfinite(point)):
            raise ValueError("metric center must be a finite two-dimensional point")
        distance2 = np.sum((self.anchor_xy - point) ** 2, axis=1)
        return int(np.lexsort((self.anchor_ids, distance2))[0])

    def at(self, center: Any) -> LocalAffine:
        index = self.anchor_index(center)
        eigenvalues, eigenvectors = np.linalg.eigh(self.matrices[index])
        root = (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.T
        return LocalAffine(root, int(self.anchor_ids[index]), self.digest)


@dataclass(frozen=True, slots=True)
class MetricGraph:
    """Metric-authenticated centers, affine maps, and ordered stable supports."""

    centers: NDArray[np.float64]
    center_ids: NDArray[np.int64]
    context_digest: str
    source_xy: NDArray[np.float64]
    source_ids: NDArray[np.int64]
    anchor_ids: NDArray[np.int64]
    affine_B: NDArray[np.float64]
    support_ids: NDArray[np.int64]
    support_indices: NDArray[np.int64]
    identity: str

    @classmethod
    def create(
        cls,
        *,
        centers: Any,
        center_ids: Any,
        metric_context: MetricField,
        source_xy: Any,
        source_ids: Any,
        support_ids: Any,
        support_indices: Any,
    ) -> MetricGraph:
        if not isinstance(metric_context, MetricField):
            raise TypeError("metric_context must be a MetricField")
        xy = _readonly(centers, np.float64)
        ids = _readonly(center_ids, np.int64)
        source_coordinates = _readonly(source_xy, np.float64)
        sources = _readonly(source_ids, np.int64)
        supports = _readonly(support_ids, np.int64)
        indices = _readonly(support_indices, np.int64)
        if xy.ndim != 2 or xy.shape[1:] != (2,) or not np.all(np.isfinite(xy)):
            raise ValueError("metric graph centers must have shape (N, 2)")
        if ids.shape != (len(xy),) or len(np.unique(ids)) != len(ids):
            raise ValueError("metric graph center IDs must be aligned and unique")
        if (
            source_coordinates.ndim != 2
            or source_coordinates.shape[1:] != (2,)
            or not np.all(np.isfinite(source_coordinates))
        ):
            raise ValueError("metric graph source geometry must have shape (N, 2)")
        if sources.shape != (len(source_coordinates),) or len(np.unique(sources)) != len(sources):
            raise ValueError("metric graph source IDs must be aligned and unique")
        if supports.ndim != 2 or supports.shape[0] != len(xy) or indices.shape != supports.shape:
            raise ValueError("metric graph supports must align with centers")
        if not supports.shape[1]:
            raise ValueError("metric graph support width must be positive")
        if np.any(indices < 0) or np.any(indices >= len(sources)):
            raise ValueError("metric graph support indices are out of range")
        if any(len(np.unique(row)) != supports.shape[1] for row in supports):
            raise ValueError("metric graph support IDs must be unique in every row")
        if not np.array_equal(supports, sources[indices]):
            raise ValueError("metric graph support IDs do not match source indices")
        affine = tuple(metric_context.at(center) for center in xy)
        anchors = _readonly([item.anchor_id for item in affine], np.int64)
        matrices = _readonly([item.B for item in affine], np.float64)
        identity = _digest_arrays(
            b"meshless-metric-graph-v1\0" + metric_context.digest.encode("ascii"),
            (xy, "<f8"),
            (ids, "<i8"),
            (source_coordinates, "<f8"),
            (sources, "<i8"),
            (anchors, "<i8"),
            (matrices, "<f8"),
            (supports, "<i8"),
        )
        return cls(
            xy,
            ids,
            metric_context.digest,
            source_coordinates,
            sources,
            anchors,
            matrices,
            supports,
            indices,
            identity,
        )

    @property
    def neighbor_ids(self) -> NDArray[np.int64]:
        return self.support_ids

    @property
    def neighbor_indices(self) -> NDArray[np.int64]:
        return self.support_indices

    @property
    def graph_sha256(self) -> str:
        return self.identity

    @property
    def diagnostics(self) -> dict[str, object]:
        return {"numeric_policy": "center-frozen-affine-exhaustive-v1"}

    def affine(self, row: int) -> LocalAffine:
        return LocalAffine(self.affine_B[row], int(self.anchor_ids[row]), self.context_digest)

    def validate(
        self,
        *,
        centers: Any,
        center_ids: Any,
        metric_context: MetricField,
        source_xy: Any,
        source_ids: Any,
        support_ids: Any,
        support_width: int,
    ) -> None:
        xy = np.asarray(centers, dtype=np.float64)
        ids = np.asarray(center_ids, dtype=np.int64)
        source_coordinates = np.asarray(source_xy, dtype=np.float64)
        sources = np.asarray(source_ids, dtype=np.int64)
        supports = np.asarray(support_ids, dtype=np.int64)
        if not np.array_equal(xy, self.centers) or not np.array_equal(ids, self.center_ids):
            raise ValueError("metric graph coordinates or center IDs changed")
        if metric_context.digest != self.context_digest:
            raise ValueError("metric graph belongs to a different metric context")
        if not np.array_equal(source_coordinates, self.source_xy) or not np.array_equal(
            sources, self.source_ids
        ):
            raise ValueError("metric graph source geometry or source IDs changed")
        if isinstance(support_width, bool) or support_width != self.support_ids.shape[1]:
            raise ValueError("metric graph support width changed")
        if not np.array_equal(supports, self.support_ids):
            raise ValueError("metric graph ordered supports changed")
        rebuilt = MetricGraph.create(
            centers=xy,
            center_ids=ids,
            metric_context=metric_context,
            source_xy=source_coordinates,
            source_ids=sources,
            support_ids=supports,
            support_indices=self.support_indices,
        )
        if rebuilt.identity != self.identity:
            raise ValueError("metric graph identity is invalid")


__all__ = ["LocalAffine", "MetricField", "MetricGraph"]
