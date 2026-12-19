from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Literal

import numpy as np
from numpy.typing import NDArray

QueryRole = Literal["opt", "mon", "test"]


def _owned_float_array(
    value: NDArray[np.float64], *, shape_tail: tuple[int, ...], name: str
) -> NDArray[np.float64]:
    array = np.array(value, dtype=np.float64, copy=True, order="C")
    if array.ndim != len(shape_tail) + 1 or array.shape[1:] != shape_tail:
        raise ValueError(f"{name} must have shape (N, {', '.join(map(str, shape_tail))})")
    if not len(array):
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    array.setflags(write=False)
    return array


def _query_digest(xyz: NDArray[np.float64]) -> str:
    return sha256(np.ascontiguousarray(xyz, dtype="<f8").tobytes()).hexdigest()


@dataclass(frozen=True)
class QuerySet:
    """Immutable, physically fixed query coordinates and positive volume weights."""

    name: str
    role: QueryRole
    xyz: NDArray[np.float64]
    weights: NDArray[np.float64]

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("query name must not be empty")
        if self.role not in ("opt", "mon", "test"):
            raise ValueError("query role must be one of opt, mon, test")
        raw_xyz = np.asarray(self.xyz)
        if raw_xyz.ndim != 2 or raw_xyz.shape[1] not in (2, 3):
            raise ValueError("query xyz must have shape (N, 2) or (N, 3)")
        xyz = _owned_float_array(self.xyz, shape_tail=(raw_xyz.shape[1],), name="query xyz")
        weights = _owned_float_array(self.weights, shape_tail=(), name="query weights")
        if len(weights) != len(xyz):
            raise ValueError("query xyz and weights must have the same length")
        if not np.all(weights > 0.0):
            raise ValueError("query weights must be strictly positive")
        object.__setattr__(self, "xyz", xyz)
        object.__setattr__(self, "weights", weights)

    @property
    def digest(self) -> str:
        return _query_digest(self.xyz)

    @property
    def dimension(self) -> int:
        return int(self.xyz.shape[1])


@dataclass(frozen=True)
class QueryGraph:
    """Stable support IDs selected for every physical query coordinate."""

    query_xyz: NDArray[np.float64]
    query_digest: str
    support_ids: NDArray[np.int64]
    support_indices: NDArray[np.int64]
    cloud_ids: NDArray[np.int64]

    def __post_init__(self) -> None:
        raw_xyz = np.asarray(self.query_xyz)
        if raw_xyz.ndim != 2 or raw_xyz.shape[1] not in (2, 3):
            raise ValueError("graph query xyz must have shape (N, 2) or (N, 3)")
        xyz = _owned_float_array(
            self.query_xyz, shape_tail=(raw_xyz.shape[1],), name="graph query xyz"
        )
        ids = np.array(self.support_ids, dtype=np.int64, copy=True, order="C")
        indices = np.array(self.support_indices, dtype=np.int64, copy=True, order="C")
        cloud_ids = np.array(self.cloud_ids, dtype=np.int64, copy=True, order="C")
        if ids.ndim != 2 or indices.shape != ids.shape or ids.shape[0] != len(xyz):
            raise ValueError("graph supports must have shape (query_count, support)")
        if not np.all(np.isfinite(indices)):
            raise ValueError("graph support indices must be finite")
        if (
            cloud_ids.ndim != 1
            or not len(cloud_ids)
            or len(np.unique(cloud_ids)) != len(cloud_ids)
        ):
            raise ValueError("graph cloud IDs must be a nonempty unique one-dimensional array")
        if not np.all(np.isin(ids, cloud_ids)):
            raise ValueError("graph support IDs must belong to graph cloud IDs")
        ids.setflags(write=False)
        indices.setflags(write=False)
        cloud_ids.setflags(write=False)
        if self.query_digest != _query_digest(xyz):
            raise ValueError("graph query digest does not match graph query coordinates")
        object.__setattr__(self, "query_xyz", xyz)
        object.__setattr__(self, "support_ids", ids)
        object.__setattr__(self, "support_indices", indices)
        object.__setattr__(self, "cloud_ids", cloud_ids)
