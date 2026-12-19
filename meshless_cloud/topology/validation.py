"""Hard topology checks for candidate graph edges and narrow gaps."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from meshless_cloud.geometry.base import FloatArray, Geometry

EdgeEligibility = Callable[[FloatArray, FloatArray], NDArray[np.bool_]]


@dataclass(frozen=True)
class NarrowGapAssessment:
    gap: float
    local_spacing: float
    gap_over_h: float
    resolvable: bool
    topology_preserved: bool | None
    reason_code: str


@dataclass(frozen=True)
class PhysicalDomainEdgeEligibility:
    body: Geometry
    farfield: Geometry
    samples: int = 17
    tolerance: float = 1e-12
    max_sample_points: int = 262_144
    rule_id: str = "sampled-physical-domain-ghost-aware-v1"

    def __post_init__(self) -> None:
        if self.samples < 3:
            raise ValueError("edge validation requires at least three samples")
        if self.tolerance < 0.0:
            raise ValueError("edge validation tolerance must be nonnegative")
        if self.max_sample_points < self.samples:
            raise ValueError("max_sample_points must hold at least one sampled edge")

    def __call__(self, starts: FloatArray, ends: FloatArray) -> NDArray[np.bool_]:
        start_points = np.asarray(starts, dtype=np.float64)
        end_points = np.asarray(ends, dtype=np.float64)
        if (
            start_points.ndim != 2
            or start_points.shape[1] != 3
            or end_points.shape != start_points.shape
        ):
            raise ValueError("edge endpoints must have equal shapes (M, 3)")
        eligible = np.empty(len(start_points), dtype=bool)
        fractions = np.linspace(0.0, 1.0, self.samples, dtype=np.float64)
        edges_per_chunk = max(1, self.max_sample_points // self.samples)
        for first in range(0, len(start_points), edges_per_chunk):
            last = min(first + edges_per_chunk, len(start_points))
            chunk_starts = start_points[first:last, None, :]
            chunk_ends = end_points[first:last, None, :]
            sampled = (1.0 - fractions[None, :, None]) * chunk_starts + fractions[
                None, :, None
            ] * chunk_ends
            flat_samples = sampled.reshape(-1, 3)
            body_distance = np.asarray(
                self.body.signed_distance(flat_samples), dtype=np.float64
            ).reshape(last - first, self.samples)
            farfield_distance = np.asarray(
                self.farfield.signed_distance(flat_samples), dtype=np.float64
            ).reshape(last - first, self.samples)
            if not np.all(np.isfinite(body_distance)) or not np.all(
                np.isfinite(farfield_distance)
            ):
                raise ValueError("geometry returned non-finite signed distance")
            intentional_ghost_edge = (body_distance[:, 0] < -self.tolerance) | (
                body_distance[:, -1] < -self.tolerance
            )
            body_admissible = intentional_ghost_edge | np.all(
                body_distance >= -self.tolerance, axis=1
            )
            eligible[first:last] = body_admissible & np.all(
                farfield_distance <= self.tolerance, axis=1
            )
        return eligible


def physical_domain_edge_eligibility(
    body: Geometry,
    farfield: Geometry,
    *,
    samples: int = 17,
    tolerance: float = 1e-12,
) -> EdgeEligibility:
    return PhysicalDomainEdgeEligibility(
        body=body,
        farfield=farfield,
        samples=samples,
        tolerance=tolerance,
    )


def assess_narrow_gap(gap: float, local_spacing: float) -> NarrowGapAssessment:
    if gap <= 0.0 or local_spacing <= 0.0:
        raise ValueError("gap and local_spacing must be positive")
    ratio = gap / local_spacing
    resolvable = ratio >= 2.0
    return NarrowGapAssessment(
        gap=gap,
        local_spacing=local_spacing,
        gap_over_h=ratio,
        resolvable=resolvable,
        topology_preserved=None if resolvable else False,
        reason_code="resolvable" if resolvable else "input_unresolvable",
    )


def edge_crosses_wall(
    start: np.ndarray,
    end: np.ndarray,
    body: Geometry,
    *,
    samples: int = 17,
    tolerance: float = 1e-12,
) -> bool:
    if samples < 3:
        raise ValueError("edge validation requires at least three samples")
    fractions = np.linspace(0.0, 1.0, samples)
    points = (1.0 - fractions[:, None]) * np.asarray(start) + fractions[:, None] * np.asarray(end)
    return bool(np.any(body.signed_distance(points) < -tolerance))
