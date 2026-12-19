"""Two-dimensional analytic signed-distance geometries."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, pi

import numpy as np

from meshless_cloud.geometry.base import BoundarySample, FloatArray, IntArray


def _points(value: FloatArray) -> tuple[FloatArray, bool]:
    points = np.asarray(value, dtype=np.float64)
    single = points.ndim == 1
    if single:
        points = points[None, :]
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("geometry coordinates must have shape (N, 3) or (3,)")
    return points, single


def _restore(points: FloatArray, single: bool) -> FloatArray:
    return points[0] if single else points


def _normalize(vectors: FloatArray) -> FloatArray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    result = np.zeros_like(vectors)
    nonzero = norms[:, 0] > 1e-15
    result[nonzero] = vectors[nonzero] / norms[nonzero]
    result[~nonzero, 0] = 1.0
    return result


def _project_level_set(geometry: object, value: FloatArray) -> FloatArray:
    points, single = _points(value)
    projected = points.copy()
    for _ in range(80):
        distance = geometry.signed_distance(projected)  # type: ignore[attr-defined]
        if float(np.max(np.abs(distance))) <= 1e-12:
            break
        gradient = geometry.gradient(projected)  # type: ignore[attr-defined]
        projected -= distance[:, None] * gradient
    return _restore(projected, single)


def _polygon_boundary(vertices: FloatArray, spacing: float) -> BoundarySample:
    if spacing <= 0.0:
        raise ValueError("boundary spacing must be positive")
    points: list[FloatArray] = []
    normals: list[FloatArray] = []
    features: list[int] = []
    for index, start in enumerate(vertices):
        end = vertices[(index + 1) % len(vertices)]
        edge = end - start
        length = float(np.linalg.norm(edge[:2]))
        count = max(1, int(ceil(length / spacing)))
        outward = np.array([edge[1], -edge[0], 0.0], dtype=np.float64) / length
        for offset in range(count):
            fraction = offset / count
            points.append(start + fraction * edge)
            normals.append(outward)
            features.append(index if offset == 0 else -1)
    return BoundarySample(
        xyz=np.asarray(points, dtype=np.float64),
        outward_normal=np.asarray(normals, dtype=np.float64),
        feature_id=np.asarray(features, dtype=np.int32),
    )


@dataclass(frozen=True)
class Circle:
    center: tuple[float, float]
    radius: float
    name: str = "circle"

    def __post_init__(self) -> None:
        if self.radius <= 0.0:
            raise ValueError("circle radius must be positive")

    @property
    def bounds(self) -> tuple[FloatArray, FloatArray]:
        centre = np.array([*self.center, 0.0], dtype=np.float64)
        extent = np.array([self.radius, self.radius, 0.0], dtype=np.float64)
        return centre - extent, centre + extent

    def signed_distance(self, x: FloatArray) -> FloatArray:
        points, _ = _points(x)
        delta = points[:, :2] - np.asarray(self.center)
        return np.linalg.norm(delta, axis=1) - self.radius

    def gradient(self, x: FloatArray) -> FloatArray:
        points, single = _points(x)
        delta = np.column_stack(
            (points[:, 0] - self.center[0], points[:, 1] - self.center[1], np.zeros(len(points)))
        )
        return _restore(_normalize(delta), single)

    def project(self, x: FloatArray) -> FloatArray:
        points, single = _points(x)
        centre = np.array([*self.center, 0.0], dtype=np.float64)
        direction = _normalize(points - centre)
        projected = centre + self.radius * direction
        return _restore(projected, single)

    def feature_id(self, x: FloatArray) -> IntArray:
        points, _ = _points(x)
        return np.full(len(points), -1, dtype=np.int32)

    def sample_boundary(self, spacing: float) -> BoundarySample:
        count = max(8, int(ceil(2.0 * pi * self.radius / spacing)))
        angles = 2.0 * pi * np.arange(count, dtype=np.float64) / count
        normals = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(count)))
        centre = np.array([*self.center, 0.0], dtype=np.float64)
        return BoundarySample(
            xyz=centre + self.radius * normals,
            outward_normal=normals,
            feature_id=np.full(count, -1, dtype=np.int32),
        )


@dataclass(frozen=True)
class Annulus:
    center: tuple[float, float]
    inner_radius: float
    outer_radius: float
    name: str = "annulus"

    def __post_init__(self) -> None:
        if self.inner_radius <= 0.0 or self.outer_radius <= self.inner_radius:
            raise ValueError("annulus requires 0 < inner_radius < outer_radius")

    @property
    def bounds(self) -> tuple[FloatArray, FloatArray]:
        centre = np.array([*self.center, 0.0], dtype=np.float64)
        extent = np.array([self.outer_radius, self.outer_radius, 0.0], dtype=np.float64)
        return centre - extent, centre + extent

    def signed_distance(self, x: FloatArray) -> FloatArray:
        points, _ = _points(x)
        radius = np.linalg.norm(points[:, :2] - np.asarray(self.center), axis=1)
        return np.maximum(self.inner_radius - radius, radius - self.outer_radius)

    def gradient(self, x: FloatArray) -> FloatArray:
        points, single = _points(x)
        centre = np.array([*self.center, 0.0], dtype=np.float64)
        radial = _normalize(points - centre)
        radius = np.linalg.norm(points[:, :2] - np.asarray(self.center), axis=1)
        use_inner = np.abs(radius - self.inner_radius) <= np.abs(radius - self.outer_radius)
        radial[use_inner] *= -1.0
        return _restore(radial, single)

    def project(self, x: FloatArray) -> FloatArray:
        points, single = _points(x)
        centre = np.array([*self.center, 0.0], dtype=np.float64)
        radial = _normalize(points - centre)
        radius = np.linalg.norm(points[:, :2] - np.asarray(self.center), axis=1)
        target = np.where(
            np.abs(radius - self.inner_radius) <= np.abs(radius - self.outer_radius),
            self.inner_radius,
            self.outer_radius,
        )
        return _restore(centre + target[:, None] * radial, single)

    def feature_id(self, x: FloatArray) -> IntArray:
        points, _ = _points(x)
        return np.full(len(points), -1, dtype=np.int32)

    def sample_boundary(self, spacing: float) -> BoundarySample:
        outer = Circle(self.center, self.outer_radius).sample_boundary(spacing)
        inner = Circle(self.center, self.inner_radius).sample_boundary(spacing)
        return BoundarySample(
            xyz=np.vstack((outer.xyz, inner.xyz)),
            outward_normal=np.vstack((outer.outward_normal, -inner.outward_normal)),
            feature_id=np.full(len(outer.xyz) + len(inner.xyz), -1, dtype=np.int32),
        )


@dataclass(frozen=True)
class AxisAlignedBox2D:
    lower: tuple[float, float]
    upper: tuple[float, float]
    name: str = "box"

    def __post_init__(self) -> None:
        if self.upper[0] <= self.lower[0] or self.upper[1] <= self.lower[1]:
            raise ValueError("box upper bounds must exceed lower bounds")

    @property
    def bounds(self) -> tuple[FloatArray, FloatArray]:
        return (
            np.array([*self.lower, 0.0], dtype=np.float64),
            np.array([*self.upper, 0.0], dtype=np.float64),
        )

    @property
    def vertices(self) -> FloatArray:
        x0, y0 = self.lower
        x1, y1 = self.upper
        return np.array(
            [[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]],
            dtype=np.float64,
        )

    def signed_distance(self, x: FloatArray) -> FloatArray:
        points, _ = _points(x)
        centre = 0.5 * (np.asarray(self.lower) + np.asarray(self.upper))
        half = 0.5 * (np.asarray(self.upper) - np.asarray(self.lower))
        q = np.abs(points[:, :2] - centre) - half
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside = np.minimum(np.maximum(q[:, 0], q[:, 1]), 0.0)
        return outside + inside

    def gradient(self, x: FloatArray) -> FloatArray:
        points, single = _points(x)
        epsilon = 1e-7 * max(self.upper[0] - self.lower[0], self.upper[1] - self.lower[1])
        gradients = np.zeros_like(points)
        for axis in (0, 1):
            offset = np.zeros(3)
            offset[axis] = epsilon
            gradients[:, axis] = (
                self.signed_distance(points + offset) - self.signed_distance(points - offset)
            ) / (2.0 * epsilon)
        return _restore(_normalize(gradients), single)

    def project(self, x: FloatArray) -> FloatArray:
        return _project_level_set(self, x)

    def feature_id(self, x: FloatArray) -> IntArray:
        points, _ = _points(x)
        distances = np.linalg.norm(points[:, None, :] - self.vertices[None, :, :], axis=2)
        nearest = np.argmin(distances, axis=1)
        result = np.full(len(points), -1, dtype=np.int32)
        close = distances[np.arange(len(points)), nearest] <= 1e-10
        result[close] = nearest[close].astype(np.int32)
        return result

    def sample_boundary(self, spacing: float) -> BoundarySample:
        return _polygon_boundary(self.vertices, spacing)


@dataclass(frozen=True)
class LShape:
    origin: tuple[float, float]
    size: float
    cut_fraction: float = 0.5
    name: str = "l-shape"

    def __post_init__(self) -> None:
        if self.size <= 0.0 or not 0.0 < self.cut_fraction < 1.0:
            raise ValueError("L-shape requires positive size and 0 < cut_fraction < 1")

    @property
    def bounds(self) -> tuple[FloatArray, FloatArray]:
        lower = np.array([*self.origin, 0.0], dtype=np.float64)
        return lower, lower + np.array([self.size, self.size, 0.0])

    @property
    def vertices(self) -> FloatArray:
        x0, y0 = self.origin
        x1, y1 = x0 + self.size, y0 + self.size
        cut_x = x0 + self.cut_fraction * self.size
        cut_y = y0 + self.cut_fraction * self.size
        return np.array(
            [
                [x0, y0, 0.0],
                [x1, y0, 0.0],
                [x1, cut_y, 0.0],
                [cut_x, cut_y, 0.0],
                [cut_x, y1, 0.0],
                [x0, y1, 0.0],
            ],
            dtype=np.float64,
        )

    @property
    def _parts(self) -> tuple[AxisAlignedBox2D, AxisAlignedBox2D]:
        x0, y0 = self.origin
        x1, y1 = x0 + self.size, y0 + self.size
        cut_x = x0 + self.cut_fraction * self.size
        cut_y = y0 + self.cut_fraction * self.size
        return AxisAlignedBox2D((x0, y0), (x1, cut_y)), AxisAlignedBox2D((x0, y0), (cut_x, y1))

    def signed_distance(self, x: FloatArray) -> FloatArray:
        horizontal, vertical = self._parts
        return np.minimum(horizontal.signed_distance(x), vertical.signed_distance(x))

    def gradient(self, x: FloatArray) -> FloatArray:
        points, single = _points(x)
        horizontal, vertical = self._parts
        left = horizontal.signed_distance(points)
        right = vertical.signed_distance(points)
        result = vertical.gradient(points)
        choose_horizontal = left <= right
        result[choose_horizontal] = horizontal.gradient(points[choose_horizontal])
        return _restore(result, single)

    def project(self, x: FloatArray) -> FloatArray:
        return _project_level_set(self, x)

    def feature_id(self, x: FloatArray) -> IntArray:
        points, _ = _points(x)
        distances = np.linalg.norm(points[:, None, :] - self.vertices[None, :, :], axis=2)
        nearest = np.argmin(distances, axis=1)
        result = np.full(len(points), -1, dtype=np.int32)
        close = distances[np.arange(len(points)), nearest] <= 1e-10
        result[close] = nearest[close].astype(np.int32)
        return result

    def sample_boundary(self, spacing: float) -> BoundarySample:
        return _polygon_boundary(self.vertices, spacing)


@dataclass(frozen=True)
class Flower:
    center: tuple[float, float]
    mean_radius: float
    amplitude: float
    petals: int
    name: str = "flower"

    def __post_init__(self) -> None:
        if self.mean_radius <= 0.0 or not 0.0 <= self.amplitude < 1.0 or self.petals < 2:
            raise ValueError("invalid flower parameters")

    @property
    def bounds(self) -> tuple[FloatArray, FloatArray]:
        radius = self.mean_radius * (1.0 + self.amplitude)
        centre = np.array([*self.center, 0.0], dtype=np.float64)
        return centre - [radius, radius, 0.0], centre + [radius, radius, 0.0]

    def _polar(self, points: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        dx = points[:, 0] - self.center[0]
        dy = points[:, 1] - self.center[1]
        return np.hypot(dx, dy), np.arctan2(dy, dx), np.column_stack((dx, dy))

    def _radius(self, angle: FloatArray) -> FloatArray:
        return self.mean_radius * (1.0 + self.amplitude * np.cos(self.petals * angle))

    def signed_distance(self, x: FloatArray) -> FloatArray:
        points, _ = _points(x)
        radius, angle, _ = self._polar(points)
        return radius - self._radius(angle)

    def gradient(self, x: FloatArray) -> FloatArray:
        points, single = _points(x)
        radius, angle, delta = self._polar(points)
        safe_radius = np.maximum(radius, 1e-15)
        radial = delta / safe_radius[:, None]
        theta_gradient = np.column_stack((-delta[:, 1], delta[:, 0])) / safe_radius[:, None] ** 2
        radius_derivative = (
            -self.mean_radius * self.amplitude * self.petals * np.sin(self.petals * angle)
        )
        gradient_2d = radial - radius_derivative[:, None] * theta_gradient
        result = np.column_stack((gradient_2d, np.zeros(len(points))))
        return _restore(_normalize(result), single)

    def project(self, x: FloatArray) -> FloatArray:
        points, single = _points(x)
        _, angle, _ = self._polar(points)
        radius = self._radius(angle)
        projected = np.column_stack(
            (
                self.center[0] + radius * np.cos(angle),
                self.center[1] + radius * np.sin(angle),
                np.zeros(len(points)),
            )
        )
        return _restore(projected, single)

    def feature_id(self, x: FloatArray) -> IntArray:
        points, _ = _points(x)
        return np.full(len(points), -1, dtype=np.int32)

    def sample_boundary(self, spacing: float) -> BoundarySample:
        estimated_perimeter = (
            2.0 * pi * self.mean_radius * (1.0 + self.amplitude * self.petals / 2.0)
        )
        count = max(16, int(ceil(estimated_perimeter / spacing)))
        angle = 2.0 * pi * np.arange(count, dtype=np.float64) / count
        radius = self._radius(angle)
        points = np.column_stack(
            (
                self.center[0] + radius * np.cos(angle),
                self.center[1] + radius * np.sin(angle),
                np.zeros(count),
            )
        )
        return BoundarySample(
            xyz=points,
            outward_normal=self.gradient(points),
            feature_id=np.full(count, -1, dtype=np.int32),
        )


@dataclass(frozen=True)
class Dumbbell:
    center_distance: float
    lobe_radius: float
    bridge_half_width: float
    name: str = "dumbbell"

    def __post_init__(self) -> None:
        if self.center_distance <= 0.0 or self.lobe_radius <= 0.0 or self.bridge_half_width <= 0.0:
            raise ValueError("dumbbell dimensions must be positive")

    @property
    def _parts(self) -> tuple[Circle, Circle, AxisAlignedBox2D]:
        half = 0.5 * self.center_distance
        return (
            Circle((-half, 0.0), self.lobe_radius),
            Circle((half, 0.0), self.lobe_radius),
            AxisAlignedBox2D((-half, -self.bridge_half_width), (half, self.bridge_half_width)),
        )

    @property
    def bounds(self) -> tuple[FloatArray, FloatArray]:
        half = 0.5 * self.center_distance
        return (
            np.array([-half - self.lobe_radius, -self.lobe_radius, 0.0]),
            np.array([half + self.lobe_radius, self.lobe_radius, 0.0]),
        )

    def signed_distance(self, x: FloatArray) -> FloatArray:
        return np.min(np.vstack([part.signed_distance(x) for part in self._parts]), axis=0)

    def gradient(self, x: FloatArray) -> FloatArray:
        points, single = _points(x)
        parts = self._parts
        distances = np.column_stack([part.signed_distance(points) for part in parts])
        selected = np.argmin(distances, axis=1)
        result = np.zeros_like(points)
        for index, part in enumerate(parts):
            mask = selected == index
            if np.any(mask):
                result[mask] = part.gradient(points[mask])
        return _restore(result, single)

    def project(self, x: FloatArray) -> FloatArray:
        return _project_level_set(self, x)

    def feature_id(self, x: FloatArray) -> IntArray:
        points, _ = _points(x)
        return np.full(len(points), -1, dtype=np.int32)

    def sample_boundary(self, spacing: float) -> BoundarySample:
        lower, upper = self.bounds
        radius_bound = float(np.linalg.norm(upper[:2] - lower[:2]))
        count = max(24, int(ceil(2.0 * pi * radius_bound / spacing)))
        angles = 2.0 * pi * np.arange(count, dtype=np.float64) / count
        directions = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(count)))
        low = np.zeros(count)
        high = np.full(count, radius_bound)
        for _ in range(60):
            middle = 0.5 * (low + high)
            distance = self.signed_distance(directions * middle[:, None])
            inside = distance <= 0.0
            low[inside] = middle[inside]
            high[~inside] = middle[~inside]
        points = directions * (0.5 * (low + high))[:, None]
        return BoundarySample(
            xyz=points,
            outward_normal=self.gradient(points),
            feature_id=np.full(count, -1, dtype=np.int32),
        )


@dataclass(frozen=True)
class ChannelCylinder:
    channel_lower: tuple[float, float]
    channel_upper: tuple[float, float]
    cylinder_center: tuple[float, float]
    cylinder_radius: float
    body: Circle = field(init=False)
    farfield: AxisAlignedBox2D = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "body",
            Circle(self.cylinder_center, self.cylinder_radius, "cylinder"),
        )
        object.__setattr__(
            self,
            "farfield",
            AxisAlignedBox2D(self.channel_lower, self.channel_upper, "channel"),
        )
