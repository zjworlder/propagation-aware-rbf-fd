"""Geometry protocols and boundary sampling records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int32]


@dataclass(frozen=True)
class BoundarySample:
    xyz: FloatArray
    outward_normal: FloatArray
    feature_id: IntArray


class Geometry(Protocol):
    name: str

    @property
    def bounds(self) -> tuple[FloatArray, FloatArray]: ...

    def signed_distance(self, x: FloatArray) -> FloatArray: ...

    def gradient(self, x: FloatArray) -> FloatArray: ...

    def project(self, x: FloatArray) -> FloatArray: ...

    def feature_id(self, x: FloatArray) -> IntArray: ...

    def sample_boundary(self, spacing: float) -> BoundarySample: ...
