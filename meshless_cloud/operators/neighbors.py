"""Deterministic nearest-neighbour graphs keyed by stable node IDs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from meshless_cloud.geometry.base import FloatArray
from meshless_cloud.topology.validation import EdgeEligibility

DiagnosticValue = int | float | str
NumericPolicy = Literal[
    "physical-kdtree-distance-v1",
    "query-tolerance-recomputed-norm-v1",
]

PHYSICAL_DISTANCE_POLICY: NumericPolicy = "physical-kdtree-distance-v1"
QUERY_DISTANCE_POLICY: NumericPolicy = "query-tolerance-recomputed-norm-v1"
INSERTED_SOURCE_INDEX = -1
LINF_BROAD_PHASE_METRIC = "LINF"
_AUTHENTICITY_TOKEN = object()


class InsufficientVisibleNeighbors(ValueError):
    """Raised when an exact-size admissible stencil cannot be constructed."""

    def __init__(
        self,
        *,
        center_ids: tuple[int, ...],
        requested: int,
        eligible_count: int,
        best_visible: int,
    ) -> None:
        self.center_ids = center_ids
        self.requested = requested
        self.eligible_count = eligible_count
        self.best_visible = best_visible
        super().__init__(
            "insufficient_visible_neighbors: "
            f"centers={center_ids}, requested={requested}, "
            f"eligible={eligible_count}, best_visible={best_visible}"
        )


def _readonly(value: Any, dtype: Any) -> np.ndarray:
    owned = np.array(value, dtype=dtype, copy=True, order="C")
    immutable_bytes = owned.tobytes(order="C")
    return np.frombuffer(immutable_bytes, dtype=owned.dtype).reshape(owned.shape)


def _strict_signed_ids(value: Any, label: str) -> NDArray[np.int64]:
    raw = np.asarray(value)
    if raw.size == 0:
        if raw.ndim > 1:
            raise ValueError(f"{label} must have one-dimensional shape")
        return _readonly(np.empty(0, dtype=np.int64), np.int64)
    if raw.ndim != 1:
        raise ValueError(f"{label} must have one-dimensional shape")
    if raw.dtype.kind != "i" or raw.dtype.itemsize > np.dtype(np.int64).itemsize:
        raise ValueError(f"{label} must contain signed integer values")
    result = _readonly(raw, np.int64)
    if len(np.unique(result)) != len(result):
        raise ValueError(f"{label} must contain unique stable IDs")
    return result


@dataclass(frozen=True, slots=True)
class _IndexProof:
    owner_id: int
    token: object
    coordinates: NDArray[np.float64]
    ids: NDArray[np.int64]
    source_indices: NDArray[np.int64]
    dimension: int
    coordinate_scale: float
    identity: str
    tree: cKDTree


@dataclass(frozen=True, slots=True, init=False)
class StableNeighborIndex:
    """Immutable copied coordinates and stable IDs for one-row selection."""

    coordinates: NDArray[np.float64]
    ids: NDArray[np.int64]
    source_indices: NDArray[np.int64]
    dimension: int
    coordinate_scale: float
    identity: str
    _tree: cKDTree
    _proof: _IndexProof
    _authenticity_token: object

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        raise TypeError("StableNeighborIndex is factory-only")

    @classmethod
    def _create(
        cls,
        *,
        coordinates: NDArray[np.float64],
        ids: NDArray[np.int64],
        source_indices: NDArray[np.int64],
        dimension: int,
        coordinate_scale: float,
        identity: str,
        tree: cKDTree,
        token: object,
    ) -> StableNeighborIndex:
        if token is not _AUTHENTICITY_TOKEN:
            raise TypeError("StableNeighborIndex is factory-only")
        result = object.__new__(cls)
        object.__setattr__(result, "coordinates", coordinates)
        object.__setattr__(result, "ids", ids)
        object.__setattr__(result, "source_indices", source_indices)
        object.__setattr__(result, "dimension", dimension)
        object.__setattr__(result, "coordinate_scale", coordinate_scale)
        object.__setattr__(result, "identity", identity)
        object.__setattr__(result, "_tree", tree)
        object.__setattr__(result, "_authenticity_token", token)
        object.__setattr__(
            result,
            "_proof",
            _IndexProof(
                owner_id=id(result),
                token=token,
                coordinates=coordinates,
                ids=ids,
                source_indices=source_indices,
                dimension=dimension,
                coordinate_scale=coordinate_scale,
                identity=identity,
                tree=tree,
            ),
        )
        return result


@dataclass(frozen=True, slots=True, init=False)
class StableNeighborSelection:
    """One deterministic support row plus cutoff and search evidence."""

    ids: NDArray[np.int64]
    source_indices: NDArray[np.int64]
    distances: FloatArray
    cutoff_distance: float
    cutoff_id: int
    discovery_cutoff_distance: float
    discovery_tolerance: float
    numeric_policy: NumericPolicy
    candidates_considered: int
    maximum_parent_pool_size: int
    candidate_edges_tested: int
    candidate_edges_rejected: int
    visible_candidate_margin: int
    _authenticity_token: object

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        raise TypeError("StableNeighborSelection is factory-only")

    @classmethod
    def _create(
        cls,
        *,
        ids: NDArray[np.int64],
        source_indices: NDArray[np.int64],
        distances: FloatArray,
        cutoff_distance: float,
        cutoff_id: int,
        discovery_cutoff_distance: float,
        discovery_tolerance: float,
        numeric_policy: NumericPolicy,
        candidates_considered: int,
        maximum_parent_pool_size: int,
        candidate_edges_tested: int,
        candidate_edges_rejected: int,
        visible_candidate_margin: int,
        token: object,
    ) -> StableNeighborSelection:
        if token is not _AUTHENTICITY_TOKEN:
            raise TypeError("StableNeighborSelection is factory-only")
        result = object.__new__(cls)
        values = {
            "ids": ids,
            "source_indices": source_indices,
            "distances": distances,
            "cutoff_distance": cutoff_distance,
            "cutoff_id": cutoff_id,
            "discovery_cutoff_distance": discovery_cutoff_distance,
            "discovery_tolerance": discovery_tolerance,
            "numeric_policy": numeric_policy,
            "candidates_considered": candidates_considered,
            "maximum_parent_pool_size": maximum_parent_pool_size,
            "candidate_edges_tested": candidate_edges_tested,
            "candidate_edges_rejected": candidate_edges_rejected,
            "visible_candidate_margin": visible_candidate_margin,
            "_authenticity_token": token,
        }
        for name, value in values.items():
            object.__setattr__(result, name, value)
        return result


@dataclass(frozen=True, slots=True)
class MetricNeighborSelection:
    """Exact center-frozen metric ordering with stable-ID ties."""

    ids: NDArray[np.int64]
    source_indices: NDArray[np.int64]
    distances_squared: NDArray[np.float64]
    metric_context_digest: str
    anchor_id: int

    def __post_init__(self) -> None:
        ids = _readonly(self.ids, np.int64)
        indices = _readonly(self.source_indices, np.int64)
        distances = _readonly(self.distances_squared, np.float64)
        if ids.ndim != 1 or indices.shape != ids.shape or distances.shape != ids.shape:
            raise ValueError("metric selection arrays must have matching one-dimensional shape")
        if np.any(distances < 0.0) or not np.all(np.isfinite(distances)):
            raise ValueError("metric selection distances must be finite and nonnegative")
        object.__setattr__(self, "ids", ids)
        object.__setattr__(self, "source_indices", indices)
        object.__setattr__(self, "distances_squared", distances)


def select_metric_neighbor_row(
    index: StableNeighborIndex,
    center: Any,
    metric: Any,
    *,
    stencil_size: int,
) -> MetricNeighborSelection:
    """Return the exact smallest ``(metric distance squared, stable ID)`` pairs."""

    _authenticated_tree(index)
    from meshless_cloud.operators.local_metric import LocalAffine

    if not isinstance(metric, LocalAffine):
        raise TypeError("metric must be a LocalAffine")
    point = np.asarray(center, dtype=np.float64)
    if point.shape != (2,) or index.dimension != 2 or not np.all(np.isfinite(point)):
        raise ValueError("metric neighbor selection requires a finite two-dimensional center")
    if (
        not isinstance(stencil_size, int)
        or isinstance(stencil_size, bool)
        or stencil_size < 1
        or stencil_size > len(index.ids)
    ):
        raise ValueError("stencil_size must fit the metric neighbor index")
    transformed = (index.coordinates - point) @ metric.B.T
    distance2 = np.einsum("ni,ni->n", transformed, transformed)
    order = np.lexsort((index.ids, distance2))[:stencil_size]
    return MetricNeighborSelection(
        ids=index.ids[order],
        source_indices=index.source_indices[order],
        distances_squared=distance2[order],
        metric_context_digest=metric.context_digest,
        anchor_id=metric.anchor_id,
    )


@dataclass(frozen=True, slots=True, init=False)
class StableRadiusCandidates:
    """Authenticated indexed radius candidates with policy-exact distances."""

    ids: NDArray[np.int64]
    source_indices: NDArray[np.int64]
    distances: FloatArray
    threshold_radius: float
    range_radius: float
    search_radius: float
    outward_increment: float
    threshold_radius_bits: int
    range_radius_bits: int
    search_radius_bits: int
    outward_increment_bits: int
    broad_phase_metric: str
    numeric_policy: NumericPolicy
    index_identity: str
    digest: str
    _proof: _RadiusProof
    _authenticity_token: object

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        raise TypeError("StableRadiusCandidates is factory-only")

    @classmethod
    def _create(
        cls,
        *,
        ids: NDArray[np.int64],
        source_indices: NDArray[np.int64],
        distances: FloatArray,
        threshold_radius: float,
        range_radius: float,
        search_radius: float,
        outward_increment: float,
        threshold_radius_bits: int,
        range_radius_bits: int,
        search_radius_bits: int,
        outward_increment_bits: int,
        broad_phase_metric: str,
        numeric_policy: NumericPolicy,
        index_identity: str,
        digest: str,
        token: object,
    ) -> StableRadiusCandidates:
        if token is not _AUTHENTICITY_TOKEN:
            raise TypeError("StableRadiusCandidates is factory-only")
        result = object.__new__(cls)
        for name, value in (
            ("ids", ids),
            ("source_indices", source_indices),
            ("distances", distances),
            ("threshold_radius", threshold_radius),
            ("range_radius", range_radius),
            ("search_radius", search_radius),
            ("outward_increment", outward_increment),
            ("threshold_radius_bits", threshold_radius_bits),
            ("range_radius_bits", range_radius_bits),
            ("search_radius_bits", search_radius_bits),
            ("outward_increment_bits", outward_increment_bits),
            ("broad_phase_metric", broad_phase_metric),
            ("numeric_policy", numeric_policy),
            ("index_identity", index_identity),
            ("digest", digest),
            ("_authenticity_token", token),
        ):
            object.__setattr__(result, name, value)
        object.__setattr__(
            result,
            "_proof",
            _RadiusProof(
                owner_id=id(result),
                token=token,
                digest=digest,
                scalar_values=_radius_scalar_values(result),
                array_ids=(id(ids), id(source_indices), id(distances)),
            ),
        )
        return result


@dataclass(frozen=True, slots=True)
class _RadiusProof:
    owner_id: int
    token: object
    digest: str
    scalar_values: tuple[Any, ...]
    array_ids: tuple[int, ...]


def _index_identity(
    coordinates: NDArray[np.float64],
    ids: NDArray[np.int64],
    source_indices: NDArray[np.int64],
) -> str:
    digest = sha256(b"meshless-stable-neighbor-index-v1\0")
    for array, dtype in (
        (coordinates, "<f8"),
        (ids, "<i8"),
        (source_indices, "<i8"),
    ):
        canonical = np.ascontiguousarray(array, dtype=dtype)
        digest.update(np.asarray(canonical.shape, dtype="<i8").tobytes())
        digest.update(canonical.tobytes())
    return digest.hexdigest()


def prepare_stable_neighbor_index(
    coordinates: Any,
    ids: Any,
    *,
    source_indices: Any | None = None,
) -> StableNeighborIndex:
    """Copy and authenticate one immutable parent point index."""

    points = np.array(coordinates, dtype=np.float64, copy=True, order="C")
    stable_ids = _strict_signed_ids(ids, "ids")
    if points.ndim != 2 or points.shape[1] < 1 or points.shape[0] != len(stable_ids):
        raise ValueError("coordinates and ids must have aligned two-dimensional shape")
    if not len(points):
        raise ValueError("coordinates and ids must not be empty")
    if not np.all(np.isfinite(points)):
        raise ValueError("coordinates must contain only finite values")
    if source_indices is None:
        sources = np.arange(len(points), dtype=np.int64)
    else:
        sources = _strict_signed_ids(source_indices, "source indices")
        if sources.shape != stable_ids.shape or np.any(sources < 0):
            raise ValueError("source indices must be aligned nonnegative signed integers")
    immutable_points = _readonly(points, np.float64)
    immutable_sources = _readonly(sources, np.int64)
    dimension = int(immutable_points.shape[1])
    coordinate_scale = float(max(1.0, np.max(np.abs(immutable_points), initial=0.0)))
    identity = _index_identity(immutable_points, stable_ids, immutable_sources)
    return StableNeighborIndex._create(
        coordinates=immutable_points,
        ids=stable_ids,
        source_indices=immutable_sources,
        dimension=dimension,
        coordinate_scale=coordinate_scale,
        identity=identity,
        tree=cKDTree(immutable_points, copy_data=True),
        token=_AUTHENTICITY_TOKEN,
    )


def _authenticated_tree(index: Any) -> cKDTree:
    if type(index) is not StableNeighborIndex:
        raise TypeError("index must be an authenticated StableNeighborIndex")
    try:
        proof = index._proof
        valid = (
            index._authenticity_token is _AUTHENTICITY_TOKEN
            and type(proof) is _IndexProof
            and proof.owner_id == id(index)
            and proof.token is _AUTHENTICITY_TOKEN
            and proof.coordinates is index.coordinates
            and proof.ids is index.ids
            and proof.source_indices is index.source_indices
            and proof.dimension == index.dimension
            and proof.coordinate_scale == index.coordinate_scale
            and proof.identity == index.identity
            and proof.tree is index._tree
        )
    except AttributeError:
        valid = False
    if not valid:
        raise TypeError("index must be an authenticated StableNeighborIndex")
    return proof.tree


def _tree_query(
    tree: cKDTree, center: NDArray[np.float64], count: int
) -> tuple[FloatArray, NDArray[np.int64]]:
    distances, indices = tree.query(center, k=count, workers=1)
    return (
        np.atleast_1d(np.asarray(distances, dtype=np.float64)),
        np.atleast_1d(np.asarray(indices, dtype=np.int64)),
    )


def _sparse_overlay_kdtree_distances(
    center: NDArray[np.float64], coordinates: NDArray[np.float64]
) -> FloatArray:
    """Return overlay distances aligned to input rows via the selector KDTree path."""

    if not len(coordinates):
        return np.empty(0, dtype=np.float64)
    distances, local_indices = _tree_query(
        cKDTree(coordinates, copy_data=True), center, len(coordinates)
    )
    result = np.empty(len(coordinates), dtype=np.float64)
    result[local_indices] = distances
    return result


def _float64_bits(value: float) -> int:
    return int(np.asarray(value, dtype="<f8").view("<u8"))


def _radius_scalar_values(result: StableRadiusCandidates) -> tuple[Any, ...]:
    return (
        result.threshold_radius,
        result.range_radius,
        result.search_radius,
        result.outward_increment,
        result.threshold_radius_bits,
        result.range_radius_bits,
        result.search_radius_bits,
        result.outward_increment_bits,
        result.broad_phase_metric,
        result.numeric_policy,
        result.index_identity,
        result.digest,
    )


def _radius_digest(
    *,
    ids: np.ndarray,
    source_indices: np.ndarray,
    distances: np.ndarray,
    scalar_values: tuple[Any, ...],
) -> str:
    digest = sha256(b"meshless-stable-radius-candidates-v1\0")
    for array in (ids, source_indices, distances):
        digest.update(array.dtype.str.encode() + b"\0")
        digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
        digest.update(np.ascontiguousarray(array).tobytes())
    for value in scalar_values:
        digest.update(str(value).encode() + b"\0")
    return digest.hexdigest()


def _linf_search_radius(range_radius: float) -> tuple[float, float]:
    """Return the public exact L-infinity radius and its one-ULP expansion.

    For the same finite stored and query coordinates, ``||x-z||_inf`` is no
    larger than ``||x-z||_2``.  Each final Euclidean row cutoff is bounded by
    the authenticated channel range radius (whose query form already includes
    the P32 tolerance band).  Therefore SciPy's public exact-radius contract
    ``query_ball_point(..., p=np.inf, eps=0.0)`` at the next representable
    radius is an indexed superset.  Frozen policy distances and signed-ID ties
    are still recomputed after this broad phase.
    """

    search_radius = float(np.nextafter(range_radius, np.inf))
    return search_radius, search_radius - range_radius


def require_stable_radius_candidates(value: Any) -> StableRadiusCandidates:
    """Authenticate one bounded radius result in O(1)."""

    if type(value) is not StableRadiusCandidates:
        raise TypeError("value must be authenticated stable radius candidates")
    try:
        proof = value._proof
        valid = (
            value._authenticity_token is _AUTHENTICITY_TOKEN
            and type(proof) is _RadiusProof
            and proof.owner_id == id(value)
            and proof.token is _AUTHENTICITY_TOKEN
            and proof.digest == value.digest
            and proof.scalar_values == _radius_scalar_values(value)
            and proof.array_ids == (id(value.ids), id(value.source_indices), id(value.distances))
        )
    except AttributeError:
        valid = False
    if not valid:
        raise TypeError("value must be authenticated stable radius candidates")
    return value


def query_stable_neighbor_radius(
    index: StableNeighborIndex,
    point: Any,
    *,
    threshold_radius: float,
    range_radius: float,
    numeric_policy: NumericPolicy,
) -> StableRadiusCandidates:
    """Return an indexed radius superset with P32 policy-exact distances."""

    tree = _authenticated_tree(index)
    center = np.asarray(point, dtype=np.float64)
    if center.shape != (index.dimension,) or not np.all(np.isfinite(center)):
        raise ValueError("point must be finite and match the index dimension")
    if not np.isfinite(threshold_radius) or threshold_radius < 0.0:
        raise ValueError("threshold radius must be finite and nonnegative")
    if not np.isfinite(range_radius) or range_radius < threshold_radius:
        raise ValueError("range radius must be finite and at least the threshold radius")
    if numeric_policy not in (PHYSICAL_DISTANCE_POLICY, QUERY_DISTANCE_POLICY):
        raise ValueError("numeric policy is not supported")
    search_radius, outward_increment = _linf_search_radius(float(range_radius))
    local = np.asarray(
        tree.query_ball_point(
            center,
            search_radius,
            p=np.inf,
            eps=0.0,
        ),
        dtype=np.int64,
    )
    if len(local):
        order = np.argsort(index.ids[local], kind="stable")
        local = local[order]
        coordinates = index.coordinates[local]
        if numeric_policy == PHYSICAL_DISTANCE_POLICY:
            inserted_tree = cKDTree(center[None, :], copy_data=True)
            distances, _indices = inserted_tree.query(coordinates, k=1, workers=1)
            exact_distances = np.asarray(distances, dtype=np.float64)
        else:
            exact_distances = np.linalg.norm(coordinates - center, axis=1)
    else:
        exact_distances = np.empty(0, dtype=np.float64)
    immutable_ids = _readonly(index.ids[local], np.int64)
    immutable_sources = _readonly(index.source_indices[local], np.int64)
    immutable_distances = _readonly(exact_distances, np.float64)
    threshold_bits = _float64_bits(float(threshold_radius))
    range_bits = _float64_bits(float(range_radius))
    search_bits = _float64_bits(search_radius)
    outward_increment_bits = _float64_bits(outward_increment)
    scalar_values = (
        float(threshold_radius),
        float(range_radius),
        search_radius,
        outward_increment,
        threshold_bits,
        range_bits,
        search_bits,
        outward_increment_bits,
        LINF_BROAD_PHASE_METRIC,
        numeric_policy,
        index.identity,
    )
    digest = _radius_digest(
        ids=immutable_ids,
        source_indices=immutable_sources,
        distances=immutable_distances,
        scalar_values=scalar_values,
    )
    return StableRadiusCandidates._create(
        ids=immutable_ids,
        source_indices=immutable_sources,
        distances=immutable_distances,
        threshold_radius=float(threshold_radius),
        range_radius=float(range_radius),
        search_radius=search_radius,
        outward_increment=outward_increment,
        threshold_radius_bits=threshold_bits,
        range_radius_bits=range_bits,
        search_radius_bits=search_bits,
        outward_increment_bits=outward_increment_bits,
        broad_phase_metric=LINF_BROAD_PHASE_METRIC,
        numeric_policy=numeric_policy,
        index_identity=index.identity,
        digest=digest,
        token=_AUTHENTICITY_TOKEN,
    )


def _selection(
    *,
    ids: NDArray[np.int64],
    source_indices: NDArray[np.int64],
    distances: FloatArray,
    discovery_cutoff: float,
    tolerance: float,
    policy: NumericPolicy,
    candidates_considered: int,
    maximum_parent_pool_size: int,
    tested: int,
    rejected: int,
    visible_margin: int,
) -> StableNeighborSelection:
    immutable_ids = _readonly(ids, np.int64)
    immutable_sources = _readonly(source_indices, np.int64)
    immutable_distances = _readonly(distances, np.float64)
    return StableNeighborSelection._create(
        ids=immutable_ids,
        source_indices=immutable_sources,
        distances=immutable_distances,
        cutoff_distance=float(immutable_distances[-1]),
        cutoff_id=int(immutable_ids[-1]),
        discovery_cutoff_distance=float(discovery_cutoff),
        discovery_tolerance=float(tolerance),
        numeric_policy=policy,
        candidates_considered=int(candidates_considered),
        maximum_parent_pool_size=int(maximum_parent_pool_size),
        candidate_edges_tested=int(tested),
        candidate_edges_rejected=int(rejected),
        visible_candidate_margin=int(visible_margin),
        token=_AUTHENTICITY_TOKEN,
    )


def _overlay_inputs(
    index: StableNeighborIndex,
    removed_ids: Any,
    inserted_ids: Any | None,
    inserted_coordinates: Any | None,
) -> tuple[frozenset[int], NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]]:
    removed = _strict_signed_ids(removed_ids, "removed IDs")
    parent_set = {int(value) for value in index.ids}
    if not set(map(int, removed)).issubset(parent_set):
        raise ValueError("removed IDs must belong to the parent index")
    if (inserted_ids is None) != (inserted_coordinates is None):
        raise ValueError("inserted IDs and coordinates must be provided together")
    if inserted_ids is None:
        inserted = _readonly(np.empty(0, dtype=np.int64), np.int64)
        coordinates = _readonly(np.empty((0, index.dimension), dtype=np.float64), np.float64)
    else:
        inserted = _strict_signed_ids(inserted_ids, "inserted IDs")
        coordinates = np.array(inserted_coordinates, dtype=np.float64, copy=True, order="C")
        if coordinates.shape != (len(inserted), index.dimension):
            raise ValueError("inserted coordinates have incompatible shape")
        if not np.all(np.isfinite(coordinates)):
            raise ValueError("inserted coordinates must contain only finite values")
        coordinates.setflags(write=False)
    removed_set = frozenset(int(value) for value in removed)
    active_parent = parent_set - removed_set
    if active_parent.intersection(map(int, inserted)):
        raise ValueError("inserted IDs overlap active parent IDs")
    sources = _readonly(np.full(len(inserted), INSERTED_SOURCE_INDEX, dtype=np.int64), np.int64)
    return removed_set, inserted, coordinates, sources


def _ordered_candidates(
    ids: NDArray[np.int64],
    sources: NDArray[np.int64],
    coordinates: NDArray[np.float64],
    distances: FloatArray,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], FloatArray]:
    order = np.lexsort((ids, distances))
    return ids[order], sources[order], coordinates[order], distances[order]


def _physical_selection(
    index: StableNeighborIndex,
    center: NDArray[np.float64],
    *,
    stencil_size: int,
    removed: frozenset[int],
    inserted_ids: NDArray[np.int64],
    inserted_coordinates: NDArray[np.float64],
    inserted_sources: NDArray[np.int64],
    edge_eligibility: EdgeEligibility | None,
) -> StableNeighborSelection:
    parent_count = len(index.ids)
    inserted_distances = _sparse_overlay_kdtree_distances(center, inserted_coordinates)
    pool_size = min(parent_count, max(2 * stencil_size, stencil_size + 8))
    while True:
        parent_distances, parent_local = _tree_query(index._tree, center, pool_size)
        keep = np.asarray(
            [int(index.ids[row]) not in removed for row in parent_local], dtype=np.bool_
        )
        local = parent_local[keep]
        ids = np.concatenate((index.ids[local], inserted_ids))
        sources = np.concatenate((index.source_indices[local], inserted_sources))
        coordinates = np.vstack((index.coordinates[local], inserted_coordinates))
        distances = np.concatenate((parent_distances[keep], inserted_distances))
        ids, sources, coordinates, distances = _ordered_candidates(
            ids, sources, coordinates, distances
        )
        if edge_eligibility is None:
            visible = np.ones(len(ids), dtype=np.bool_)
        else:
            starts = np.repeat(center[None, :], len(ids), axis=0)
            visible = np.asarray(edge_eligibility(starts, coordinates), dtype=np.bool_)
            if visible.shape != (len(ids),):
                raise ValueError("edge_eligibility must return a boolean array of shape (M,)")
        visible_columns = np.flatnonzero(visible)
        visible_count = len(visible_columns)
        if visible_count >= stencil_size:
            selected = visible_columns[:stencil_size]
            cutoff = float(distances[selected[-1]])
            resolved = pool_size == parent_count or float(parent_distances[-1]) > cutoff
            if resolved:
                return _selection(
                    ids=ids[selected],
                    source_indices=sources[selected],
                    distances=distances[selected],
                    discovery_cutoff=cutoff,
                    tolerance=0.0,
                    policy=PHYSICAL_DISTANCE_POLICY,
                    candidates_considered=len(ids),
                    maximum_parent_pool_size=pool_size,
                    tested=len(ids),
                    rejected=int(np.count_nonzero(~visible)),
                    visible_margin=visible_count - stencil_size,
                )
        if pool_size == parent_count:
            raise InsufficientVisibleNeighbors(
                center_ids=(),
                requested=stencil_size,
                eligible_count=parent_count - len(removed) + len(inserted_ids),
                best_visible=visible_count,
            )
        pool_size = min(parent_count, 2 * pool_size)


def _query_selection(
    index: StableNeighborIndex,
    center: NDArray[np.float64],
    *,
    stencil_size: int,
    removed: frozenset[int],
    inserted_ids: NDArray[np.int64],
    inserted_coordinates: NDArray[np.float64],
    inserted_sources: NDArray[np.int64],
) -> StableNeighborSelection:
    parent_count = len(index.ids)
    inserted_tree = (
        None if not len(inserted_coordinates) else cKDTree(inserted_coordinates, copy_data=True)
    )
    inserted_tree_distances = _sparse_overlay_kdtree_distances(center, inserted_coordinates)
    pool_size = min(parent_count, max(1, stencil_size))
    while True:
        parent_distances, parent_local = _tree_query(index._tree, center, pool_size)
        keep = np.asarray(
            [int(index.ids[row]) not in removed for row in parent_local], dtype=np.bool_
        )
        active_distances = np.concatenate((parent_distances[keep], inserted_tree_distances))
        active_ids = np.concatenate((index.ids[parent_local[keep]], inserted_ids))
        order = np.lexsort((active_ids, active_distances))
        if len(order) >= stencil_size:
            discovery_cutoff = float(active_distances[order[stencil_size - 1]])
            if pool_size == parent_count or float(parent_distances[-1]) >= discovery_cutoff:
                break
        if pool_size == parent_count:
            raise ValueError("stencil_size exceeds the active parent and overlay nodes")
        pool_size = min(parent_count, 2 * pool_size)

    tolerance = 8.0 * np.finfo(np.float64).eps * max(1.0, discovery_cutoff)
    radius = discovery_cutoff + tolerance
    parent_ball = np.asarray(index._tree.query_ball_point(center, radius), dtype=np.int64)
    parent_keep = np.asarray(
        [int(index.ids[row]) not in removed for row in parent_ball], dtype=np.bool_
    )
    parent_ball = parent_ball[parent_keep]
    if inserted_tree is None:
        inserted_ball = np.empty(0, dtype=np.int64)
    else:
        inserted_ball = np.asarray(inserted_tree.query_ball_point(center, radius), dtype=np.int64)
    ids = np.concatenate((index.ids[parent_ball], inserted_ids[inserted_ball]))
    sources = np.concatenate((index.source_indices[parent_ball], inserted_sources[inserted_ball]))
    coordinates = np.vstack((index.coordinates[parent_ball], inserted_coordinates[inserted_ball]))
    distances = np.linalg.norm(coordinates - center, axis=1)
    ids, sources, _coordinates, distances = _ordered_candidates(
        ids, sources, coordinates, distances
    )
    if len(ids) < stencil_size:
        raise ValueError("query tolerance candidate set is smaller than stencil_size")
    return _selection(
        ids=ids[:stencil_size],
        source_indices=sources[:stencil_size],
        distances=distances[:stencil_size],
        discovery_cutoff=discovery_cutoff,
        tolerance=tolerance,
        policy=QUERY_DISTANCE_POLICY,
        candidates_considered=len(ids),
        maximum_parent_pool_size=pool_size,
        tested=len(ids),
        rejected=0,
        visible_margin=len(ids) - stencil_size,
    )


def select_stable_neighbor_row(
    index: StableNeighborIndex,
    center: Any,
    *,
    stencil_size: int,
    removed_ids: Any = (),
    inserted_ids: Any | None = None,
    inserted_coordinates: Any | None = None,
    edge_eligibility: EdgeEligibility | None = None,
    numeric_policy: NumericPolicy = PHYSICAL_DISTANCE_POLICY,
) -> StableNeighborSelection:
    """Select one exact support row from a parent index plus a sparse overlay."""

    _authenticated_tree(index)
    point = np.asarray(center, dtype=np.float64)
    if point.shape != (index.dimension,) or not np.all(np.isfinite(point)):
        raise ValueError("center must be a finite point matching the index dimension")
    if not isinstance(stencil_size, int) or isinstance(stencil_size, bool) or stencil_size < 1:
        raise ValueError("stencil_size must be a positive integer")
    if numeric_policy not in (PHYSICAL_DISTANCE_POLICY, QUERY_DISTANCE_POLICY):
        raise ValueError("numeric policy is not supported")
    if numeric_policy == QUERY_DISTANCE_POLICY and edge_eligibility is not None:
        raise ValueError("query numeric policy does not accept edge eligibility")
    removed, inserted, inserted_xyz, inserted_sources = _overlay_inputs(
        index, removed_ids, inserted_ids, inserted_coordinates
    )
    active_count = len(index.ids) - len(removed) + len(inserted)
    if stencil_size > active_count:
        raise ValueError("stencil_size exceeds the active parent and overlay nodes")
    if numeric_policy == PHYSICAL_DISTANCE_POLICY:
        return _physical_selection(
            index,
            point,
            stencil_size=stencil_size,
            removed=removed,
            inserted_ids=inserted,
            inserted_coordinates=inserted_xyz,
            inserted_sources=inserted_sources,
            edge_eligibility=edge_eligibility,
        )
    return _query_selection(
        index,
        point,
        stencil_size=stencil_size,
        removed=removed,
        inserted_ids=inserted,
        inserted_coordinates=inserted_xyz,
        inserted_sources=inserted_sources,
    )


@dataclass(frozen=True)
class NeighborGraph:
    center_ids: NDArray[np.int64]
    neighbor_ids: NDArray[np.int64]
    neighbor_indices: NDArray[np.int64]
    distances: FloatArray
    graph_sha256: str
    diagnostics: Mapping[str, DiagnosticValue]


def _graph_sha256(center_ids: NDArray[np.int64], neighbor_ids: NDArray[np.int64]) -> str:
    digest = sha256()
    for array in (center_ids, neighbor_ids):
        canonical = np.ascontiguousarray(array, dtype="<i8")
        digest.update(np.asarray(canonical.shape, dtype="<i8").tobytes())
        digest.update(canonical.tobytes())
    return digest.hexdigest()


def _candidate_order(
    candidate_indices: NDArray[np.int64],
    distances: FloatArray,
    stable_ids: NDArray[np.int64],
) -> tuple[NDArray[np.int64], FloatArray]:
    candidate_ids = stable_ids[candidate_indices]
    order = np.lexsort((candidate_ids, distances), axis=1)
    return (
        np.take_along_axis(candidate_indices, order, axis=1),
        np.take_along_axis(distances, order, axis=1),
    )


def build_neighbor_graph(
    xyz: FloatArray,
    ids: NDArray[np.int64],
    *,
    stencil_size: int,
    center_mask: NDArray[np.bool_] | None = None,
    eligible_neighbor_mask: NDArray[np.bool_] | None = None,
    edge_eligibility: EdgeEligibility | None = None,
) -> NeighborGraph:
    points = np.asarray(xyz, dtype=np.float64)
    stable_ids = np.asarray(ids, dtype=np.int64)
    if points.ndim != 2 or points.shape[1] != 3 or stable_ids.shape != (len(points),):
        raise ValueError("xyz and ids must have shapes (N, 3) and (N,)")
    if not np.all(np.isfinite(points)):
        raise ValueError("xyz must contain only finite coordinates")
    if len(np.unique(stable_ids)) != len(stable_ids):
        raise ValueError("ids must be unique")

    centers = np.asarray(
        np.ones(len(points), dtype=bool) if center_mask is None else center_mask,
        dtype=bool,
    )
    eligible = np.asarray(
        np.ones(len(points), dtype=bool)
        if eligible_neighbor_mask is None
        else eligible_neighbor_mask,
        dtype=bool,
    )
    if centers.shape != (len(points),) or eligible.shape != (len(points),):
        raise ValueError("center and eligible-neighbor masks must have shape (N,)")

    center_indices = np.flatnonzero(centers)
    eligible_indices = np.flatnonzero(eligible)
    eligible_count = len(eligible_indices)
    if stencil_size <= 0 or stencil_size > eligible_count:
        raise ValueError("stencil_size must be positive and no larger than eligible nodes")

    center_ids = stable_ids[center_indices].copy()
    neighbor_indices = np.empty((len(center_indices), stencil_size), dtype=np.int64)
    neighbor_distances = np.empty((len(center_indices), stencil_size), dtype=np.float64)
    if len(center_indices) == 0:
        neighbor_ids = stable_ids[neighbor_indices]
        return NeighborGraph(
            center_ids=center_ids,
            neighbor_ids=neighbor_ids,
            neighbor_indices=neighbor_indices,
            distances=neighbor_distances,
            graph_sha256=_graph_sha256(center_ids, neighbor_ids),
            diagnostics={
                "visibility_rule": "none"
                if edge_eligibility is None
                else str(getattr(edge_eligibility, "rule_id", "custom")),
                "candidate_edges_tested": 0,
                "candidate_edges_rejected": 0,
                "maximum_candidate_pool_size": 0,
                "minimum_visible_candidate_margin": 0,
            },
        )
    index = prepare_stable_neighbor_index(
        points[eligible_indices],
        stable_ids[eligible_indices],
        source_indices=eligible_indices.astype(np.int64, copy=False),
    )
    tested_edges = 0
    rejected_edges = 0
    maximum_pool_size = 0
    visible_margins: list[int] = []
    failing_centers: list[int] = []
    best_visible = eligible_count
    for graph_row, center_index in enumerate(center_indices):
        try:
            selection = select_stable_neighbor_row(
                index,
                points[center_index],
                stencil_size=stencil_size,
                edge_eligibility=edge_eligibility,
                numeric_policy=PHYSICAL_DISTANCE_POLICY,
            )
        except InsufficientVisibleNeighbors as exc:
            failing_centers.append(int(center_ids[graph_row]))
            best_visible = min(best_visible, exc.best_visible)
            continue
        neighbor_indices[graph_row] = selection.source_indices
        neighbor_distances[graph_row] = selection.distances
        tested_edges += selection.candidate_edges_tested
        rejected_edges += selection.candidate_edges_rejected
        maximum_pool_size = max(maximum_pool_size, selection.maximum_parent_pool_size)
        visible_margins.append(selection.visible_candidate_margin)

    if failing_centers:
        raise InsufficientVisibleNeighbors(
            center_ids=tuple(failing_centers),
            requested=stencil_size,
            eligible_count=eligible_count,
            best_visible=best_visible,
        )

    neighbor_ids = stable_ids[neighbor_indices].copy()
    visibility_rule = (
        "none" if edge_eligibility is None else str(getattr(edge_eligibility, "rule_id", "custom"))
    )
    return NeighborGraph(
        center_ids=center_ids,
        neighbor_ids=neighbor_ids,
        neighbor_indices=neighbor_indices,
        distances=neighbor_distances,
        graph_sha256=_graph_sha256(center_ids, neighbor_ids),
        diagnostics={
            "visibility_rule": visibility_rule,
            "candidate_edges_tested": tested_edges,
            "candidate_edges_rejected": rejected_edges,
            "maximum_candidate_pool_size": maximum_pool_size,
            "minimum_visible_candidate_margin": min(visible_margins),
        },
    )
