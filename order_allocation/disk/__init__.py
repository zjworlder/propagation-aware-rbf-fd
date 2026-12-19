"""Unit-disk inputs and RBF-FD assembly."""

from . import bindings, case, numerics, operators
from .case import disk_cloud, disk_query_set
from .fields import evaluate as evaluate_shifted_fields


def build_physical_operators(cloud, degrees=(6, 8, 10)):
    return operators.build_physical_operators(cloud, bindings, numerics, degrees)


def build_query_operator(cloud, order, *, degree=None, high_count=None):
    return operators.build_query_operator(
        cloud, case, bindings, numerics, order, degree=degree, high_count=high_count
    )


__all__ = [
    "bindings",
    "case",
    "numerics",
    "operators",
    "disk_cloud",
    "disk_query_set",
    "evaluate_shifted_fields",
    "build_physical_operators",
    "build_query_operator",
]
