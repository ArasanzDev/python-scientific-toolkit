from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

FloatVector = NDArray[np.float64]


def _as_vector(values: Sequence[float] | NDArray) -> FloatVector:
    """Convert input into a one-dimensional float vector."""
    try:
        vector = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise ValueError(f"Cannot convert input to a float vector: {e}")

    if vector.ndim != 1:
        raise ValueError(f"Input must be one-dimensional, got {vector.ndim} dimensions.")

    if vector.size == 0:
        raise ValueError("Input vector must not be empty.")

    return vector


def _validate_same_shape(a: FloatVector, b: FloatVector) -> None:
    """Validate that two vectors have the same shape."""
    if a.shape != b.shape:
        raise ValueError(f"Vectors must have the same shape, got {a.shape} and {b.shape}.")


def vector_add(a: Sequence[float] | NDArray, b: Sequence[float] | NDArray) -> FloatVector:
    """Return the element-wise sum of two vectors."""
    vector_a = _as_vector(a)
    vector_b = _as_vector(b)

    _validate_same_shape(vector_a, vector_b)

    return vector_a + vector_b


def vector_subtract(a: Sequence[float] | NDArray, b: Sequence[float] | NDArray) -> FloatVector:
    """Return the element-wise difference of two vectors."""
    vector_a = _as_vector(a)
    vector_b = _as_vector(b)

    _validate_same_shape(vector_a, vector_b)

    return vector_a - vector_b


def vector_magnitude(a: Sequence[float] | NDArray) -> float:
    """Return the magnitude (Euclidean norm) of a vector."""
    vector_a = _as_vector(a)

    return np.linalg.norm(vector_a)


def vector_normalize(a: Sequence[float] | NDArray) -> FloatVector:
    """Return the normalized (unit) vector."""
    vector_a = _as_vector(a)
    magnitude = vector_magnitude(vector_a)

    if magnitude == 0:
        raise ValueError("Cannot normalize a zero vector.")

    return vector_a / magnitude


def dot_product(a: Sequence[float] | NDArray, b: Sequence[float] | NDArray) -> float:
    """Return the dot product of two vectors."""
    vector_a = _as_vector(a)
    vector_b = _as_vector(b)

    _validate_same_shape(vector_a, vector_b)

    return float(np.dot(vector_a, vector_b))


def cross_product(a: Sequence[float] | NDArray, b: Sequence[float] | NDArray) -> FloatVector:
    """Return the cross product of two 3D vectors."""
    vector_a = _as_vector(a)
    vector_b = _as_vector(b)

    _validate_same_shape(vector_a, vector_b)

    if vector_a.size != 3:
        raise ValueError(f"Cross product is only defined for 3D vectors, got size {vector_a.size}.")

    return np.cross(vector_a, vector_b)
