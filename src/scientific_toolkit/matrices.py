from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

type FloatMatrix = NDArray[np.float64]
type MatrixInput = Sequence[Sequence[float]] | NDArray[np.generic]
type ComplexMatrix = NDArray[np.complex128]


def _as_matrix(values: MatrixInput) -> FloatMatrix:
    """Convert input into a two-dimensional float matrix."""
    try:
        matrix = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise ValueError(f"Cannot convert input to a float matrix: {e}") from e

    if matrix.ndim != 2:
        raise ValueError(f"Input must be two-dimensional, got {matrix.ndim} dimensions.")

    if matrix.size == 0:
        raise ValueError("Input matrix must not be empty.")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Input matrix contains non-finite values.")

    return matrix


def _validate_same_shape(A: FloatMatrix, B: FloatMatrix) -> None:
    """Ensure that two matrices have the same shape."""
    if A.shape != B.shape:
        raise ValueError(f"Matrices must have the same shape, got {A.shape} and {B.shape}.")


def _validate_square(matrix: FloatMatrix) -> None:
    """Ensure that a matrix is square."""
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Matrix must be square, got shape {matrix.shape}.")


def matrix_add(A: MatrixInput, B: MatrixInput) -> FloatMatrix:
    """Return the element-wise sum of two matrices."""
    matrix_A = _as_matrix(A)
    matrix_B = _as_matrix(B)

    _validate_same_shape(matrix_A, matrix_B)

    return matrix_A + matrix_B


def matrix_subtract(A: MatrixInput, B: MatrixInput) -> FloatMatrix:
    """Return the element-wise difference of two matrices."""
    matrix_A = _as_matrix(A)
    matrix_B = _as_matrix(B)

    _validate_same_shape(matrix_A, matrix_B)

    return matrix_A - matrix_B


def matrix_multiply(A: MatrixInput, B: MatrixInput) -> FloatMatrix:
    """Return the matrix product of two matrices."""
    matrix_A = _as_matrix(A)
    matrix_B = _as_matrix(B)

    if matrix_A.shape[1] != matrix_B.shape[0]:
        raise ValueError(
            f"Incompatible dimensions for multiplication: {matrix_A.shape} and {matrix_B.shape}."
        )

    return matrix_A @ matrix_B


def matrix_transpose(A: MatrixInput) -> FloatMatrix:
    """Return the transpose of a matrix."""
    values = _as_matrix(A)

    return values.T.copy()


def determinant(A: MatrixInput) -> float:
    """Return the determinant of a square matrix."""
    values = _as_matrix(A)
    _validate_square(values)

    return float(np.linalg.det(values))


def matrix_inverse(A: MatrixInput) -> FloatMatrix:
    """Return the inverse of a square matrix."""
    values = _as_matrix(A)
    _validate_square(values)

    try:
        return np.linalg.inv(values)
    except np.linalg.LinAlgError as error:
        raise ValueError("Matrix is singular and cannot be inverted.") from error


def eigendecomposition(A: MatrixInput) -> tuple[ComplexMatrix, ComplexMatrix]:
    """Return the eigenvalues and eigenvectors of a square matrix.

    Returns:
        A tuple containing:
        - Eigenvalues as a 1D array.
        - Eigenvectors as a 2D array where each column is an eigenvector.
    """
    values = _as_matrix(A)
    _validate_square(values)

    eigenvalues, eigenvectors = np.linalg.eig(values)

    return (eigenvalues.astype(np.complex128), eigenvectors.astype(np.complex128))
