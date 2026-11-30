import numpy as np
import pytest

from scientific_toolkit.matrices import (
    determinant,
    eigendecomposition,
    matrix_add,
    matrix_inverse,
    matrix_multiply,
    matrix_subtract,
    matrix_transpose,
)


def test_matrix_add():
    A = np.array([[1, 2], [3, 4]])
    B = np.array([[5, 6], [7, 8]])
    result = matrix_add(A, B)

    np.testing.assert_allclose(result, np.array([[6, 8], [10, 12]]))


def test_matrix_subtract():
    A = np.array([[5, 6], [7, 8]])
    B = np.array([[1, 2], [3, 4]])
    result = matrix_subtract(A, B)

    np.testing.assert_allclose(result, np.array([[4, 4], [4, 4]]))


def test_matrix_multiply():
    A = np.array([[1, 2], [3, 4]])
    B = np.array([[5, 6], [7, 8]])
    result = matrix_multiply(A, B)

    np.testing.assert_allclose(result, np.array([[19, 22], [43, 50]]))


def test_matrix_multiply_rectangular_matrices():
    A = np.array([[1, 2, 3], [4, 5, 6]])
    B = np.array([[7, 8], [9, 10], [11, 12]])
    result = matrix_multiply(A, B)

    np.testing.assert_allclose(result, np.array([[58, 64], [139, 154]]))


def test_matrix_transpose():
    A = np.array([[1, 2], [3, 4]])

    np.testing.assert_allclose(matrix_transpose(A), np.array([[1, 3], [2, 4]]))


def test_determinant():
    A = np.array([[1, 2], [3, 4]])
    result = determinant(A)

    assert result == pytest.approx(-2.0)


def test_matrix_inverse():
    A = np.array([[4, 7], [2, 6]])
    expected_inverse = np.array([[0.6, -0.7], [-0.2, 0.4]])

    np.testing.assert_allclose(matrix_inverse(A), expected_inverse)


def test_inverse_multiply_by_original_gives_identity():
    A = np.array([[4, 7], [2, 6]])
    result = matrix_multiply(A, matrix_inverse(A))

    np.testing.assert_allclose(result, np.eye(2), rtol=1e-10, atol=1e-10)


def test_eigendecomposition():
    a = np.array([[2.0, 0.0], [0.0, 3.0]])

    eigenvalues, eigenvectors = eigendecomposition(a)

    np.testing.assert_allclose(np.sort(eigenvalues.real), np.array([2.0, 3.0]))
    np.testing.assert_allclose(a @ eigenvectors, eigenvectors @ np.diag(eigenvalues))


def test_eigendecomposition_supports_complex_eigenvalues():
    a = np.array([[0.0, -1.0], [1.0, 0.0]])

    eigenvalues, eigenvectors = eigendecomposition(a)

    np.testing.assert_allclose(np.sort_complex(eigenvalues), np.array([-1j, 1j]))
    np.testing.assert_allclose(a @ eigenvectors, eigenvectors @ np.diag(eigenvalues))


def test_matrix_add_rejects_mismatched_shapes():
    A = np.array([[1, 2], [3, 4]])
    B = np.array([[5, 6, 7], [8, 9, 10]])

    with pytest.raises(ValueError):
        matrix_add(A, B)


def test_matrix_multiply_rejects_incompatible_dimensions():
    A = np.array([[1, 2], [3, 4]])
    B = np.array([[5, 6], [7, 8], [9, 10]])

    with pytest.raises(ValueError):
        matrix_multiply(A, B)


def test_determinant_rejects_non_square_matrix():
    A = np.array([[1, 2, 3], [4, 5, 6]])

    with pytest.raises(ValueError):
        determinant(A)


def test_inverse_rejects_singular_matrix():
    A = np.array([[1, 2], [2, 4]])

    with pytest.raises(ValueError):
        matrix_inverse(A)


def test_eigendecomposition_rejects_non_square_matrix():
    with pytest.raises(ValueError):
        eigendecomposition(np.array([[1, 2, 3], [4, 5, 6]]))


@pytest.mark.parametrize("invalid_matrix", [[], [[], []], [[1, 2], [3]], [1, 2, 3]])
def test_matrix_validation_rejects_invalid_inputs(invalid_matrix):
    with pytest.raises(ValueError):
        matrix_transpose(invalid_matrix)


def test_matrix_operations_reject_non_numeric_inputs():
    A = np.array([[1, 2], [3, 4]])
    B = np.array([["a", "b"], ["c", "d"]])

    with pytest.raises(ValueError):
        matrix_add(A, B)

    with pytest.raises(ValueError):
        matrix_multiply(A, B)


def test_matrix_operations_reject_non_finite_inputs():
    A = np.array([[1, 2], [3, 4]])
    B = np.array([[np.inf, 2], [3, 4]])

    with pytest.raises(ValueError):
        matrix_add(A, B)

    with pytest.raises(ValueError):
        matrix_multiply(A, B)


def test_matrix_add_does_not_modify_inputs():
    A = np.array([[1, 2], [3, 4]])
    B = np.array([[5, 6], [7, 8]])
    A_copy = A.copy()
    B_copy = B.copy()

    matrix_add(A, B)

    np.testing.assert_array_equal(A, A_copy)
    np.testing.assert_array_equal(B, B_copy)
