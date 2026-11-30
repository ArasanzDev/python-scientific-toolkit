import numpy as np
import pytest

from scientific_toolkit.vectors import (
    cross_product,
    dot_product,
    vector_add,
    vector_magnitude,
    vector_normalize,
    vector_subtract,
)


def test_vector_add():
    result = vector_add([1, 2, 3], [4, 5, 6])

    np.testing.assert_allclose(result, np.array([5, 7, 9]))


def test_vector_subtract():
    result = vector_subtract([4, 5, 6], [1, 2, 3])

    np.testing.assert_allclose(result, np.array([3, 3, 3]))


def test_vector_magnitud():
    result = vector_magnitude([3, 4, 0])

    np.testing.assert_allclose(result, 5.0)


def test_vector_normalize():
    result = vector_normalize([3, 4, 0])

    np.testing.assert_allclose(result, np.array([0.6, 0.8, 0.0]))
    assert np.linalg.norm(result) == pytest.approx(1.0)


def test_dot_product():
    result = dot_product([1, 2, 3], [4, 5, 6])

    assert result == pytest.approx(32.0)


def test_cross_product():
    result = cross_product([1, 0, 0], [0, 1, 0])

    np.testing.assert_allclose(result, np.array([0, 0, 1]))


def test_cross_product_is_perpendicular():
    a = np.array([1, 2, 3])
    b = np.array([4, 5, 6])
    cross = cross_product(a, b)

    assert np.dot(cross, a) == pytest.approx(0.0)
    assert np.dot(cross, b) == pytest.approx(0.0)


def test_vector_add_accepts_numpy_arrays():
    result = vector_add(np.array([1, 2, 3]), np.array([4, 5, 6]))

    np.testing.assert_allclose(result, np.array([5, 7, 9]))


def test_vector_add_rejects_different_dimensions():
    with pytest.raises(ValueError):
        vector_add([1, 2], [3, 4, 5])


def test_dot_product_rejects_different_dimensions():
    with pytest.raises(ValueError):
        dot_product([1, 2], [3, 4, 5])


def test_cross_product_rejects_non_3d_vectors():
    with pytest.raises(ValueError):
        cross_product([1, 2], [3, 4])


def test_normalize_rejects_zero_vector():
    with pytest.raises(ValueError):
        vector_normalize([0, 0, 0])


@pytest.mark.parametrize(
    "invalid_vector",
    [
        [],
        [[1, 2], [3, 4]],
    ],
)
def test_vector_add_rejects_invalid_vectors(invalid_vector):
    with pytest.raises(ValueError):
        vector_magnitude(invalid_vector)


def test_vector_add_does_not_modify_inputs():
    a = np.array([1, 2, 3])
    b = np.array([4, 5, 6])
    a_copy = a.copy()
    b_copy = b.copy()

    vector_add(a, b)

    np.testing.assert_array_equal(a, a_copy)
    np.testing.assert_array_equal(b, b_copy)


def test_vector_add_is_commutative():
    a = np.array([1, 2, 3])
    b = np.array([4, 5, 6])

    result1 = vector_add(a, b)
    result2 = vector_add(b, a)

    np.testing.assert_allclose(result1, result2)


def test_cross_product_is_anti_commutative():
    a = np.array([1, 0, 0])
    b = np.array([0, 1, 0])

    result1 = cross_product(a, b)
    result2 = cross_product(b, a)

    np.testing.assert_allclose(result1, -result2)


def test_dot_product_with_itself_returns_magnitude_squared():
    a = np.array([3, 4, 0])
    result = dot_product(a, a)

    expected = vector_magnitude(a) ** 2
    assert result == pytest.approx(expected)


def test_vector_normalize_returns_unit_vector():
    a = np.array([3, 4, 0])
    normalized = vector_normalize(a)

    magnitude = vector_magnitude(normalized)
    assert magnitude == pytest.approx(1.0)
