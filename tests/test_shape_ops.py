import numpy as np
import pytest

from hypergrad import Tensor
from tests.utils.gradcheck import numerical_gradients

# --------------------------------------------------
# TRANSPOSE FORWARD
# --------------------------------------------------


@pytest.mark.parametrize(
    "permutation",
    [
        None,
        (1, 0, 2),
        (2, 0, 1),
        (2, 0, 3, 1),
    ],
)
def test_transpose_forward(permutation):

    shape = (2, 3, 4, 5) if permutation and len(permutation) == 4 else (2, 3, 4)

    data = np.arange(np.prod(shape)).reshape(shape)

    x = Tensor(data)

    if permutation is None:
        result = x.transpose()
        expected = np.transpose(data)
    else:
        result = x.transpose(*permutation)
        expected = np.transpose(data, axes=permutation)

    np.testing.assert_array_equal(result.data, expected)


# --------------------------------------------------
# TRANSPOSE BACKWARD
# --------------------------------------------------


@pytest.mark.parametrize(
    "permutation",
    [
        None,
        (1, 0, 2),
        (2, 0, 1),
        (2, 0, 3, 1),
    ],
)
def test_transpose_backward(permutation):

    shape = (2, 3, 4, 5) if permutation and len(permutation) == 4 else (2, 3, 4)

    data = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)

    x = Tensor(data)

    if permutation is None:
        result = x.transpose()
        actual_permutation = tuple(reversed(range(len(shape))))
    else:
        result = x.transpose(*permutation)
        actual_permutation = permutation

    upstream = np.arange(
        1,
        result.data.size + 1,
        dtype=np.float64,
    ).reshape(result.data.shape)

    result.backward(upstream)

    inverse = tuple(np.argsort(actual_permutation))

    expected = np.transpose(upstream, axes=inverse)

    np.testing.assert_allclose(x.grad, expected)


# --------------------------------------------------
# RESHAPE FORWARD
# --------------------------------------------------


@pytest.mark.parametrize(
    "target_shape",
    [
        (3, 8),
        (2, -1),
        (2, 3, 4),
        (4, 2, 3),
    ],
)
def test_reshape_forward(target_shape):

    data = np.arange(24)

    x = Tensor(data)

    result = x.reshape(*target_shape)

    expected = np.reshape(data, target_shape)

    np.testing.assert_array_equal(result.data, expected)


def test_reshape_argument_styles():

    x = Tensor(np.arange(24))

    a = x.reshape(2, 12)
    b = x.reshape((2, 12))
    c = x.reshape([2, 12])

    np.testing.assert_array_equal(a.data, b.data)
    np.testing.assert_array_equal(b.data, c.data)


# --------------------------------------------------
# RESHAPE BACKWARD
# --------------------------------------------------


def test_reshape_backward():

    x = Tensor(np.arange(24, dtype=np.float64))

    result = x.reshape(2, 3, 4)

    upstream = np.random.default_rng(42).normal(size=(2, 3, 4))

    result.backward(upstream)

    np.testing.assert_allclose(
        x.grad,
        upstream.reshape(24),
    )


# --------------------------------------------------
# COMPOSED SHAPE OPERATIONS
# --------------------------------------------------


def test_transpose_reshape_gradcheck():

    data = np.arange(24, dtype=np.float64).reshape(2, 3, 4)

    weights = np.random.default_rng(42).normal(size=(6, 4))

    def fn(candidate):
        transformed = candidate.transpose(1, 0, 2).reshape(6, 4)
        return (transformed * Tensor(weights)).sum()

    x = Tensor(data)

    fn(x).backward()

    numerical = numerical_gradients(fn, Tensor(data))

    np.testing.assert_allclose(
        x.grad,
        numerical,
        atol=1e-5,
        rtol=1e-4,
    )


# --------------------------------------------------
# INVALID SHAPES
# --------------------------------------------------


@pytest.mark.parametrize(
    ("shape", "exception"),
    [
        ((5, 5), ValueError),
        ((-1, -1), ValueError),
        ((-2, 6), ValueError),
        ((2.5, 5), TypeError),
    ],
)
def test_invalid_reshape(shape, exception):

    x = Tensor(np.arange(24))

    with pytest.raises(exception):
        x.reshape(*shape)


@pytest.mark.parametrize(
    "permutation",
    [
        (0, 0, 2),
        (0, 1, 3),
        (0, 1),
    ],
)
def test_invalid_transpose(permutation):

    x = Tensor(np.zeros((2, 3, 4)))

    with pytest.raises(ValueError):
        x.transpose(*permutation)
