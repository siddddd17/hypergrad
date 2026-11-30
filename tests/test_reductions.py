import numpy as np
import pytest

from hypergrad import Tensor
from tests.utils.gradcheck import numerical_gradients

DATA = np.arange(1, 25, dtype=np.float64).reshape(2, 3, 4)

REDUCTION_CASES = [
    (None, False),
    (0, False),
    (1, False),
    (-1, False),
    ((0, 2), False),
    (1, True),
    ((0, 2), True),
]


@pytest.mark.parametrize("axis, keepdims", REDUCTION_CASES)
def test_sum_forward(axis, keepdims):

    x = Tensor(DATA)

    result = x.sum(axis=axis, keepdims=keepdims)

    expected = np.sum(DATA, axis=axis, keepdims=keepdims)

    np.testing.assert_allclose(result.data, expected)


@pytest.mark.parametrize("axis, keepdims", REDUCTION_CASES)
def test_mean_forward(axis, keepdims):

    x = Tensor(DATA)

    result = x.mean(axis=axis, keepdims=keepdims)

    expected = np.mean(DATA, axis=axis, keepdims=keepdims)

    np.testing.assert_allclose(result.data, expected)


@pytest.mark.parametrize("axis, keepdims", REDUCTION_CASES)
def test_max_forward(axis, keepdims):

    x = Tensor(DATA)

    result = x.max(axis=axis, keepdims=keepdims)

    expected = np.max(DATA, axis=axis, keepdims=keepdims)

    np.testing.assert_allclose(result.data, expected)


# --------------------------------------------------
# REDUCTION GRADIENTS
# --------------------------------------------------


@pytest.mark.parametrize(
    ("operation", "reference"),
    [
        (lambda x, axis, keepdims: x.sum(axis, keepdims), np.sum),
        (lambda x, axis, keepdims: x.mean(axis, keepdims), np.mean),
    ],
)
@pytest.mark.parametrize("axis, keepdims", REDUCTION_CASES)
def test_reduction_gradients(operation, reference, axis, keepdims):

    x = Tensor(DATA)

    expected_output = reference(DATA, axis=axis, keepdims=keepdims)

    weights = np.arange(
        1,
        expected_output.size + 1,
        dtype=np.float64,
    ).reshape(expected_output.shape)

    def fn(candidate):
        reduced = operation(candidate, axis, keepdims)
        return (reduced * Tensor(weights)).sum()

    loss = fn(x)
    loss.backward()

    numerical = numerical_gradients(
        fn,
        Tensor(DATA),
    )

    np.testing.assert_allclose(
        x.grad,
        numerical,
        atol=1e-5,
        rtol=1e-4,
    )


# --------------------------------------------------
# MAX GRADIENTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "axis",
    [None, 0, 1, -1, (0, 2)],
)
def test_max_gradients(axis):

    x = Tensor(DATA)

    expected_output = np.max(DATA, axis=axis)

    weights = np.arange(
        1,
        expected_output.size + 1,
        dtype=np.float64,
    ).reshape(expected_output.shape)

    def fn(candidate):
        return (candidate.max(axis=axis) * Tensor(weights)).sum()

    fn(x).backward()

    numerical = numerical_gradients(
        fn,
        Tensor(DATA),
    )

    np.testing.assert_allclose(
        x.grad,
        numerical,
        atol=1e-5,
        rtol=1e-4,
    )


def test_max_gradient_tied_values():

    x = Tensor(
        [
            [3.0, 1.0, 3.0],
            [2.0, 4.0, 0.0],
        ]
    )

    y = x.max(axis=1)

    y.backward(np.array([2.0, 3.0]))

    expected = np.array(
        [
            [1.0, 0.0, 1.0],
            [0.0, 3.0, 0.0],
        ]
    )

    np.testing.assert_allclose(x.grad, expected)
