import operator

import numpy as np
import pytest

from hypergrad import Tensor
from tests.utils.gradcheck import numerical_gradients

BROADCAST_CASES = [
    (
        np.array(
            [
                [1.2, 2.1, 3.4],
                [2.3, 1.5, 4.1],
            ]
        ),
        np.array([1.1, 0.8, 2.0]),
    ),
    (
        np.array(
            [
                [[1.2, 2.1, 3.4]],
                [[2.3, 1.5, 4.1]],
            ]
        ),
        np.array(
            [
                [[1.1], [0.8], [2.0], [1.5]],
            ]
        ),
    ),
    (
        np.array(
            [
                [1.2, 2.1, 3.4],
                [2.3, 1.5, 4.1],
            ]
        ),
        np.array(1.7),
    ),
    (
        np.array([[1.2, 2.1, 3.4]]),
        np.array([[1.1], [0.8]]),
    ),
]


OPERATIONS = [
    (operator.add, np.add, "addition"),
    (operator.sub, np.subtract, "subtraction"),
    (operator.mul, np.multiply, "multiplication"),
    (operator.truediv, np.divide, "division"),
]


def assert_broadcast_gradients(fn, left_data, right_data):

    left = Tensor(left_data)
    right = Tensor(right_data)

    loss = fn(left, right).sum()
    loss.backward()

    numerical_left = numerical_gradients(
        lambda candidate: fn(
            candidate,
            Tensor(right_data),
        ).sum(),
        Tensor(left_data),
    )

    numerical_right = numerical_gradients(
        lambda candidate: fn(
            Tensor(left_data),
            candidate,
        ).sum(),
        Tensor(right_data),
    )

    np.testing.assert_allclose(
        left.grad,
        numerical_left,
        atol=1e-5,
        rtol=1e-4,
    )

    np.testing.assert_allclose(
        right.grad,
        numerical_right,
        atol=1e-5,
        rtol=1e-4,
    )


# --------------------------------------------------
# FORWARD BROADCASTING
# --------------------------------------------------


@pytest.mark.parametrize(
    ("operation", "reference", "name"),
    OPERATIONS,
    ids=[operation[2] for operation in OPERATIONS],
)
@pytest.mark.parametrize(
    ("left_data", "right_data"),
    BROADCAST_CASES,
)
def test_broadcast_forward(
    operation,
    reference,
    name,
    left_data,
    right_data,
):

    left = Tensor(left_data)
    right = Tensor(right_data)

    result = operation(left, right)

    expected = reference(left_data, right_data)

    np.testing.assert_allclose(
        result.data,
        expected,
    )


# --------------------------------------------------
# BACKWARD BROADCASTING
# --------------------------------------------------


@pytest.mark.parametrize(
    ("operation", "reference", "name"),
    OPERATIONS,
    ids=[operation[2] for operation in OPERATIONS],
)
@pytest.mark.parametrize(
    ("left_data", "right_data"),
    BROADCAST_CASES,
)
def test_broadcast_gradients(
    operation,
    reference,
    name,
    left_data,
    right_data,
):

    assert_broadcast_gradients(
        operation,
        left_data,
        right_data,
    )


# --------------------------------------------------
# GRADIENT ACCUMULATION
# --------------------------------------------------


def test_broadcast_gradient_accumulation():

    x_data = np.array(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ]
    )

    bias_data = np.array([10.0, 20.0, 30.0])

    x = Tensor(x_data)
    bias = Tensor(bias_data)

    loss = ((x + bias) + (x * bias)).sum()

    loss.backward()

    expected_x_grad = 1.0 + bias_data

    expected_bias_grad = np.sum(
        1.0 + x_data,
        axis=0,
    )

    np.testing.assert_allclose(
        x.grad,
        np.broadcast_to(expected_x_grad, x_data.shape),
    )

    np.testing.assert_allclose(
        bias.grad,
        expected_bias_grad,
    )


# --------------------------------------------------
# SCALAR BROADCASTING
# --------------------------------------------------


def test_scalar_broadcast_gradient():

    x_data = np.array(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ]
    )

    scalar = 2.0

    x = Tensor(x_data)
    bias = Tensor(scalar)

    loss = (x * bias).sum()

    loss.backward()

    assert bias.grad.shape == ()

    np.testing.assert_allclose(
        bias.grad,
        np.sum(x_data),
    )


# --------------------------------------------------
# INVALID BROADCASTING
# --------------------------------------------------


def test_incompatible_broadcast_shapes():

    x = Tensor(np.ones((2, 3)))
    y = Tensor(np.ones((4,)))

    with pytest.raises(ValueError):
        _ = x + y
