import operator

import numpy as np
import pytest

from hypergrad import Tensor
from tests.utils.gradcheck import numerical_gradients

BINARY_OPERATIONS = [
    (operator.add, np.add, "addition"),
    (operator.sub, np.subtract, "subtraction"),
    (operator.mul, np.multiply, "multiplication"),
    (operator.truediv, np.divide, "division"),
    (operator.pow, np.power, "power"),
]


def assert_unary_gradients(fn, values):
    """Compare analytical and numerical gradients."""

    x = Tensor(values)

    loss = fn(x).sum()
    loss.backward()

    numerical = numerical_gradients(
        fn=lambda candidate: fn(candidate).sum(),
        tensor=Tensor(values),
    )

    np.testing.assert_allclose(
        x.grad,
        numerical,
        atol=1e-5,
        rtol=1e-4,
    )


def assert_binary_gradients(fn, left_values, right_values):
    """Validate gradients with respect to both operands."""

    left = Tensor(left_values)
    right = Tensor(right_values)

    loss = fn(left, right).sum()
    loss.backward()

    numerical_left = numerical_gradients(
        fn=lambda candidate: fn(
            candidate,
            Tensor(right_values),
        ).sum(),
        tensor=Tensor(left_values),
    )

    numerical_right = numerical_gradients(
        fn=lambda candidate: fn(
            Tensor(left_values),
            candidate,
        ).sum(),
        tensor=Tensor(right_values),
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
# BINARY OPERATIONS
# --------------------------------------------------


@pytest.mark.parametrize(
    ("operation", "reference", "name"),
    BINARY_OPERATIONS,
    ids=[case[2] for case in BINARY_OPERATIONS],
)
def test_binary_forward(operation, reference, name):

    left = np.array([0.8, 1.4, 2.2])
    right = np.array([1.2, 0.7, 1.6])

    result = operation(
        Tensor(left),
        Tensor(right),
    )

    expected = reference(left, right)

    np.testing.assert_allclose(
        result.data,
        expected,
    )


@pytest.mark.parametrize(
    ("operation", "reference", "name"),
    BINARY_OPERATIONS,
    ids=[case[2] for case in BINARY_OPERATIONS],
)
def test_binary_gradients(operation, reference, name):

    left = np.array([0.8, 1.4, 2.2])
    right = np.array([1.2, 0.7, 1.6])

    assert_binary_gradients(
        operation,
        left,
        right,
    )


# --------------------------------------------------
# UNARY OPERATIONS
# --------------------------------------------------

UNARY_OPERATIONS = [
    (lambda x: x.exp(), np.exp, "exp"),
    (lambda x: x.log(), np.log, "log"),
    (lambda x: x.tanh(), np.tanh, "tanh"),
    (lambda x: x.sigmoid(), lambda x: 1 / (1 + np.exp(-x)), "sigmoid"),
    (lambda x: x.relu(), lambda x: np.maximum(0, x), "relu"),
]


@pytest.mark.parametrize(
    ("operation", "reference", "name"),
    UNARY_OPERATIONS,
    ids=[case[2] for case in UNARY_OPERATIONS],
)
def test_unary_forward(operation, reference, name):

    values = np.array([-1.5, -0.5, 0.5, 1.5])

    if name == "log":
        values = np.array([0.5, 1.0, 2.0, 3.0])

    result = operation(Tensor(values))

    expected = reference(values)

    np.testing.assert_allclose(
        result.data,
        expected,
    )


@pytest.mark.parametrize(
    ("operation", "reference", "name"),
    UNARY_OPERATIONS,
    ids=[case[2] for case in UNARY_OPERATIONS],
)
def test_unary_gradients(operation, reference, name):

    values = np.array([-1.5, -0.5, 0.5, 1.5])

    if name == "log":
        values = np.array([0.5, 1.0, 2.0, 3.0])

    assert_unary_gradients(
        operation,
        values,
    )


# --------------------------------------------------
# SCALAR POWER
# --------------------------------------------------


def test_scalar_power_forward():

    values = np.array([1.5, 2.0, 3.0])

    result = Tensor(values) ** 2.5

    np.testing.assert_allclose(
        result.data,
        np.power(values, 2.5),
    )


def test_scalar_power_gradients():

    assert_unary_gradients(
        lambda x: x**2.5,
        np.array([1.5, 2.0, 3.0]),
    )


# --------------------------------------------------
# REFLECTED SCALAR OPERATIONS
# --------------------------------------------------


def test_reflected_scalar_operations():

    x = Tensor([2.0, 4.0, 5.0])

    np.testing.assert_allclose(
        (10.0 - x).data,
        10.0 - x.data,
    )

    np.testing.assert_allclose(
        (10.0 / x).data,
        10.0 / x.data,
    )

    np.testing.assert_allclose(
        (10.0 + x).data,
        10.0 + x.data,
    )

    np.testing.assert_allclose(
        (10.0 * x).data,
        10.0 * x.data,
    )
