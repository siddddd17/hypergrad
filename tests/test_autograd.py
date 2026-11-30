import numpy as np
import pytest

from hypergrad import Tensor
from tests.utils.gradcheck import numerical_gradients


def test_deep_computational_graph():

    values = np.array([0.5, 1.0, 1.5])

    def fn(x):
        return (2 * (x * x).exp() + x).sum()

    x = Tensor(values)

    loss = fn(x)
    loss.backward()

    expected = 4 * values * np.exp(values**2) + 1

    numerical = numerical_gradients(
        fn,
        Tensor(values),
    )

    np.testing.assert_allclose(x.grad, expected)
    np.testing.assert_allclose(
        x.grad,
        numerical,
        atol=1e-5,
        rtol=1e-4,
    )


def test_shared_intermediate_gradient_accumulation():

    values = np.array([1.1, 1.5, 2.0])

    x = Tensor(values)

    h = x * x

    loss = (h * 2 + (h + 3) + (h * h)).sum()

    loss.backward()

    expected = 6 * values + 4 * values**3

    np.testing.assert_allclose(
        x.grad,
        expected,
        atol=1e-10,
        rtol=1e-10,
    )


def test_non_uniform_upstream_gradient():

    values = np.array(
        [
            [1.0, 2.0],
            [3.0, 4.0],
        ]
    )

    upstream = np.array(
        [
            [0.2, 0.5],
            [1.0, 2.0],
        ]
    )

    x = Tensor(values)

    output = x * x + 3 * x

    output.backward(upstream)

    expected = upstream * (2 * values + 3)

    np.testing.assert_allclose(
        x.grad,
        expected,
    )


def test_independent_graphs():

    x = Tensor(3.0)
    y = Tensor(4.0)

    loss_x = x * x
    loss_y = y * y

    loss_x.backward()
    loss_y.backward()

    assert np.allclose(x.grad, 6.0)
    assert np.allclose(y.grad, 8.0)


def test_backward_requires_gradient_for_non_scalar():

    x = Tensor([1.0, 2.0, 3.0])

    output = x * x

    with pytest.raises(RuntimeError):
        output.backward()


def test_backward_rejects_incompatible_gradient_shape():

    x = Tensor([1.0, 2.0, 3.0])

    output = x * x

    with pytest.raises(RuntimeError):
        output.backward(np.ones((2, 2)))


def test_backward_preserves_float64_precision():

    x = Tensor([1.0, 2.0, 3.0])

    upstream = np.array(
        [0.123456789123, 0.987654321987, 0.456789123456],
        dtype=np.float64,
    )

    output = x * x

    output.backward(upstream)

    assert output.grad.dtype == np.float64

    np.testing.assert_array_equal(
        output.grad,
        upstream,
    )
