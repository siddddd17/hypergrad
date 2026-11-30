import numpy as np
import pytest

from hypergrad import Tensor
from tests.utils.gradcheck import numerical_gradients

MATMUL_CASES = [
    pytest.param((3, 3), (3, 3), id="square"),
    pytest.param((2, 3), (3, 4), id="rectangular"),
    pytest.param((4, 7), (7, 2), id="irregular-dimensions"),
    pytest.param((2, 3, 4), (2, 4, 5), id="batched"),
    pytest.param((2, 3, 4), (4, 5), id="batched-left"),
    pytest.param((3, 4), (2, 4, 5), id="batched-right"),
    pytest.param((2, 1, 3, 4), (1, 5, 4, 2), id="multidimensional-broadcast"),
]


# --------------------------------------------------
# FORWARD CORRECTNESS
# --------------------------------------------------


@pytest.mark.parametrize(
    "a_shape,b_shape",
    MATMUL_CASES,
)
def test_matmul_forward(a_shape, b_shape):

    rng = np.random.default_rng(42)

    a_data = rng.standard_normal(a_shape)
    b_data = rng.standard_normal(b_shape)

    a = Tensor(a_data)
    b = Tensor(b_data)

    result = a @ b

    expected = np.matmul(a_data, b_data)

    assert result.data.shape == expected.shape

    np.testing.assert_allclose(
        result.data,
        expected,
        atol=1e-10,
        rtol=1e-10,
    )


# --------------------------------------------------
# BACKWARD CORRECTNESS
# --------------------------------------------------


@pytest.mark.parametrize(
    "a_shape,b_shape",
    MATMUL_CASES,
)
def test_matmul_backward(a_shape, b_shape):

    rng = np.random.default_rng(42)

    a_data = rng.standard_normal(a_shape)
    b_data = rng.standard_normal(b_shape)

    output_shape = np.matmul(a_data, b_data).shape

    # Non-uniform upstream gradient
    upstream = rng.standard_normal(output_shape)

    a = Tensor(a_data)
    b = Tensor(b_data)

    result = a @ b

    result.backward(upstream)

    # Numerical gradient with respect to A
    def loss_fn_a(candidate):
        return ((candidate @ Tensor(b_data)) * Tensor(upstream)).sum()

    numerical_a = numerical_gradients(
        loss_fn_a,
        Tensor(a_data),
    )

    # Numerical gradient with respect to B
    def loss_fn_b(candidate):
        return ((Tensor(a_data) @ candidate) * Tensor(upstream)).sum()

    numerical_b = numerical_gradients(
        loss_fn_b,
        Tensor(b_data),
    )

    np.testing.assert_allclose(
        a.grad,
        numerical_a,
        atol=1e-5,
        rtol=1e-4,
    )

    np.testing.assert_allclose(
        b.grad,
        numerical_b,
        atol=1e-5,
        rtol=1e-4,
    )


# --------------------------------------------------
# NON-CONTIGUOUS INPUTS
# --------------------------------------------------


def test_matmul_non_contiguous_inputs():

    rng = np.random.default_rng(42)

    a_base = rng.standard_normal((4, 6))
    b_base = rng.standard_normal((5, 3))

    # Create non-contiguous views
    a_data = a_base[:, ::2]
    b_data = b_base.T

    assert not a_data.flags.c_contiguous
    assert not b_data.flags.c_contiguous

    a = Tensor(a_data)
    b = Tensor(b_data)

    result = a @ b

    expected = np.matmul(a_data, b_data)

    np.testing.assert_allclose(
        result.data,
        expected,
    )

    result.sum().backward()

    assert a.grad.shape == a_data.shape
    assert b.grad.shape == b_data.shape


# --------------------------------------------------
# GRADIENT ACCUMULATION
# --------------------------------------------------


def test_matmul_gradient_accumulation():

    rng = np.random.default_rng(42)

    a_data = rng.standard_normal((3, 4))
    b_data = rng.standard_normal((4, 2))
    c_data = rng.standard_normal((4, 2))

    a = Tensor(a_data)
    b = Tensor(b_data)
    c = Tensor(c_data)

    loss = (a @ b).sum() + (a @ c).sum()

    loss.backward()

    # Both branches contribute to A's gradient.
    expected_a = np.ones((3, 2)) @ b_data.T + np.ones((3, 2)) @ c_data.T

    expected_b = a_data.T @ np.ones((3, 2))
    expected_c = a_data.T @ np.ones((3, 2))

    np.testing.assert_allclose(a.grad, expected_a)
    np.testing.assert_allclose(b.grad, expected_b)
    np.testing.assert_allclose(c.grad, expected_c)


# --------------------------------------------------
# INVALID DIMENSIONS
# --------------------------------------------------


def test_matmul_incompatible_dimensions():

    a = Tensor(np.ones((2, 3)))
    b = Tensor(np.ones((4, 5)))

    with pytest.raises(ValueError):
        _ = a @ b


def test_matmul_incompatible_upstream_gradient():

    a = Tensor(np.ones((2, 3)))
    b = Tensor(np.ones((3, 4)))

    result = a @ b

    with pytest.raises(RuntimeError):
        result.backward(np.ones((2, 2)))
