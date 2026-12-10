import numpy as np
import pytest

from hypergrad import Tensor
from hypergrad.backends.cpp_blocked_backend import CppBlockedBackend
from hypergrad.runtime import available_backends, use_backend


def test_blocked_backend_registered():
    assert "cpp_blocked" in available_backends()


@pytest.mark.parametrize("block_size", [1, 8, 32, 64, 128])
def test_blocked_backend_matches_numpy(block_size):
    rng = np.random.default_rng(2026)

    a = rng.standard_normal((35, 27))
    b = rng.standard_normal((27, 41))

    backend = CppBlockedBackend(block_size=block_size)

    actual = backend.matmul(a, b)
    expected = np.matmul(a, b)

    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)


def test_blocked_backend_handles_noncontiguous_inputs():
    rng = np.random.default_rng(2026)

    a = rng.standard_normal((20, 30)).T
    b = rng.standard_normal((20, 25))

    assert not a.flags.c_contiguous

    backend = CppBlockedBackend(block_size=32)

    actual = backend.matmul(a, b)
    expected = np.matmul(a, b)

    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)


def test_blocked_backend_rejects_unsupported_dtype():
    backend = CppBlockedBackend()

    a = np.ones((4, 4), dtype=np.float32)
    b = np.ones((4, 4), dtype=np.float32)

    with pytest.raises(TypeError):
        backend.matmul(a, b)


def test_blocked_backend_rejects_invalid_block_size():
    with pytest.raises(ValueError):
        CppBlockedBackend(block_size=0)

    with pytest.raises(ValueError):
        CppBlockedBackend(block_size=-1)


def test_tensor_matmul_with_blocked_backend():
    rng = np.random.default_rng(2026)

    a_data = rng.standard_normal((4, 3))
    b_data = rng.standard_normal((3, 5))

    a = Tensor(a_data)
    b = Tensor(b_data)

    with use_backend("cpp_blocked"):
        result = a @ b

    expected = np.matmul(a_data, b_data)

    np.testing.assert_allclose(
        result.data,
        expected,
        rtol=1e-9,
        atol=1e-9,
    )


def test_tensor_matmul_blocked_backend_gradients():
    rng = np.random.default_rng(2026)

    a_data = rng.standard_normal((3, 4))
    b_data = rng.standard_normal((4, 2))

    a = Tensor(a_data)
    b = Tensor(b_data)

    with use_backend("cpp_blocked"):
        result = a @ b
        result.backward(np.ones_like(result.data))

    expected_grad_a = np.ones((3, 2)) @ b_data.T
    expected_grad_b = a_data.T @ np.ones((3, 2))

    np.testing.assert_allclose(a.grad, expected_grad_a, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(b.grad, expected_grad_b, rtol=1e-9, atol=1e-9)
