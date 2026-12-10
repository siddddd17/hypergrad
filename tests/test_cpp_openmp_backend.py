import numpy as np
import pytest

from hypergrad import Tensor
from hypergrad.backends.cpp_openmp_backend import CppOpenMPBackend
from hypergrad.runtime import available_backends, use_backend


def test_openmp_backend_registered():
    assert "cpp_openmp" in available_backends()


@pytest.mark.parametrize(
    ("block_size", "num_threads"),
    [
        (16, 1),
        (32, 2),
        (64, 4),
        (128, 2),
    ],
)
def test_openmp_backend_matches_numpy(block_size, num_threads):
    rng = np.random.default_rng(2026)

    a = rng.standard_normal((65, 47))
    b = rng.standard_normal((47, 83))

    backend = CppOpenMPBackend(
        block_size=block_size,
        num_threads=num_threads,
    )

    actual = backend.matmul(a, b)
    expected = np.matmul(a, b)

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-9,
        atol=1e-9,
    )


def test_openmp_backend_handles_noncontiguous_inputs():
    rng = np.random.default_rng(2026)

    a = rng.standard_normal((30, 20)).T
    b = rng.standard_normal((30, 25))

    assert not a.flags.c_contiguous

    backend = CppOpenMPBackend(block_size=32, num_threads=2)

    actual = backend.matmul(a, b)
    expected = np.matmul(a, b)

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-9,
        atol=1e-9,
    )


def test_openmp_backend_rejects_unsupported_dtype():
    backend = CppOpenMPBackend()

    a = np.ones((4, 4), dtype=np.float32)
    b = np.ones((4, 4), dtype=np.float32)

    with pytest.raises(TypeError):
        backend.matmul(a, b)


def test_openmp_backend_rejects_invalid_block_size():
    with pytest.raises(ValueError):
        CppOpenMPBackend(block_size=0)

    with pytest.raises(ValueError):
        CppOpenMPBackend(block_size=-1)


def test_openmp_backend_rejects_invalid_thread_count():
    with pytest.raises(ValueError):
        CppOpenMPBackend(num_threads=0)

    with pytest.raises(ValueError):
        CppOpenMPBackend(num_threads=-1)


def test_openmp_backend_rejects_boolean_configuration():
    with pytest.raises(TypeError):
        CppOpenMPBackend(block_size=True)

    with pytest.raises(TypeError):
        CppOpenMPBackend(num_threads=True)


def test_tensor_matmul_with_openmp_backend():
    rng = np.random.default_rng(2026)

    a_data = rng.standard_normal((5, 4))
    b_data = rng.standard_normal((4, 3))

    a = Tensor(a_data)
    b = Tensor(b_data)

    with use_backend("cpp_openmp"):
        result = a @ b

    expected = np.matmul(a_data, b_data)

    np.testing.assert_allclose(
        result.data,
        expected,
        rtol=1e-9,
        atol=1e-9,
    )


def test_tensor_matmul_openmp_gradients():
    rng = np.random.default_rng(2026)

    a_data = rng.standard_normal((5, 4))
    b_data = rng.standard_normal((4, 3))

    a = Tensor(a_data)
    b = Tensor(b_data)

    with use_backend("cpp_openmp"):
        result = a @ b
        result.backward(np.ones_like(result.data))

    upstream = np.ones((5, 3))

    expected_grad_a = upstream @ b_data.T
    expected_grad_b = a_data.T @ upstream

    np.testing.assert_allclose(
        a.grad,
        expected_grad_a,
        rtol=1e-9,
        atol=1e-9,
    )

    np.testing.assert_allclose(
        b.grad,
        expected_grad_b,
        rtol=1e-9,
        atol=1e-9,
    )


def test_openmp_backend_falls_back_for_batched_matmul():
    rng = np.random.default_rng(2026)

    a_data = rng.standard_normal((3, 4, 5))
    b_data = rng.standard_normal((3, 5, 6))

    a = Tensor(a_data)
    b = Tensor(b_data)

    with use_backend("cpp_openmp"):
        result = a @ b

    expected = np.matmul(a_data, b_data)

    np.testing.assert_allclose(
        result.data,
        expected,
        rtol=1e-9,
        atol=1e-9,
    )
