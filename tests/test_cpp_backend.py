import numpy as np
import pytest

import hypergrad.runtime as runtime
from hypergrad import Tensor
from hypergrad.backends.cpp_backend import CppBackend

native = pytest.importorskip(
    "hypergrad.backends._native",
    reason="Native extension not compiled.",
)


# ==================================================
# BACKEND REGISTRATION
# ==================================================


def test_cpp_backend_registered():

    assert "cpp" in runtime.available_backends()

    backend = runtime.get_backend("cpp")

    assert isinstance(backend, CppBackend)


# ==================================================
# BACKEND CAPABILITY
# ==================================================


def test_cpp_backend_supports_valid_inputs():

    backend = CppBackend()

    a = np.ones((3, 4), dtype=np.float64)
    b = np.ones((4, 5), dtype=np.float64)

    assert backend.supports(a, b)


def test_cpp_backend_rejects_batched_inputs():

    backend = CppBackend()

    a = np.ones((2, 3, 4))
    b = np.ones((4, 5))

    assert not backend.supports(a, b)


def test_cpp_backend_rejects_float32():

    backend = CppBackend()

    a = np.ones((3, 4), dtype=np.float32)
    b = np.ones((4, 5), dtype=np.float32)

    assert not backend.supports(a, b)


# ==================================================
# DIRECT BACKEND EXECUTION
# ==================================================


def test_cpp_backend_matmul():

    backend = CppBackend()

    rng = np.random.default_rng(42)

    a = rng.standard_normal((7, 13))
    b = rng.standard_normal((13, 9))

    result = backend.matmul(a, b)

    expected = np.matmul(a, b)

    np.testing.assert_allclose(
        result,
        expected,
        atol=1e-10,
        rtol=1e-10,
    )


# ==================================================
# NON-CONTIGUOUS INPUT HANDLING
# ==================================================


def test_cpp_backend_handles_non_contiguous_inputs():

    backend = CppBackend()

    a_base = np.arange(
        24,
        dtype=np.float64,
    ).reshape(4, 6)

    a = a_base[:, ::2]

    b = np.ones((3, 2), dtype=np.float64)

    assert not a.flags.c_contiguous
    assert backend.supports(a, b)

    result = backend.matmul(a, b)

    expected = np.matmul(a, b)

    np.testing.assert_allclose(result, expected)


# ==================================================
# RUNTIME DISPATCH
# ==================================================


def test_cpp_runtime_matmul():

    rng = np.random.default_rng(42)

    a = rng.standard_normal((5, 7))
    b = rng.standard_normal((7, 3))

    with runtime.use_backend("cpp"):
        result = runtime.matmul(a, b)

    expected = np.matmul(a, b)

    np.testing.assert_allclose(
        result,
        expected,
        atol=1e-10,
        rtol=1e-10,
    )


# ==================================================
# NUMPY FALLBACK
# ==================================================


def test_cpp_runtime_falls_back_for_batched_matmul():

    rng = np.random.default_rng(42)

    a = rng.standard_normal((2, 3, 4))
    b = rng.standard_normal((4, 5))

    backend = runtime.get_backend("cpp")

    assert not backend.supports(a, b)

    with runtime.use_backend("cpp"):
        result = runtime.matmul(a, b)

    expected = np.matmul(a, b)

    np.testing.assert_allclose(result, expected)


# ==================================================
# TENSOR INTEGRATION
# ==================================================


def test_tensor_matmul_with_cpp_backend():

    a_data = np.array(
        [[1.0, 2.0], [3.0, 4.0]],
        dtype=np.float64,
    )

    b_data = np.array(
        [[5.0, 6.0], [7.0, 8.0]],
        dtype=np.float64,
    )

    with runtime.use_backend("cpp"):
        a = Tensor(a_data)
        b = Tensor(b_data)

        loss = (a @ b).sum()

        loss.backward()

    expected_a_grad = np.array(
        [
            [11.0, 15.0],
            [11.0, 15.0],
        ]
    )

    expected_b_grad = np.array(
        [
            [4.0, 4.0],
            [6.0, 6.0],
        ]
    )

    np.testing.assert_allclose(
        a.grad,
        expected_a_grad,
    )

    np.testing.assert_allclose(
        b.grad,
        expected_b_grad,
    )


# ==================================================
# VERIFY NATIVE EXECUTION
# ==================================================


def test_forward_and_backward_use_native_kernel(
    monkeypatch,
):

    calls = []

    original_matmul = native.matmul

    def recording_matmul(a, b):

        calls.append((a.shape, b.shape))

        return original_matmul(a, b)

    monkeypatch.setattr(
        native,
        "matmul",
        recording_matmul,
    )

    a = Tensor(np.ones((3, 3)))
    b = Tensor(np.ones((3, 3)))

    with runtime.use_backend("cpp"):
        loss = (a @ b).sum()

        loss.backward()

    # One forward GEMM, two backward GEMMs.
    assert len(calls) == 3
