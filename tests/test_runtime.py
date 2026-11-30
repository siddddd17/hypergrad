import numpy as np
import pytest

import hypergrad.runtime as runtime
from hypergrad import Tensor


def test_numpy_is_default_backend():

    assert runtime.get_backend_name() == "numpy"

    assert "numpy" in runtime.available_backends()


def test_numpy_backend_matches_reference():

    rng = np.random.default_rng(42)

    a = rng.standard_normal((4, 5))
    b = rng.standard_normal((5, 3))

    result = runtime.matmul(a, b)

    expected = np.matmul(a, b)

    np.testing.assert_allclose(result, expected)


def test_backend_context_restores_previous_backend():

    assert runtime.get_backend_name() == "numpy"

    with runtime.use_backend("numpy"):
        assert runtime.get_backend_name() == "numpy"

    assert runtime.get_backend_name() == "numpy"


def test_unknown_backend_raises_error():

    with pytest.raises(ValueError):
        with runtime.use_backend("unknown"):
            pass


def test_register_backend(monkeypatch):

    class TestBackend:
        def supports(self, left, right):
            return True

        def matmul(self, left, right):
            return np.matmul(left, right)

    # Isolate registry mutations to this test.
    monkeypatch.setattr(
        runtime,
        "_BACKENDS",
        dict(runtime._BACKENDS),
    )

    backend = TestBackend()

    runtime.register_backend("test", backend)

    assert "test" in runtime.available_backends()

    with pytest.raises(ValueError):
        runtime.register_backend("test", backend)


def test_tensor_uses_selected_backend(monkeypatch):

    class RecordingBackend:
        def __init__(self):
            self.calls = 0

        def supports(self, left, right):
            return True

        def matmul(self, left, right):
            self.calls += 1
            return np.matmul(left, right)

    monkeypatch.setattr(
        runtime,
        "_BACKENDS",
        dict(runtime._BACKENDS),
    )

    backend = RecordingBackend()

    runtime.register_backend("recording", backend)

    with runtime.use_backend("recording"):
        a = Tensor([[1.0, 2.0], [3.0, 4.0]])
        b = Tensor([[5.0, 6.0], [7.0, 8.0]])

        loss = (a @ b).sum()

        loss.backward()

    # One forward GEMM and two backward GEMMs.
    assert backend.calls == 3


def test_unsupported_backend_operation_falls_back_to_numpy(
    monkeypatch,
):

    class LimitedBackend:
        def __init__(self):
            self.calls = 0

        def supports(self, left, right):
            return left.ndim == 2 and right.ndim == 2

        def matmul(self, left, right):
            self.calls += 1
            return np.matmul(left, right)

    monkeypatch.setattr(
        runtime,
        "_BACKENDS",
        dict(runtime._BACKENDS),
    )

    backend = LimitedBackend()

    runtime.register_backend("limited", backend)

    a_data = np.ones((2, 3, 4))
    b_data = np.ones((4, 5))

    with runtime.use_backend("limited"):
        result = runtime.matmul(a_data, b_data)

    expected = np.matmul(a_data, b_data)

    np.testing.assert_allclose(result, expected)

    assert backend.calls == 0
