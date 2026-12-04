import numpy as np
import pytest

from hypergrad import Tensor
from hypergrad.runtime import use_backend


@pytest.mark.parametrize(
    "backend",
    ["numpy", "cpp"],
)
def test_backend_matmul_consistency(backend):

    rng = np.random.default_rng(42)

    a_data = rng.standard_normal((7, 13))
    b_data = rng.standard_normal((13, 9))
    upstream = rng.standard_normal((7, 9))

    with use_backend(backend):
        a = Tensor(a_data)
        b = Tensor(b_data)

        output = a @ b

        output.backward(upstream)

    np.testing.assert_allclose(
        output.data,
        a_data @ b_data,
        rtol=1e-10,
        atol=1e-10,
    )

    np.testing.assert_allclose(
        a.grad,
        upstream @ b_data.T,
        rtol=1e-10,
        atol=1e-10,
    )

    np.testing.assert_allclose(
        b.grad,
        a_data.T @ upstream,
        rtol=1e-10,
        atol=1e-10,
    )


def test_cpp_backend_batched_fallback():

    rng = np.random.default_rng(42)

    a_data = rng.standard_normal((2, 3, 4))
    b_data = rng.standard_normal((4, 5))

    upstream = rng.standard_normal((2, 3, 5))

    results = {}

    for backend in ["numpy", "cpp"]:
        with use_backend(backend):
            a = Tensor(a_data)
            b = Tensor(b_data)

            output = a @ b

            output.backward(upstream)

            results[backend] = (
                output.data.copy(),
                a.grad.copy(),
                b.grad.copy(),
            )

    for numpy_result, cpp_result in zip(
        results["numpy"],
        results["cpp"],
    ):
        np.testing.assert_allclose(
            numpy_result,
            cpp_result,
        )
