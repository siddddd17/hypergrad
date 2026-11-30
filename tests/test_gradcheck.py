import numpy as np

from hypergrad import Tensor
from tests.utils.gradcheck import numerical_gradients


def test_numerical_gradient_quadratic():

    x = Tensor([1.0, 2.0, 3.0])

    def fn(x):
        return (x * x).sum()

    numerical = numerical_gradients(fn, x)

    expected = 2 * x.data

    np.testing.assert_allclose(
        numerical,
        expected,
        atol=1e-5,
        rtol=1e-5,
    )
