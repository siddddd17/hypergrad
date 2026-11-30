import numpy as np

from hypergrad import Tensor


def test_tensor_creation():
    x = Tensor([[1, 2], [3, 4]])

    assert x.data.shape == (2, 2)
    assert x.data.dtype == np.float64


def test_elementwise_addition():
    x = Tensor([1.0, 2.0, 3.0])
    y = Tensor([4.0, 5.0, 6.0])

    z = x + y

    assert np.allclose(z.data, [5.0, 7.0, 9.0])


def test_matrix_multiplication():
    A = Tensor([[1.0, 2.0], [3.0, 4.0]])
    B = Tensor([[5.0, 6.0], [7.0, 8.0]])

    C = A @ B

    expected = np.array([[19.0, 22.0], [43.0, 50.0]])

    assert np.allclose(C.data, expected)


def test_matrix_multiplication_backward():
    A = Tensor([[1.0, 2.0], [3.0, 4.0]])
    B = Tensor([[5.0, 6.0], [7.0, 8.0]])

    loss = (A @ B).sum()

    loss.backward()

    expected_A_grad = np.array([[11.0, 15.0], [11.0, 15.0]])

    expected_B_grad = np.array([[4.0, 4.0], [6.0, 6.0]])

    assert np.allclose(A.grad, expected_A_grad)
    assert np.allclose(B.grad, expected_B_grad)


def test_broadcasting_backward():
    x = Tensor(np.ones((2, 3)))
    bias = Tensor([10.0, 20.0, 30.0])

    loss = (x + bias).sum()

    loss.backward()

    assert np.allclose(x.grad, np.ones((2, 3)))
    assert np.allclose(bias.grad, [2.0, 2.0, 2.0])
