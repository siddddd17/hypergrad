import numpy as np
import pytest

from hypergrad import Tensor

torch = pytest.importorskip("torch")


def test_matmul_matches_pytorch():

    rng = np.random.default_rng(42)

    a_data = rng.standard_normal((3, 4))
    b_data = rng.standard_normal((4, 5))

    # Hypergrad
    a = Tensor(a_data)
    b = Tensor(b_data)

    product = a @ b
    loss = (product * product).sum()

    loss.backward()

    # PyTorch
    torch_a = torch.tensor(
        a_data,
        dtype=torch.float64,
        requires_grad=True,
    )

    torch_b = torch.tensor(
        b_data,
        dtype=torch.float64,
        requires_grad=True,
    )

    torch_product = torch_a @ torch_b
    torch_loss = (torch_product * torch_product).sum()

    torch_loss.backward()

    np.testing.assert_allclose(
        product.data,
        torch_product.detach().numpy(),
        atol=1e-10,
        rtol=1e-10,
    )

    np.testing.assert_allclose(
        a.grad,
        torch_a.grad.numpy(),
        atol=1e-9,
        rtol=1e-9,
    )

    np.testing.assert_allclose(
        b.grad,
        torch_b.grad.numpy(),
        atol=1e-9,
        rtol=1e-9,
    )


def test_broadcasting_matches_pytorch():

    x_data = np.array(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ]
    )

    bias_data = np.array([0.5, 1.5, 2.5])

    # Hypergrad
    x = Tensor(x_data)
    bias = Tensor(bias_data)

    loss = (x * bias + bias).sum()
    loss.backward()

    # PyTorch
    torch_x = torch.tensor(
        x_data,
        dtype=torch.float64,
        requires_grad=True,
    )

    torch_bias = torch.tensor(
        bias_data,
        dtype=torch.float64,
        requires_grad=True,
    )

    torch_loss = (torch_x * torch_bias + torch_bias).sum()
    torch_loss.backward()

    np.testing.assert_allclose(
        x.grad,
        torch_x.grad.numpy(),
    )

    np.testing.assert_allclose(
        bias.grad,
        torch_bias.grad.numpy(),
    )
