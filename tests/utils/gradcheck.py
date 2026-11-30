import numpy as np

from hypergrad import Tensor


def numerical_gradient(
    fn,
    tensor: Tensor,
    index,
    eps: float = 1e-5,
) -> float:
    """
    Calculate the numerical gradient of a single tensor element
    using central finite differences.

    Parameters:

    fn:     Function accepting a Tensor and returning a scalar loss.
    tensor: Input tensor whose gradient is being approximated.
    index:  Index of the tensor element to perturb.
    eps:    Finite difference perturbation.

    Returns
    (float) Numerical approximation of the gradient.
    """

    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")

    tensor_plus = Tensor(tensor.data.copy())
    tensor_minus = Tensor(tensor.data.copy())

    tensor_plus.data[index] += eps
    tensor_minus.data[index] -= eps

    loss_plus = fn(tensor_plus)
    loss_minus = fn(tensor_minus)

    loss_plus = (
        loss_plus.data if isinstance(loss_plus, Tensor) else np.asarray(loss_plus)
    )

    loss_minus = (
        loss_minus.data if isinstance(loss_minus, Tensor) else np.asarray(loss_minus)
    )

    if np.asarray(loss_plus).size != 1:
        raise ValueError("fn must return a scalar loss")

    if np.asarray(loss_minus).size != 1:
        raise ValueError("fn must return a scalar loss")

    loss_plus = float(np.asarray(loss_plus).item())
    loss_minus = float(np.asarray(loss_minus).item())

    if not np.isfinite(loss_plus) or not np.isfinite(loss_minus):
        raise FloatingPointError("Non-finite loss encountered during gradcheck")

    return (loss_plus - loss_minus) / (2 * eps)


def numerical_gradients(
    fn,
    tensor: Tensor,
    eps: float = 1e-5,
) -> np.ndarray:
    """
    Calculate numerical gradients for every element of a Tensor.

    Uses central finite differences.
    """

    gradients = np.zeros_like(tensor.data, dtype=np.float64)

    for index in np.ndindex(tensor.data.shape):
        gradients[index] = numerical_gradient(
            fn=fn,
            tensor=tensor,
            index=index,
            eps=eps,
        )

    return gradients
