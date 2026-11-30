"""
Hypergrad Tensor Engine

Numpy backed multidimensional tensors with reverse-mode
auto-diff
"""

import numbers

import numpy as np

from . import runtime


class Tensor:
    def __init__(self, data, _children=(), _op="", label=""):
        self.data = np.array(data, dtype=np.float64)
        self._prev = _children
        self.grad = None
        self._op = _op
        self.label = label
        self._backward = lambda: None

    # ===================================================
    #                ELEMENT WISE OPS
    # ===================================================

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data + other.data, (self, other), "+")

        def _backward():
            # Compute local grads
            if self.grad is None:
                self.grad = np.zeros_like(self.data)
            if other.grad is None:
                other.grad = np.zeros_like(other.data)

            # Compute VJP
            local_grad_self = 1 * out.grad
            local_grad_other = 1 * out.grad

            # unbroadcast for shape matching
            local_grad_self = Tensor.unbroadcast(local_grad_self, self.data.shape)
            local_grad_other = Tensor.unbroadcast(local_grad_other, other.data.shape)

            # accumulate grads after unbroadcasting
            self.grad += local_grad_self
            other.grad += local_grad_other

        out._backward = _backward

        return out

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data * other.data, (self, other), "*")

        def _backward():
            if self.grad is None:
                self.grad = np.zeros_like(self.data)
            if other.grad is None:
                other.grad = np.zeros_like(other.data)

            # Compute VJP
            local_grad_self = other.data * out.grad
            local_grad_other = self.data * out.grad

            # Unbroadcast
            local_grad_self = Tensor.unbroadcast(local_grad_self, self.data.shape)
            local_grad_other = Tensor.unbroadcast(local_grad_other, other.data.shape)

            # Gradient accumulation
            self.grad += local_grad_self
            other.grad += local_grad_other

        out._backward = _backward

        return out

    def exp(self):
        out = Tensor(np.exp(self.data), (self,), "exp")

        def _backward():
            if self.grad is None:
                self.grad = np.zeros_like(self.data)

            self.grad += out.grad * out.data

        out._backward = _backward
        return out

    def tanh(self):
        out = Tensor(np.tanh(self.data), (self,), "tanh")

        def _backward():
            if self.grad is None:
                self.grad = np.zeros_like(self.data)

            self.grad += out.grad * (1 - out.data**2)

        out._backward = _backward
        return out

    def sigmoid(self):
        out = Tensor(1 / (1 + np.exp(-self.data)), (self,), "sigmoid")

        def _backward():
            if self.grad is None:
                self.grad = np.zeros_like(self.data)

            self.grad += out.grad * out.data * (1 - out.data)

        out._backward = _backward
        return out

    def relu(self):
        out = Tensor(np.maximum(0, self.data), (self,), "relu")

        def _backward():
            if self.grad is None:
                self.grad = np.zeros_like(self.data)

            self.grad += out.grad * (self.data > 0)

        out._backward = _backward
        return out

    def __truediv__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)

        out = Tensor(self.data / other.data, (self, other), "/")

        def _backward():
            if self.grad is None:
                self.grad = np.zeros_like(self.data)

            if other.grad is None:
                other.grad = np.zeros_like(other.data)

            grad_self = out.grad / other.data
            grad_other = -out.grad * self.data / (other.data**2)

            grad_self = Tensor.unbroadcast(grad_self, self.data.shape)
            grad_other = Tensor.unbroadcast(grad_other, other.data.shape)

            self.grad += grad_self
            other.grad += grad_other

        out._backward = _backward

        return out

    def __sub__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        return self + (-other)

    def __neg__(self):
        return self * (-1)

    def __pow__(self, other):
        # CASE 1: Scalar exponent
        if isinstance(other, numbers.Real):
            other = float(other)

            # A negative base with a non-integer exponent
            # is not supported in this real-valued engine.
            if not other.is_integer() and np.any(self.data < 0):
                raise ValueError("Cannot raise negative bases to fractional powers")

            out = Tensor(np.power(self.data, other), (self,), label="pow")

            def _backward():
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                grad_self = out.grad * (other * np.power(self.data, other - 1))
                self.grad += grad_self

        # CASE 2: Tensor exponent
        elif isinstance(other, Tensor):
            # For real-valued tensor-to-tensor power,
            # the base must be strictly positive.
            if np.any(self.data <= 0):
                raise ValueError(
                    "Tensor exponentiation requires strictly positive bases"
                )

            out = Tensor(np.power(self.data, other.data), (self, other), label="pow")

            def _backward():
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                if other.grad is None:
                    other.grad = np.zeros_like(other.data)

                # Gradient with respect to the base
                grad_self = out.grad * (
                    other.data * np.power(self.data, other.data - 1)
                )

                grad_self = Tensor.unbroadcast(grad_self, self.data.shape)
                self.grad += grad_self

                # Gradient with respect to the exponent
                grad_other = out.grad * (out.data * np.log(self.data))
                grad_other = Tensor.unbroadcast(grad_other, other.data.shape)
                other.grad += grad_other

        else:
            raise TypeError("Exponent must be a real scalar or a HyperGrad Tensor")
        out._backward = _backward
        return out

    def log(self):

        if np.any(self.data <= 0):
            raise ValueError("Logarithm requires strictly positive inputs")

        out = Tensor(np.log(self.data), (self,), label="log")

        def _backward():
            if self.grad is None:
                self.grad = np.zeros_like(self.data)
            grad_self = out.grad * (1 / self.data)
            self.grad += grad_self

        out._backward = _backward

        return out

    def __radd__(self, other):
        return self + other

    def __rsub__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        return (-self) + other

    def __rtruediv__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        return other / self

    def __rmul__(self, other):
        return self * other

    def __repr__(self):
        return f"Tensor({self.data.tolist()}, op='{self._op}')"

    def transpose(self, *axes):
        ndim = self.data.ndim
        if len(axes) == 0:
            p = tuple(reversed(range(ndim)))
        else:
            p = axes

        if len(p) != ndim:
            raise ValueError("Incorrect number of axes")
        if sorted(p) != list(range(ndim)):
            raise ValueError("Invalid axis permutation")

        out = Tensor(np.transpose(self.data, axes=p), (self,), label="T")

        p_inverse = [0] * ndim
        for output_axis, input_axis in enumerate(p):
            p_inverse[input_axis] = output_axis

        def _backward():
            if self.grad is None:
                self.grad = np.zeros_like(self.data)
            grad_self = np.transpose(out.grad, axes=p_inverse)
            self.grad += grad_self

        out._backward = _backward
        return out

    def reshape(self, *shape):

        # normalize shape args
        # Support both:
        # x.reshape(2, 6)
        # x.reshape((2, 6))
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        shape = tuple(shape)

        if not all(isinstance(dim, (int, np.integer)) for dim in shape):
            raise TypeError("Shape dimensions must be integers")

        # -1 used to delegate dimension inference to numpy
        if sum(dim == -1 for dim in shape) > 1:
            raise ValueError("Only one inferred dimension (-1) is allowed")
        if any(dim < -1 for dim in shape):
            raise ValueError("Shape dimensions cannot be negative except -1")

        try:
            reshaped_data = np.reshape(self.data, shape)
        except ValueError as e:
            raise ValueError(
                f"Invalid reshape from {self.data.shape} to {shape}"
            ) from e

        out = Tensor(reshaped_data, (self,), label="reshape")

        def _backward():
            if self.grad is None:
                self.grad = np.zeros_like(self.data)

            grad_self = np.reshape(out.grad, self.data.shape)
            self.grad += grad_self

        out._backward = _backward

        return out

    # ===================================================
    #                REDUCTION OPS
    # ===================================================

    def mean(self, axis=None, keepdims=False):
        """
        MEAN REDUCTION ALGORITHM

        1. Identify the dimensions along which the mean is calculated.
           - If axis=None, reduce all dimensions.
           - Otherwise, normalize the specified axes.

        2. Calculate the number of elements being reduced.
           - For axis=None, use the total number of elements.
           - For specific axes, multiply the sizes of the reduction dimensions.

        3. Perform sum reduction

        4. Divide the resulting sum by the number of reduced elements.

        5. Return the resulting Tensor.

        BACKWARD PROPAGATION

        6. The division operation scales the incoming gradient by 1/n.

        7. The sum operation distributes the scaled gradient
           across the original input dimensions.

        8. Accumulate gradients through the existing backward engine.
        """

        # Identify reduction axes
        if axis is None:
            # Reduce across every dimension
            n = self.data.size
        else:
            # Convert a single integer axis into a tuple
            axes = (axis,) if isinstance(axis, int) else tuple(axis)
            # Normalize negative axes
            axes = tuple(a % self.data.ndim for a in axes)
            # Calculate the number of elements being reduced
            n = np.prod([self.data.shape[a] for a in axes])
        # sum and scale by the reduction count
        out = self.sum(axis=axis, keepdims=keepdims) / n
        return out

    def sum(self, axis=None, keepdims=False):
        """
        SUM BACKWARD ALGORITHM

        1. Retrieve the incoming gradient from the output tensor.
        2. Identify the reduction axes.
        3. If keepdims=False, reintroduce the dimensions removed
           during the forward reduction using expand_dims().
        4. Broadcast the incoming gradient to the original input shape.
        5. Accumulate the resulting gradient into self.grad.
        6. Return.
        """
        # Forward pass
        out = Tensor(np.sum(self.data, axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward():
            if self.grad is None:
                self.grad = np.zeros_like(self.data)

            grad = out.grad

            # Reintroduce dimensions removed during forward reduction
            if not keepdims and axis is not None:
                axes = (axis,) if isinstance(axis, int) else tuple(axis)

                # Normalize negative axes
                axes = tuple(a % self.data.ndim for a in axes)

                for ax in sorted(axes):
                    grad = np.expand_dims(grad, axis=ax)

            # Broadcast the incoming gradient to the original input shape
            grad = np.broadcast_to(grad, self.data.shape)

            # Accumulate gradients
            self.grad += grad

        out._backward = _backward
        return out

    def max(self, axis=None, keepdims=False):
        """
        MAX BACKWARD ALGORITHM

        1. Retrieve the incoming gradient from the output tensor.
        2. Identify the reduction axes.
        3. Reintroduce dimensions removed during forward reduction.
        4. Expand the maximum values to the original input shape.
        5. Construct a boolean mask identifying all maximum elements.
        6. Count the number of tied maximum elements along reduction axes.
        7. Distribute the incoming gradient equally among tied maxima.
        8. Accumulate the resulting gradient into self.grad.
        9. Return.
        """
        # Forward pass
        out = Tensor(np.max(self.data, axis=axis, keepdims=keepdims), (self,), "max")

        def _backward():

            if self.grad is None:
                self.grad = np.zeros_like(self.data)

            grad = out.grad

            # Normalize reduction axes
            if axis is None:
                axes = tuple(range(self.data.ndim))
            else:
                axes = (axis,) if isinstance(axis, int) else tuple(axis)
                axes = tuple(a % self.data.ndim for a in axes)

            # Reintroduce reduced dimensions if keepdims=False
            if not keepdims and axis is not None:
                for ax in sorted(axes):
                    grad = np.expand_dims(grad, axis=ax)

            # Expand maximum values to original input shape
            max_values = out.data

            if not keepdims and axis is not None:
                for ax in sorted(axes):
                    max_values = np.expand_dims(max_values, axis=ax)

            max_values = np.broadcast_to(max_values, self.data.shape)

            # Identify all elements tied for maximum
            mask = self.data == max_values

            # Count maximum elements along reduction axes
            count = np.sum(mask, axis=axes, keepdims=True)

            # Distribute gradients equally among tied maxima
            local_grad = mask * np.broadcast_to(grad, self.data.shape) / count

            self.grad += local_grad

        out._backward = _backward
        return out

    def __matmul__(self, other):
        """
        MATRIX MULTIPLICATION BACKWARD ALGORITHM

        1. Retrieve the incoming gradient from the output tensor.

        2. Initialize gradients for both input operands if they
           have not already been initialized.

        3. Transpose only the final two dimensions of each operand.
           This preserves the batch dimensions while reversing
           the matrix multiplication dimensions.

        4. Calculate the raw gradients using the chain rule:

               grad_a = out.grad @ other.data.T
               grad_b = self.data.T @ out.grad

           For batched matrix multiplication, these operations
           are performed across corresponding batch dimensions.

        5. Reverse batch broadcasting using unbroadcast():

               grad_a = unbroadcast(grad_a, self.data.shape)
               grad_b = unbroadcast(grad_b, other.data.shape)

           This reduces gradients along dimensions where an
           operand was broadcast during the forward pass.

           If an operand was reused across multiple batches,
           the corresponding gradient contributions are summed.

        6. Accumulate the resulting gradients into the original
           operands using +=.

        7. Return.
        """
        other = other if isinstance(other, Tensor) else Tensor(other)

        out = Tensor(runtime.matmul(self.data, other.data), (self, other), "@")

        def _backward():
            if self.grad is None:
                self.grad = np.zeros_like(self.data)

            if other.grad is None:
                other.grad = np.zeros_like(other.data)

            # Transpose only the final two dimensions.
            other_T = np.swapaxes(other.data, -1, -2)
            self_T = np.swapaxes(self.data, -1, -2)

            # Calculate raw gradients.
            grad_a = runtime.matmul(out.grad, other_T)
            grad_b = runtime.matmul(self_T, out.grad)

            # Reverse batch broadcasting.
            grad_a = Tensor.unbroadcast(grad_a, self.data.shape)
            grad_b = Tensor.unbroadcast(grad_b, other.data.shape)

            # Accumulate gradients.
            self.grad += grad_a
            other.grad += grad_b

        out._backward = _backward
        return out

    def unbroadcast(incoming_grad, target_input_shape):
        """
        1. save the og target rank ( padding = grad rank - target rank )
        2. do rank alignment , check shape compatiability
        3. find reduction axes
        4. broadcast reduction along the axes
        5. remove additional ranks
        6. return
        """
        padding = len(incoming_grad.shape) - len(target_input_shape)
        if padding < 0:
            raise ValueError("Input size greater than gradient size")
        padded_target_shape = (1,) * padding + target_input_shape

        # check shape compatiablity after rank alignment
        for grad_dim, target_dim in zip(incoming_grad.shape, padded_target_shape):
            if grad_dim != target_dim and target_dim > 1:
                raise ValueError("Incompatible shapes for unbroadcasting")

        for axis, (grad_dim, target_dim) in enumerate(
            zip(incoming_grad.shape, padded_target_shape)
        ):
            if target_dim == 1 and grad_dim > 1:
                incoming_grad = np.sum(incoming_grad, axis=axis, keepdims=True)

        # remove padding
        for _ in range(padding):
            incoming_grad = np.squeeze(incoming_grad, axis=0)

        return incoming_grad

    def backward(
        self, gradient=None
    ):  # tell output node what scalar objective are we differentiating
        # topological order all of the children in the graph
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        for v in topo:
            v.grad = None

        if gradient is None:
            if self.data.size != 1:
                raise RuntimeError("grad must be specified for non-scalar tensors")
            self.grad = np.ones_like(self.data)
        else:
            gradient = np.asarray(gradient, dtype=self.data.dtype)

            # Validate exact shape compatibility
            if gradient.shape != self.data.shape:
                raise RuntimeError(
                    f"Gradient shape {gradient.shape} does not match "
                    f"output shape {self.data.shape}"
                )

            self.grad = gradient

        # Reverse-mode autodiff
        for v in reversed(topo):
            v._backward()
