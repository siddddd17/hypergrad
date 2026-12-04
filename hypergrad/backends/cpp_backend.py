"""
Native C++ matrix multiplication backend.

Uses the pybind11 extension for serial float64 GEMM.
"""

import numpy as np

from . import _native


class CppBackend:
    """
    Native C++ execution backend.

    Supported operations:
    - 2D matrix multiplication
    - float64 arrays

    Non-contiguous inputs are converted to contiguous
    arrays before crossing the native boundary.

    TODO: only 2D float64 GEMM supported at the moment.
        extend it to batched multiplication later.
    """

    def supports(
        self,
        left: np.ndarray,
        right: np.ndarray,
    ) -> bool:
        return (
            isinstance(left, np.ndarray)
            and isinstance(right, np.ndarray)
            and left.ndim == 2
            and right.ndim == 2
            and left.dtype == np.float64
            and right.dtype == np.float64
        )

    def matmul(
        self,
        left: np.ndarray,
        right: np.ndarray,
    ) -> np.ndarray:

        if not self.supports(left, right):
            raise TypeError("C++ backend requires 2D float64 NumPy arrays.")

        # Ensure the native kernel receives C-contiguous memory.
        left = np.ascontiguousarray(left)
        right = np.ascontiguousarray(right)

        return _native.matmul(left, right)
