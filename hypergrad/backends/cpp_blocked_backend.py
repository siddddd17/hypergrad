"Cache blocked C++ matmul backend"

from __future__ import annotations

import numpy as np

from . import _native


class CppBlockedBackend:
    "matmul using cache blocked cpp kernel"

    def __init__(self, block_size: int = 64) -> None:
        if isinstance(block_size, bool) or not isinstance(block_size, int):
            raise TypeError("block_size must be an integer")

        if block_size <= 0:
            raise ValueError("block_size must be positive")

        self.block_size = block_size

    def supports(
        self,
        left: np.ndarray,
        right: np.ndarray,
    ) -> bool:
        """Check whether the backend supports the input arrays."""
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
        """Execute cache-blocked matrix multiplication."""
        if not self.supports(left, right):
            raise TypeError("CppBlockedBackend supports only 2D float64 NumPy arrays")

        left_contiguous = np.ascontiguousarray(left)
        right_contiguous = np.ascontiguousarray(right)

        return _native.matmul_blocked(
            left_contiguous,
            right_contiguous,
            self.block_size,
        )
