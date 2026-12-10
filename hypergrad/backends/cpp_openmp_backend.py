"""OpenMP parallel C++ matrix multiplication backend."""

from __future__ import annotations

import numpy as np

from . import _native


class CppOpenMPBackend:
    """Matrix multiplication using the OpenMP cache-blocked GEMM kernel."""

    def __init__(
        self,
        block_size: int = 64,
        num_threads: int = 2,
    ) -> None:
        if isinstance(block_size, bool) or not isinstance(block_size, int):
            raise TypeError("block_size must be an integer")

        if block_size <= 0:
            raise ValueError("block_size must be positive")

        if isinstance(num_threads, bool) or not isinstance(num_threads, int):
            raise TypeError("num_threads must be an integer")

        if num_threads <= 0:
            raise ValueError("num_threads must be positive")

        self.block_size = block_size
        self.num_threads = num_threads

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
        """Execute OpenMP-parallel cache-blocked matrix multiplication."""
        if not self.supports(left, right):
            raise TypeError("CppOpenMPBackend supports only 2D float64 NumPy arrays")

        left_contiguous = np.ascontiguousarray(left)
        right_contiguous = np.ascontiguousarray(right)

        return _native.matmul_blocked_openmp(
            left_contiguous,
            right_contiguous,
            self.block_size,
            self.num_threads,
        )
