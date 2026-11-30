from typing import Protocol

import numpy as np


class MatmulBackend(Protocol):
    """
    Interface for hypergrad's matmul backends
    """

    def supports(self, left: np.ndarray, right: np.ndarray) -> bool:
        """Determine whether this backend suppotrs inputs"""
        ...

    def matmul(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Execute matmul"""
        ...
