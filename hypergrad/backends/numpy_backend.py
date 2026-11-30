import numpy as np


class NumpyBackend:
    """
    Reference matmul using numpy
    """

    def supports(self, left: np.ndarray, right: np.ndarray) -> bool:
        return True

    def matmul(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return np.matmul(left, right)
