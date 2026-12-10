from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Optional

import numpy as np

from hypergrad.backends.base import MatmulBackend
from hypergrad.backends.numpy_backend import NumpyBackend

# --------------------------------------------------
# BACKEND REGISTRY
# --------------------------------------------------

_NUMPY_BACKEND = NumpyBackend()

_BACKENDS: dict[str, MatmulBackend] = {
    "numpy": _NUMPY_BACKEND,
}

# Optional native backend registration

_CPP_BACKEND_IMPORT_ERROR = None

try:
    from .backends.cpp_backend import CppBackend
except ImportError as exec:
    _CPP_BACKEND_IMPORT_ERROR = exec
else:
    _BACKENDS["cpp"] = CppBackend()

# Optional cache blocked backend registration

_CPP_BLOCKED_IMPORT_ERROR = None

try:
    from .backends.cpp_blocked_backend import CppBlockedBackend
except ImportError as exc:
    _CPP_BLOCKED_IMPORT_ERROR = exc
else:
    _BACKENDS["cpp_blocked"] = CppBlockedBackend(block_size=64)

# Optional openmp cache blocked backend registration

_CPP_OPENMP_IMPORT_ERROR = None

try:
    from .backends.cpp_openmp_backend import CppOpenMPBackend
except ImportError as exc:
    _CPP_OPENMP_IMPORT_ERROR = exc
else:
    _BACKENDS["cpp_openmp"] = CppOpenMPBackend(
        block_size=64,
        num_threads=2,
    )

# --------------------------------------------------
# ACTIVE BACKEND
# --------------------------------------------------

_ACTIVE_BACKEND: ContextVar[str] = ContextVar(
    "hypergrad_active_backend",
    default="numpy",
)


# --------------------------------------------------
# BACKEND REGISTRATION
# --------------------------------------------------


def register_backend(
    name: str,
    backend: MatmulBackend,
) -> None:
    """
    Register a new execution backend.
    """

    if not name or name.strip() != name:
        raise ValueError("Backend name must be non-empty and trimmed")

    if name in _BACKENDS:
        raise ValueError(f"Backend '{name}' is already registered")

    if not callable(getattr(backend, "supports", None)):
        raise TypeError("Backend must implement supports()")

    if not callable(getattr(backend, "matmul", None)):
        raise TypeError("Backend must implement matmul()")

    _BACKENDS[name] = backend


# --------------------------------------------------
# BACKEND DISCOVERY
# --------------------------------------------------


def available_backends() -> tuple[str, ...]:
    return tuple(sorted(_BACKENDS))


def get_backend(name: Optional[str] = None) -> MatmulBackend:

    backend_name = _ACTIVE_BACKEND.get() if name is None else name

    try:
        return _BACKENDS[backend_name]

    except KeyError as error:
        if backend_name == "cpp" and _CPP_BACKEND_IMPORT_ERROR is None:
            raise RuntimeError(
                "C++ backned unavailableBuild the native extension first"
            ) from _CPP_BACKEND_IMPORT_ERROR

        if name == "cpp_openmp" and _CPP_OPENMP_IMPORT_ERROR is not None:
            raise RuntimeError(
                "The cpp_openmp backend is unavailable. "
                "Build the native extension with OpenMP support."
            ) from _CPP_OPENMP_IMPORT_ERROR

        raise ValueError(
            f"Unknown backend '{backend_name}'. "
            f"Available backends: {available_backends()}"
        ) from error


def get_backend_name() -> str:
    return _ACTIVE_BACKEND.get()


# --------------------------------------------------
# BACKEND CONTEXT
# --------------------------------------------------


@contextmanager
def use_backend(name: str) -> Iterator[None]:
    """
    Temporarily select an execution backend.

    Backend selection is scoped to the current execution context.
    """

    get_backend(name)

    token = _ACTIVE_BACKEND.set(name)

    try:
        yield

    finally:
        _ACTIVE_BACKEND.reset(token)


# --------------------------------------------------
# MATRIX MULTIPLICATION DISPATCHER
# --------------------------------------------------


def matmul(
    left: np.ndarray,
    right: np.ndarray,
) -> np.ndarray:
    """
    Dispatch matrix multiplication to the active backend.

    Falls back to NumPy if the selected backend does not
    support the supplied inputs.
    """

    backend = get_backend()

    if backend.supports(left, right):
        return backend.matmul(left, right)

    return _NUMPY_BACKEND.matmul(left, right)
