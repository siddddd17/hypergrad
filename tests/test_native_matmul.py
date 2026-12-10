import numpy as np
import pytest

native = pytest.importorskip(
    "hypergrad.backends._native", reason="Native extension not compiled."
)


# ==================================================
# BASIC CORRECTNESS
# ==================================================


def test_square_matmul():

    a = np.array(
        [[1.0, 2.0], [3.0, 4.0]],
        dtype=np.float64,
    )

    b = np.array(
        [[5.0, 6.0], [7.0, 8.0]],
        dtype=np.float64,
    )

    result = native.matmul(a, b)

    expected = np.array([[19.0, 22.0], [43.0, 50.0]])

    np.testing.assert_allclose(result, expected)


# ==================================================
# RECTANGULAR AND IRREGULAR MATRICES
# ==================================================


@pytest.mark.parametrize(
    "m,k,n",
    [
        (2, 3, 4),
        (4, 7, 2),
        (7, 13, 9),
        (16, 17, 5),
        (31, 29, 37),
        (64, 96, 48),
    ],
)
def test_rectangular_matmul(m, k, n):

    rng = np.random.default_rng(42)

    a = rng.standard_normal((m, k))
    b = rng.standard_normal((k, n))

    result = native.matmul(a, b)
    expected = np.matmul(a, b)

    assert result.shape == (m, n)

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-10,
        atol=1e-10,
    )


# ==================================================
# RANDOMIZED CORRECTNESS
# ==================================================


@pytest.mark.parametrize(
    "seed",
    [0, 1, 42, 100, 999],
)
def test_randomized_matmul(seed):

    rng = np.random.default_rng(seed)

    m, k, n = 23, 37, 19

    a = rng.standard_normal((m, k))
    b = rng.standard_normal((k, n))

    result = native.matmul(a, b)
    expected = np.matmul(a, b)

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-10,
        atol=1e-10,
    )


# ==================================================
# OUTPUT CONTRACT
# ==================================================


def test_output_shape():

    a = np.ones((5, 7), dtype=np.float64)
    b = np.ones((7, 3), dtype=np.float64)

    result = native.matmul(a, b)

    assert result.shape == (5, 3)


def test_output_dtype():

    a = np.ones((3, 4), dtype=np.float64)
    b = np.ones((4, 5), dtype=np.float64)

    result = native.matmul(a, b)

    assert result.dtype == np.float64


def test_output_is_c_contiguous():

    a = np.ones((3, 4), dtype=np.float64)
    b = np.ones((4, 5), dtype=np.float64)

    result = native.matmul(a, b)

    assert result.flags.c_contiguous


# ==================================================
# INPUT VALIDATION
# ==================================================


@pytest.mark.parametrize(
    "dtype",
    [np.float32, np.int32, np.int64],
)
def test_reject_unsupported_dtype(dtype):

    a = np.ones((3, 3), dtype=dtype)
    b = np.ones((3, 3), dtype=np.float64)

    with pytest.raises(TypeError):
        native.matmul(a, b)


@pytest.mark.parametrize(
    "shape",
    [
        (5,),
        (2, 3, 4),
    ],
)
def test_reject_non_2d_input(shape):

    a = np.ones(shape, dtype=np.float64)
    b = np.ones((4, 5), dtype=np.float64)

    with pytest.raises(ValueError):
        native.matmul(a, b)


def test_reject_incompatible_dimensions():

    a = np.ones((2, 3), dtype=np.float64)
    b = np.ones((4, 5), dtype=np.float64)

    with pytest.raises(ValueError):
        native.matmul(a, b)


# ==================================================
# MEMORY LAYOUT
# ==================================================


def test_reject_non_contiguous_left_input():

    base = np.arange(
        24,
        dtype=np.float64,
    ).reshape(4, 6)

    a = base[:, ::2]

    b = np.ones((3, 2), dtype=np.float64)

    assert not a.flags.c_contiguous

    with pytest.raises(ValueError):
        native.matmul(a, b)


def test_reject_non_contiguous_right_input():

    base = np.arange(
        24,
        dtype=np.float64,
    ).reshape(4, 6)

    b = base[:, ::2]

    a = np.ones((2, 4), dtype=np.float64)

    assert not b.flags.c_contiguous

    with pytest.raises(ValueError):
        native.matmul(a, b)


def test_reject_fortran_contiguous_input():

    a = np.asfortranarray(np.ones((3, 4), dtype=np.float64))

    b = np.ones((4, 5), dtype=np.float64)

    assert not a.flags.c_contiguous

    with pytest.raises(ValueError):
        native.matmul(a, b)


# ==================================================
# EDGE CASES
# ==================================================


@pytest.mark.parametrize(
    "m,k,n",
    [
        (0, 3, 4),
        (2, 0, 4),
        (2, 3, 0),
    ],
)
def test_zero_sized_dimensions(m, k, n):

    a = np.ones((m, k), dtype=np.float64)
    b = np.ones((k, n), dtype=np.float64)

    result = native.matmul(a, b)
    expected = np.matmul(a, b)

    assert result.shape == (m, n)

    np.testing.assert_allclose(result, expected)


# ==================================================
# INPUT INTEGRITY
# ==================================================


def test_inputs_are_not_modified():

    rng = np.random.default_rng(42)

    a = rng.standard_normal((5, 7))
    b = rng.standard_normal((7, 3))

    a_original = a.copy()
    b_original = b.copy()

    native.matmul(a, b)

    np.testing.assert_array_equal(a, a_original)
    np.testing.assert_array_equal(b, b_original)


# ===================================================
# BLOCKED MATMUL
# ==================================================
@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 1),
        (3, 5, 2),
        (16, 16, 16),
        (31, 33, 29),
        (64, 65, 63),
        (128, 96, 80),
        (0, 3, 4),
        (3, 0, 4),
        (3, 4, 0),
    ],
)
@pytest.mark.parametrize("block_size", [1, 2, 7, 16, 32, 64])
def test_blocked_matmul_matches_numpy(shape, block_size):
    m, k, n = shape
    rng = np.random.default_rng(2026)

    a = rng.standard_normal((m, k))
    b = rng.standard_normal((k, n))

    expected = np.matmul(a, b)
    actual = native.matmul_blocked(a, b, block_size)

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-9,
        atol=1e-9,
    )


@pytest.mark.parametrize("block_size", [0, -1])
def test_blocked_matmul_rejects_invalid_block_size(block_size):
    a = np.ones((4, 4), dtype=np.float64)
    b = np.ones((4, 4), dtype=np.float64)

    with pytest.raises(ValueError, match="block_size must be positive"):
        native.matmul_blocked(a, b, block_size)


# ===================================================
# OPENMP BLOCKED MATMUL
# ===================================================


@pytest.mark.parametrize(
    ("shape", "block_size", "num_threads"),
    [
        ((64, 64, 64), 32, 1),
        ((128, 128, 128), 32, 2),
        ((128, 128, 128), 32, 4),
        ((257, 193, 129), 32, 2),
        ((257, 193, 129), 64, 4),
        ((511, 513, 509), 64, 2),
    ],
)
def test_openmp_matmul_matches_numpy(
    shape,
    block_size,
    num_threads,
):
    m, k, n = shape

    rng = np.random.default_rng(2026)

    a = rng.standard_normal((m, k))
    b = rng.standard_normal((k, n))

    expected = np.matmul(a, b)

    actual = native.matmul_blocked_openmp(
        a,
        b,
        block_size,
        num_threads,
    )

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-9,
        atol=1e-9,
    )


@pytest.mark.parametrize("num_threads", [0, -1])
def test_openmp_matmul_rejects_invalid_thread_count(num_threads):
    a = np.ones((4, 4), dtype=np.float64)
    b = np.ones((4, 4), dtype=np.float64)

    with pytest.raises(ValueError, match="num_threads must be positive"):
        native.matmul_blocked_openmp(
            a,
            b,
            block_size=32,
            num_threads=num_threads,
        )
