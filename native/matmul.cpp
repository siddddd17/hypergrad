#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cstddef>
#include <string>

namespace py = pybind11;

/*
 * Validate the input matrix contract.
 *
 * Supported:
 * - NumPy arrays
 * - float64
 * - Exactly two dimensions
 * - C-contiguous memory layout
 */
void validate_matrix(const py::array &matrix, const char *name) {
  if (!matrix.dtype().is(py::dtype::of<double>())) {
    throw py::type_error(std::string(name) + " must have dtype float64");
  }

  if (matrix.ndim() != 2) {
    throw py::value_error(std::string(name) + " must be a 2D matrix");
  }

  if (!(matrix.flags() & py::array::c_style)) {
    throw py::value_error(std::string(name) + " must be C-contiguous");
  }
}

/*
 * Serial General Matrix Multiplication.
 *
 * C = A * B
 *
 * A: M x K
 * B: K x N
 * C: M x N
 *
 * Row-major storage.
 * Float64 precision.
 * TODO: implement cache blocking later
 */
py::array_t<double> matmul(const py::array &a, const py::array &b) {
  validate_matrix(a, "A");
  validate_matrix(b, "B");

  const py::ssize_t M = a.shape(0);
  const py::ssize_t K = a.shape(1);

  const py::ssize_t BK = b.shape(0);
  const py::ssize_t N = b.shape(1);

  if (K != BK) {
    throw py::value_error("Incompatible matrix dimensions");
  }

  py::array_t<double> output({M, N});

  auto a_buffer = a.request();
  auto b_buffer = b.request();
  auto c_buffer = output.request();

  const auto *A = static_cast<const double *>(a_buffer.ptr);

  const auto *B = static_cast<const double *>(b_buffer.ptr);

  auto *C = static_cast<double *>(c_buffer.ptr);

  if (M > 0 && N > 0) {
    std::fill(C, C + M * N, 0.0);
  }

  // Serial i-k-j GEMM.
  for (py::ssize_t i = 0; i < M; ++i) {

    for (py::ssize_t k = 0; k < K; ++k) {

      const double a_ik = A[i * K + k];

      for (py::ssize_t j = 0; j < N; ++j) {

        C[i * N + j] += a_ik * B[k * N + j];
      }
    }
  }

  return output;
}

// Cache-blocked GEMM, currenlt only 2D array supported
py::array_t<double> matmul_blocked(const py::array &a, const py::array &b,
                                   py::ssize_t block_size) {
  if (block_size <= 0) {
    throw py::value_error("block_size must be positive");
  }

  // Validate inputs
  auto validate_matrix = [](const py::array &matrix, const char *name) {
    if (!matrix.dtype().is(py::dtype::of<double>())) {
      throw py::type_error(std::string(name) + " must have dtype float64");
    }

    // TODO: implement support for higher dimensions
    if (matrix.ndim() != 2) {
      throw py::value_error(std::string(name) + " must be a 2D matrix");
    }

    if ((matrix.flags() & py::array::c_style) == 0) {
      throw py::value_error(std::string(name) + " must be C-contiguous");
    }
  };

  validate_matrix(a, "a");
  validate_matrix(b, "b");

  const py::ssize_t m = a.shape(0);
  const py::ssize_t k = a.shape(1);
  const py::ssize_t k_b = b.shape(0);
  const py::ssize_t n = b.shape(1);

  if (k != k_b) {
    throw py::value_error("Incompatible matrix dimensions");
  }

  const auto *A = static_cast<const double *>(a.data());
  const auto *B = static_cast<const double *>(b.data());

  py::array_t<double> output({m, n});
  double *C = output.mutable_data();

  if (output.size() == 0) {
    return output;
  }

  std::fill(C, C + output.size(), 0.0);

  // Cache-blocked matrix multiplication.
  for (py::ssize_t i0 = 0; i0 < m; i0 += block_size) {
    const py::ssize_t i_end = i0 + std::min(block_size, m - i0);

    for (py::ssize_t k0 = 0; k0 < k; k0 += block_size) {
      const py::ssize_t k_end = k0 + std::min(block_size, k - k0);

      for (py::ssize_t j0 = 0; j0 < n; j0 += block_size) {
        const py::ssize_t j_end = j0 + std::min(block_size, n - j0);

        for (py::ssize_t i = i0; i < i_end; ++i) {
          for (py::ssize_t kk = k0; kk < k_end; ++kk) {
            const double a_ik = A[i * k + kk];

            for (py::ssize_t j = j0; j < j_end; ++j) {
              C[i * n + j] += a_ik * B[kk * n + j];
            }
          }
        }
      }
    }
  }

  return output;
}

void blocked_gemm_openmp_kernel(const double *A, const double *B, double *C,
                                py::ssize_t m, py::ssize_t k, py::ssize_t n,
                                py::ssize_t block_size, int num_threads) {
#pragma omp parallel for schedule(static) num_threads(num_threads)
  for (py::ssize_t i0 = 0; i0 < m; i0 += block_size) {

    const py::ssize_t i_end = i0 + std::min(block_size, m - i0);

    for (py::ssize_t k0 = 0; k0 < k; k0 += block_size) {

      const py::ssize_t k_end = k0 + std::min(block_size, k - k0);

      for (py::ssize_t j0 = 0; j0 < n; j0 += block_size) {

        const py::ssize_t j_end = j0 + std::min(block_size, n - j0);

        for (py::ssize_t i = i0; i < i_end; ++i) {

          for (py::ssize_t kk = k0; kk < k_end; ++kk) {

            const double a_ik = A[i * k + kk];

            for (py::ssize_t j = j0; j < j_end; ++j) {

              C[i * n + j] += a_ik * B[kk * n + j];
            }
          }
        }
      }
    }
  }
}

py::array_t<double> matmul_blocked_openmp(const py::array &a,
                                          const py::array &b,
                                          py::ssize_t block_size,
                                          int num_threads) {
  if (block_size <= 0) {
    throw py::value_error("block_size must be positive");
  }

  if (num_threads <= 0) {
    throw py::value_error("num_threads must be positive");
  }

  validate_matrix(a, "A");
  validate_matrix(b, "B");

  const py::ssize_t m = a.shape(0);
  const py::ssize_t k = a.shape(1);
  const py::ssize_t kb = b.shape(0);
  const py::ssize_t n = b.shape(1);

  if (k != kb) {
    throw py::value_error("Incompatible matrix dimensions");
  }

  py::array_t<double> output({m, n});

  if (output.size() == 0) {
    return output;
  }

  const auto *A = static_cast<const double *>(a.data());
  const auto *B = static_cast<const double *>(b.data());

  double *C = output.mutable_data();

  std::fill(C, C + output.size(), 0.0);

  // Release the Python GIL while native threads execute.
  {
    py::gil_scoped_release release;

    blocked_gemm_openmp_kernel(A, B, C, m, k, n, block_size, num_threads);
  }

  return output;
}

/*
 * Python module binding.
 */
PYBIND11_MODULE(_native, module) {

  module.doc() = "Hypergrad native CPU execution kernels";

  module.def("matmul", &matmul, py::arg("a"), py::arg("b"),
             "Serial float64 matrix multiplication");

  module.def("matmul_blocked", &matmul_blocked, py::arg("a"), py::arg("b"),
             py::arg("block_size") = 32, "Cache-blocked matmul");

  module.def("matmul_blocked_openmp", &matmul_blocked_openmp, py::arg("a"),
             py::arg("b"), py::arg("block_size") = 64,
             py::arg("num_threads") = 2,
             "OpenMP parallel cache-blocked matrix multiplication");
}
