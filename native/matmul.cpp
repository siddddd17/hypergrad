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

  // Allocate output matrix.
  py::array_t<double> output({M, N});

  auto a_buffer = a.request();
  auto b_buffer = b.request();
  auto c_buffer = output.request();

  const auto *A = static_cast<const double *>(a_buffer.ptr);

  const auto *B = static_cast<const double *>(b_buffer.ptr);

  auto *C = static_cast<double *>(c_buffer.ptr);

  // Initialize output.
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

/*
 * Python module binding.
 */
PYBIND11_MODULE(_native, module) {

  module.doc() = "Hypergrad native CPU execution kernels";

  module.def("matmul", &matmul, py::arg("a"), py::arg("b"),
             "Serial float64 matrix multiplication");
}
