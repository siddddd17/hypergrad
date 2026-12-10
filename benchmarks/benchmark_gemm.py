"""Benchmark NumPy and native C++ matrix multiplication."""

from __future__ import annotations

import statistics
import time

import numpy as np

from hypergrad.backends.cpp_backend import _native


def benchmark(
    fn,
    *,
    warmups: int = 1,
    repeats: int = 5,
) -> float:
    """Return median execution time in seconds."""
    for _ in range(warmups):
        fn()

    timings = []

    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        elapsed = time.perf_counter() - start
        timings.append(elapsed)

    return statistics.median(timings)


# def main() -> None:
# rng = np.random.default_rng(2026)
#
# sizes = [64, 128, 256, 512, 1024]
#
# print("\nGEMM Performance Benchmark")
# print("=" * 76)
# print(
#     f"{'Size':>8} | {'NumPy (ms)':>12} | {'C++ (ms)':>12} | "
#     f"{'Speedup':>10} | {'C++ GFLOP/s':>12}"
# )
# print("-" * 76)
#
# for n in sizes:
#     a = rng.standard_normal((n, n), dtype=np.float64)
#     b = rng.standard_normal((n, n), dtype=np.float64)
#
#     # Verify correctness before measuring
#     expected = np.matmul(a, b)
#     actual = _native.matmul(a, b)
#
#     if not np.allclose(expected, actual, rtol=1e-9, atol=1e-9):
#         raise AssertionError(f"Numerical mismatch at matrix size {n}")
#
#     numpy_time = benchmark(lambda: np.matmul(a, b))
#     cpp_time = benchmark(lambda: _native.matmul(a, b))
#
#     speedup = numpy_time / cpp_time
#     gflops = (2 * n**3) / (cpp_time * 1e9)
#
#     print(
#         f"{n:>8} | {numpy_time * 1000:>12.3f} | "
#         f"{cpp_time * 1000:>12.3f} | {speedup:>9.2f}x | "
#         f"{gflops:>12.3f}"
#     )
#
# print("=" * 76)

# rng = np.random.default_rng(2026)
#
# sizes = [64, 128, 256, 512, 1024]
# block_sizes = [8, 16, 32, 64, 128]
#
# print("\nGEMM Performance Benchmark")
# print("=" * 90)
#
# for n in sizes:
#     a = rng.standard_normal((n, n), dtype=np.float64)
#     b = rng.standard_normal((n, n), dtype=np.float64)
#
#     expected = np.matmul(a, b)
#
#     # Bind the current matrices to avoid late-binding closures.
#     implementations = {
#         "NumPy": lambda left=a, right=b: np.matmul(left, right),
#         "Serial C++": lambda left=a, right=b: _native.matmul(left, right),
#     }
#
#     for block_size in block_sizes:
#         implementations[f"Blocked {block_size}"] = (
#             lambda left=a, right=b, bs=block_size: _native.matmul_blocked(
#                 left, right, bs
#             )
#         )
#
#     print(f"\nMatrix size: {n} x {n}")
#     print("-" * 90)
#     print(
#         f"{'Implementation':<18} {'Time (ms)':>12} "
#         f"{'GFLOP/s':>12} {'Speedup vs NumPy':>20}"
#     )
#
#     results = {}
#
#     for name, fn in implementations.items():
#         actual = fn()
#
#         np.testing.assert_allclose(
#             actual,
#             expected,
#             rtol=1e-9,
#             atol=1e-9,
#         )
#
#         elapsed = benchmark(fn, warmups=2, repeats=7)
#         results[name] = elapsed
#
#         gflops = (2 * n**3) / (elapsed * 1e9)
#         speedup = results["NumPy"] / elapsed
#
#         print(
#             f"{name:<18} {elapsed * 1000:>12.3f} {gflops:>12.3f} {speedup:>19.2f}x"
#         )
#
#     # Find the fastest C++ implementation for this matrix size.
#     fastest_name, fastest_time = min(
#         ((name, elapsed) for name, elapsed in results.items() if name != "NumPy"),
#         key=lambda item: item[1],
#     )
#
#     print(
#         f"\nFastest C++ implementation: {fastest_name} "
#         f"({fastest_time * 1000:.3f} ms)"
#     )


def main() -> None:
    rng = np.random.default_rng(2026)

    sizes = [128, 256, 512, 1024]
    block_size = 64
    thread_counts = [1, 2, 4]

    print("\nOpenMP GEMM Scaling Benchmark")
    print("=" * 105)

    for n in sizes:
        a = rng.standard_normal((n, n), dtype=np.float64)
        b = rng.standard_normal((n, n), dtype=np.float64)

        expected = np.matmul(a, b)

        implementations = {
            "NumPy": lambda left=a, right=b: np.matmul(left, right),
            "Serial C++": lambda left=a, right=b: _native.matmul(left, right),
            "Blocked C++": lambda left=a, right=b: _native.matmul_blocked(
                left, right, block_size
            ),
        }

        for threads in thread_counts:
            implementations[f"OpenMP {threads}T"] = (
                lambda left=a, right=b, t=threads, bs=block_size: (
                    _native.matmul_blocked_openmp(
                        left,
                        right,
                        bs,
                        t,
                    )
                )
            )

        print(f"\nMatrix size: {n} x {n}")
        print("-" * 105)

        print(
            f"{'Implementation':<18}"
            f"{'Time (ms)':>12}"
            f"{'GFLOP/s':>12}"
            f"{'vs Blocked':>13}"
            f"{'OMP Speedup':>14}"
            f"{'Efficiency':>13}"
        )

        results = {}

        for name, fn in implementations.items():
            actual = fn()

            np.testing.assert_allclose(
                actual,
                expected,
                rtol=1e-9,
                atol=1e-9,
            )

            elapsed = benchmark(fn, warmups=1, repeats=5)
            results[name] = elapsed

        blocked_time = results["Blocked C++"]
        omp_baseline = results["OpenMP 1T"]

        for name, elapsed in results.items():
            gflops = (2 * n**3) / (elapsed * 1e9)
            speedup = blocked_time / elapsed

            omp_speedup = "-"
            efficiency = "-"

            if name.startswith("OpenMP"):
                threads = int(name.split()[1].replace("T", ""))

                scaling = omp_baseline / elapsed
                omp_speedup = f"{scaling:.2f}x"
                efficiency = f"{scaling / threads * 100:.1f}%"

            print(
                f"{name:<18}"
                f"{elapsed * 1000:>12.3f}"
                f"{gflops:>12.3f}"
                f"{speedup:>12.2f}x"
                f"{omp_speedup:>14}"
                f"{efficiency:>13}"
            )

    print("\n" + "=" * 105)


if __name__ == "__main__":
    main()
