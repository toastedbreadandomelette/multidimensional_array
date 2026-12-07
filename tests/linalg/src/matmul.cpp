#include <iostream>

#include "../../../include/md_static/linear_algebra.hpp"
#include "../../../include/md_static/md_static_array/md_static_array.hpp"
#include "../../tests.hpp"

constexpr double RELATIVE_TOLERANCE = 1e-6;
constexpr double ABSOLUTE_TOLERANCE = 1e-12;

#define ERR_IF_FAILED(M, N, P)                                                 \
  {                                                                            \
    size_t re = matmul_test(M, N, P);                                          \
    if (re == 1) {                                                             \
      std::cerr << "Failed for size (" << M << ", " << N << ")x(" << N << ", " \
                << P << ")\n";                                                 \
      return 1;                                                                \
    }                                                                          \
  }

int matmul_test(size_t m, size_t n, size_t p) {
  Array<double> c({m, n}, 0);
  Array<double> d({n, p}, 0);

  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j < n; ++j) {
      c.array_[i * n + j] = (i + j) / 10;
    }
  }

  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < p; ++j) {
      d.array_[i * p + j] = (i + j) / 20;
    }
  }

  Array<double> f;
  Array<double> g({m, p}, 0);

  {
    auto start = std::chrono::system_clock::now();
    f = Linalg::matmul<double>(c, d, 1);
    auto end = std::chrono::system_clock::now();
    std::chrono::duration<f64> time = end - start;

    std::cout << "Matmul duration is " << time.count() << "s\n";
    std::cout << ((2.0 * m * n * p) / time.count()) / 1e9 << "GFLOPS\n";
  }

  {
    auto start = std::chrono::system_clock::now();
    matmul_naive(c.array_, d.array_, g.array_, m, n, p);
    auto end = std::chrono::system_clock::now();
    std::chrono::duration<f64> time = end - start;

    std::cout << "Matmul naive duration is " << time.count() << "s\n";
    std::cout << ((2.0 * m * n * p) / time.count()) / 1e9 << "GFLOPS\n";
  }

  for (size_t i = 0; i < m * p; ++i) {
    double a = f.array_[i];
    double b = g.array_[i];
    double diff = std::fabs(a - b);
    double max_val = std::max(std::fabs(a), std::fabs(b));

    // Passes if difference is tiny (near zero) OR within relative tolerance
    if (diff > ABSOLUTE_TOLERANCE && (diff / max_val) > RELATIVE_TOLERANCE) {
      std::cerr << "Mismatch at index " << i << ": " << a << " vs " << b
                << "\n";
      return 1;
    }
  }

  return 0;
}

int main() {
  ERR_IF_FAILED(1, 1, 1);
  ERR_IF_FAILED(2, 5, 3);
  ERR_IF_FAILED(10, 10, 10);
  ERR_IF_FAILED(11, 33, 15);
  ERR_IF_FAILED(25, 31, 66);
  ERR_IF_FAILED(512, 512, 512);
  ERR_IF_FAILED(1024, 2048, 1024);
}
