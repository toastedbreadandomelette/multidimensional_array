#include <chrono>
#include <iostream>

#include "./include/md_complex/md_complex.hpp"
#include "./include/md_static/array_manipulation.hpp"
#include "./include/md_static/fft.hpp"
#include "./include/md_static/fft/fft/c64.hpp"
#include "./include/md_static/fft/fft/dft.hpp"
#include "./include/md_static/functions.hpp"
#include "./include/md_static/functions/md_static_array_utility.hpp"
#include "./include/md_static/linear_algebra.hpp"
#include "./include/md_static/md_static_array/md_static_array.hpp"
#include "./include/md_static/signal.hpp"

void display(c64 *value, size_t n) {
  for (size_t index = 0; index < n; ++index) {
    std::cout << value[index] << ' ';
  }
  std::cout << '\n';
}

void running_fft() {
  size_t n = 2097152;
  Array<double> c({n});

  for (size_t index = 0; index < n; ++index) {
    c.array_[index] = index;
  }
  Array<c64> f;
  {
    auto start = std::chrono::system_clock::now();
    f = FFT::fft(c);
    auto end = std::chrono::system_clock::now();
    std::chrono::duration<f64> time = end - start;

    std::cout << "FFT duration is " << time.count() << "s\n";
  }

  Array<double> x;
  {
    auto start = std::chrono::system_clock::now();
    x = FFT::ifft<double>(f);
    auto end = std::chrono::system_clock::now();
    std::chrono::duration<f64> time = end - start;

    std::cout << "IFFT duration is " << time.count() << "s\n";
  }

  {
    auto start = std::chrono::system_clock::now();
    auto f = Utils::power(c, 2.5);
    auto end = std::chrono::system_clock::now();
    std::chrono::duration<f64> time = end - start;

    std::cout << "Power duration is " << time.count() << "s\n";
  }
}

void running_matmul() {
  size_t n = 1024;
  Array<double> c({n, n}, 0);
  Array<double> d({n, n}, 0);

  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j) {
      c.array_[i * n + j] = (i + j) / 10;
      d.array_[i * n + j] = (i + j) / 20;
    }
  }

  Array<double> f;
  Array<double> g({n, n}, 0);
  {
    auto start = std::chrono::system_clock::now();
    f = Linalg::matmul<double>(c, d, 1);
    auto end = std::chrono::system_clock::now();
    std::chrono::duration<f64> time = end - start;

    std::cout << "Matmul duration is " << time.count() << "s\n";
    std::cout << ((2.0 * n * n * n) / time.count()) / 1e9 << "GFLOPS\n";
  }

  {
    auto start = std::chrono::system_clock::now();
    matmul_naive(c.array_, d.array_, g.array_, n, n, n);
    auto end = std::chrono::system_clock::now();
    std::chrono::duration<f64> time = end - start;

    std::cout << "Matmul naive duration is " << time.count() << "s\n";
    std::cout << ((2.0 * n * n * n) / time.count()) / 1e9 << "GFLOPS\n";
  }
  constexpr double rel_tol = 1e-6;
  constexpr double abs_tol = 1e-12;

  for (size_t i = 0; i < n * n; ++i) {
    double a = f.array_[i];
    double b = g.array_[i];
    double diff = std::fabs(a - b);
    double max_val = std::max(std::fabs(a), std::fabs(b));

    // Passes if difference is tiny (near zero) OR within relative tolerance
    if (diff > abs_tol && (diff / max_val) > rel_tol) {
      std::cout << "Mismatch at index " << i << ": " << a << " vs " << b
                << "\n";
      break; // Usually better to stop on first error for large matrices
    }
  }
}

int main() {
  running_matmul();
  return 0;
}
