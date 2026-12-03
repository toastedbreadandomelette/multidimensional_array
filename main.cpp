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

int main() {
  size_t n = 256;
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

    // display(f.array_, n);
  }
  std::cout << x << '\n';

  {
    auto start = std::chrono::system_clock::now();
    auto f = Utils::power(c, 2.5);
    auto end = std::chrono::system_clock::now();
    std::chrono::duration<f64> time = end - start;

    std::cout << "Power duration is " << time.count() << "s\n";
  }

  return 0;
}
