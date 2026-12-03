#pragma once
#ifndef _FFT_FUNC_HPP_
#define _FFT_FUNC_HPP_

#include "../../utility/math.hpp"
#include "../functions/range.hpp"
#include "./fft/c64.hpp"
#include "./md_fft.hpp"
#include "./shuffle.hpp"

/**
 * @note This is a 1D-FFT.
 * 1. Source:
 * https://cp-algorithms.com/algebra/fft.html#improved-implementation-in-place-computation
 * https://e-maxx.ru/algo/fft_multiply
 */
template <class T> Array<c64> FFT::fft(const Array<T> &other) {
  size_t n = other.get_size(), i = 0;
  Array<c64> input(n);

  // If not power of two.
  if (n & (n - 1)) {
    size_t trailing_zeroes = __builtin_ctzll(n);
    size_t base = n >> trailing_zeroes;

    for (usize index = 0; index < n; ++index) {
      size_t shuffle_index = get_shuffled_index(index, trailing_zeroes, base);
      input.array_[shuffle_index] = other.array_[index];
    }
    i = base;
  } else {
    bit_reverse_tiled(other.array_, input.array_, n, __builtin_ctzll(n));
    i = 1;
  }
  if (i > 1) {
    // Need intermediate buffer for calculation.
    Array<c64> intermediate(i);
    for (size_t index = 0; index < n; index += i) {
      dft_subarray(input.array_, intermediate.array_, index, index + i);
    }
    fft_inplace_3(input.array_, n, i);
  } else {
    fft_inplace_3(input.array_, n, i);
  }

  return input;
}

template <typename T> Array<c64> FFT::fft(const ArraySlice<T> &other) {
  return fft<T>(
      Array<T>(*other.array_reference_, other.offset, other.shp_offset));
}

#endif
