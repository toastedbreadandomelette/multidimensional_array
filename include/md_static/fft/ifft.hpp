#pragma once
#ifndef _IFFT_HPP_
#define _IFFT_HPP_

#include "../../utility/math.hpp"
#include "./ifft/c64.hpp"
#include "./md_fft.hpp"
#include "./shuffle.hpp"

/**
 * @note Source:
 * https://cp-algorithms.com/algebra/fft.html#improved-implementation-in-place-computation
 * https://e-maxx.ru/algo/fft_multiply
 */
template <typename T> Array<T> FFT::ifft(const Array<c64> &other) {
  // IFFT using FFT.
  // First
}

template <typename T> Array<T> FFT::ifft(const ArraySlice<c64> &values) {
  return ifft<T>(
      Array<T>(*values.array_reference_, values.offset, values.shp_offset));
}

#endif
