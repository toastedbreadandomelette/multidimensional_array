#pragma once
#ifndef _IFFT_HPP_
#define _IFFT_HPP_

#include "../../utility/math.hpp"
#include "./ifft/c64.hpp"
#include "./md_fft.hpp"
#include "./shuffle.hpp"

// TODO: Check type with constexpr
template <typename T> Array<T> FFT::ifft(const Array<c64> &other) {
  // Almost the same as c64, except the conjugate
  const size_t n = other.get_size();
  Array<c64> input(n);
  size_t i = 1;

  if ((n & 1) || n < 64) {
    dft_subarray(other.array_, input.array_, 0, other.get_size());
  } else {
    if (n & (n - 1)) {
      size_t trailing_zeroes = __builtin_ctzll(n);
      size_t base = n >> trailing_zeroes;

      for (usize index = 0; index < n; ++index) {
        size_t shuffle_index = get_shuffled_index(index, trailing_zeroes, base);
        input.array_[shuffle_index] = c64::conj(other.array_[index]);
      }
      i = base;
    } else {
      bit_reverse_tiled_conj(other.array_, input.array_, n, __builtin_ctzll(n));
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
  }

  const double inverse = 1.0 / n;
  const __m256d conj_inv = _mm256_set1_pd(inverse);
  const size_t remainder = n & 3;
  size_t index = 0;

  return perf_inverse<T>(input, n);
}

Array<double> perf_inverse_double(const Array<c64> &input, const size_t n) {
  // Do we need an extra array?
  // Probably shrink the input array by realloc?
  const double inverse = 1.0 / n;
  Array<double> result(n);
  const __m256d conj_inv = _mm256_set1_pd(inverse);
  const size_t remainder = n & 3;
  size_t index = 0;

  // [-n, 1, -n, 1]
  for (; index < n - remainder; index += 4) {
    size_t offset = index * 2;
    // [i2, r2, i1, r1]
    __m256d vec = _mm256_loadu_pd((double *)input.array_ + offset);
    __m256d vec_next = _mm256_loadu_pd((double *)input.array_ + offset + 4);
    // Plain div. [-i2 / n, -r2 / n, -i1 / n, -r1 / n]
    vec = _mm256_mul_pd(vec, conj_inv);
    // Plain div. [-i4 / n, -r4 / n, -i3 / n, -r3 / n]
    vec_next = _mm256_mul_pd(vec_next, conj_inv);
    // Merge: [-r2 / n, -r2 / n, -r1 / n, -r1 / n]
    __m256d write_vec = _mm256_permute_pd(vec, 0b0000);
    // Merge: [-r4 / n, -r4 / n, -r3 / n, -r3 / n]
    __m256d write_vec_next = _mm256_permute_pd(vec_next, 0b0000);
    // Shuffle: [-r4 / n, -r2 / n, r3 / -n, r1 / -n]
    __m256d merge = _mm256_shuffle_pd(write_vec, write_vec_next, 0b0000);
    // Permute: [3, 1, 2, 0] and store.
    _mm256_storeu_pd((double *)result.array_ + index,
                     _mm256_permute4x64_pd(merge, 0b11011000));
  }

  for (; index < n; ++index) {
    result.array_[index] = input.array_[index].real * inverse;
  }
  return result;
}

template <typename T> Array<T> perf_inverse(Array<c64> &input, const size_t n) {
  // Need some different computation if result is complex.
  // Otherwise it's pretty straightforward.
  if constexpr (std::is_same<T, double>::value) {
    // Probably use existing input??
    return perf_inverse_double(input, n);
  } else if constexpr (std::is_same<T, c64>::value) {
    // We just re-use the existing array to return.
    const double inverse = 1.0 / n;
    __m256d conj_inv = _mm256_set_pd(-inverse, inverse, -inverse, inverse);
    const size_t remainder = n & 3;
    size_t index = 0;

    for (; index < n - remainder; index += 2) {
      size_t offset = index * 2;
      // [i2, r2, i1, r1]
      __m256d vec = _mm256_loadu_pd((double *)input.array_ + offset);
      // Plain div. // [-i2 / n, -r2 / n, -i1 / n, -r1 / n]
      vec = _mm256_mul_pd(vec, conj_inv);
      _mm256_storeu_pd((double *)input.array_ + offset, vec);
    }

    for (; index < n; ++index) {
      size_t offset = index << 1;
      input.array_[index] *= inverse;
      input.array_[index].img = -input.array_[index].img;
    }
    return input;
  } else {
    // We don't know the resultant type:
    // We're just writing this manually.
    Array<T> result(n);
    c64 buffer[2];
    const double inverse = 1.0 / n;
    const size_t remainder = n & 3;
    size_t index = 0;
    const __m256d conj_inv =
        _mm256_set_pd(-inverse, inverse, -inverse, inverse);
    // Highly likely not odd here.
    for (; index < n - remainder; index += 2) {
      size_t offset = index * 2;
      // [i2, r2, i1, r1]
      __m256d vec = _mm256_loadu_pd((double *)input.array_ + offset);
      // Plain div. // [-i2 / n, -r2 / n, -i1 / n, -r1 / n]
      vec = _mm256_mul_pd(vec, conj_inv);

      _mm256_storeu_pd((double *)buffer, vec);
      result[index] = buffer[0];
      result[index + 1] = buffer[1];
    }

    for (; index < n; ++index) {
      result.array_[index] = input.array_[index];
      result.array_[index] *= inverse;
      if constexpr (MdTypeInfer::is_complex<T>::value) {
        result.array_[index].img = -result.array_[index].img;
      }
    }
    return result;
  }
}

template <typename T> Array<T> FFT::ifft(const ArraySlice<c64> &values) {
  return ifft<T>(
      Array<T>(*values.array_reference_, values.offset, values.shp_offset));
}

#endif
