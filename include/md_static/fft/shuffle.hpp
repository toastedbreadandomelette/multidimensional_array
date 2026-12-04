#ifndef __FFT_SHUFFLE_HPP__
#define __FFT_SHUFFLE_HPP__

#include <stdlib.h>

// Indexes will be considered as 32 bits for now.
constexpr size_t reverse_dword_bits(size_t value) {
  value = ((value & 0xAAAAAAAA) >> 1) + ((value & 0x55555555) << 1);
  value = ((value & 0xCCCCCCCC) >> 2) + ((value & 0x33333333) << 2);
  value = ((value & 0xF0F0F0F0) >> 4) + ((value & 0x0F0F0F0F) << 4);
  value = ((value & 0xFF00FF00) >> 8) + ((value & 0x00FF00FF) << 8);
  return ((value & 0xFFFF0000) >> 16) + ((value & 0x0000FFFF) << 16);
}

constexpr size_t reverse_byte(size_t value) {
  value = ((value & 0xAA) >> 1) + ((value & 0x55) << 1);
  value = ((value & 0xCC) >> 2) + ((value & 0x33) << 2);
  return ((value & 0xF0) >> 4) + ((value & 0x0F) << 4);
}

constexpr size_t reverse_word_bits(size_t value) {
  value = ((value & 0xAAAA) >> 1) + ((value & 0x5555) << 1);
  value = ((value & 0xCCCC) >> 2) + ((value & 0x3333) << 2);
  value = ((value & 0xF0F0) >> 4) + ((value & 0x0F0F) << 4);
  return ((value & 0xFF00) >> 8) + ((value & 0x00FF) << 8);
}

constexpr inline size_t reverse(size_t index, size_t log) {
  return reverse_dword_bits(index) >> (32 - log);
}

constexpr inline size_t reverse_word(size_t index, size_t log) {
  return reverse_word_bits(index) >> (16 - log);
}

// Trick used to reverse shuffled index of i.
constexpr size_t get_shuffled_index(size_t index, size_t trailing_zeroes,
                                    size_t base) {
  return (reverse(index, trailing_zeroes) >> trailing_zeroes) * base +
         (index >> trailing_zeroes);
}

// TODO: Optimize this.
void bit_reverse_tiled_conj(const c64 *__restrict src, c64 *__restrict dst,
                            size_t n, size_t log_n) {
  constexpr size_t B = 6;
  // Naive when size < 4096
  if (log_n <= 2 * B) {
    for (size_t i = 0; i < n; ++i) {
      dst[i] = c64::conj(src[reverse_word(i, log_n)]);
    }
    return;
  }
  constexpr size_t TILE = size_t(1) << B;
  // 65: breaks 1024-byte power-of-2 L1 cache conflicts!
  constexpr size_t STRIDE = TILE + 1;
  const size_t mid_bits = log_n - 2 * B;
  const size_t mid_count = size_t(1) << mid_bits;

  alignas(64) c64 tile[TILE * STRIDE];

  for (size_t m = 0; m < mid_count; ++m) {
    size_t rev_m = reverse(m, mid_bits);

    for (size_t hi = 0; hi < TILE; ++hi) {
      size_t rev_hi = reverse(hi, B);
      size_t src_base = (rev_hi << (mid_bits + B)) | (rev_m << B);
      for (size_t lo = 0; lo < TILE; ++lo) {
        tile[lo * STRIDE + hi] = src[src_base | lo];
      }
    }

    for (size_t lo = 0; lo < TILE; ++lo) {
      size_t rev_lo = reverse(lo, B);
      size_t dst_base = (rev_lo << (mid_bits + B)) | (m << B);
      for (size_t hi = 0; hi < TILE; ++hi) {
        dst[dst_base | hi] = c64::conj(tile[lo * STRIDE + hi]);
      }
    }
  }
}

// TODO: Optimize this.
template <class T>
void bit_reverse_tiled(const T *__restrict src, c64 *__restrict dst, size_t n,
                       size_t log_n) {
  constexpr size_t B = 6;
  // Naive when size < 4096 or when not power of 2.
  if (log_n <= 2 * B) {
    for (size_t i = 0; i < n; ++i) {
      dst[i] = src[reverse_word(i, log_n)];
    }
    return;
  }
  constexpr size_t TILE = size_t(1) << B;
  // 65: breaks 1024-byte power-of-2 L1 cache conflicts!
  constexpr size_t STRIDE = TILE + 1;
  const size_t mid_bits = log_n - 2 * B;
  const size_t mid_count = size_t(1) << mid_bits;

  alignas(64) c64 tile[TILE * STRIDE];

  for (size_t m = 0; m < mid_count; ++m) {
    size_t rev_m = reverse(m, mid_bits);

    for (size_t hi = 0; hi < TILE; ++hi) {
      size_t rev_hi = reverse(hi, B);
      size_t src_base = (rev_hi << (mid_bits + B)) | (rev_m << B);
      for (size_t lo = 0; lo < TILE; ++lo) {
        tile[lo * STRIDE + hi] = src[src_base | lo];
      }
    }

    for (size_t lo = 0; lo < TILE; ++lo) {
      size_t rev_lo = reverse(lo, B);
      size_t dst_base = (rev_lo << (mid_bits + B)) | (m << B);
      for (size_t hi = 0; hi < TILE; ++hi) {
        dst[dst_base | hi] = tile[lo * STRIDE + hi];
      }
    }
  }
}

#endif
