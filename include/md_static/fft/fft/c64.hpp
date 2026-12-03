#pragma once
#ifndef __FFT_COMPLEX64_HPP__
#define __FFT_COMPLEX64_HPP__

#include "../../../utility/math.hpp"
#include "../../../utility/simd.hpp"
#include "../../functions/range.hpp"
#include "../md_fft.hpp"
#include "./dft.hpp"

/** For debugging purpose */
void debug_c(__m256d value) {
  c64 buffer[2];
  _mm256_storeu_pd((double *)buffer, value);
  std::cout << buffer[0] << " " << buffer[1] << '\n';
}

// DEPRECATING:
void dft_subarray_inplace(c64 *array, i32 start, i32 end) {
  const usize n = end - start;
  c64 dest[n];
  c64x2 accumulator = C64x2::zero();

  i32 rem = (end - start) & 7;

  for (usize i = start; i < (end - rem); i += 8) {
    c64x2 acc = C64x2::fromptr(array + i);
    accumulator = C64x2::add(accumulator, acc);

    acc = C64x2::fromptr(array + i + 2);
    accumulator = C64x2::add(accumulator, acc);

    acc = C64x2::fromptr(array + i + 4);
    accumulator = C64x2::add(accumulator, acc);

    acc = C64x2::fromptr(array + i + 6);
    accumulator = C64x2::add(accumulator, acc);
  }

  for (i32 i = (end - rem); i < end; ++i) {
    dest[0] += array[i];
  }

  dest[0] += C64x2::reduce_sum(accumulator);

  f64 angle = Math::pi_2 / n;
  c64 wlen = c64(::cos(angle), -::sin(angle));
  c64 wlen2 = wlen * wlen;
  c64 wlen4 = wlen2 * wlen2;

  c64 wstart = wlen;
  rem = (end - start) & 7;
  c64 buffer[2];
  i32 nrem = (n - 1) & 3;
  c64 wstart1, wstart2, wstart3, wstart4;
  constexpr c64 unit = c64(1, 0);
  for (i32 index = 1; index < (n - nrem); index += 4) {
    wstart1 = wstart;
    wstart2 = wstart1 * wlen;
    wstart3 = wstart2 * wlen;
    wstart4 = wstart3 * wlen;

    c64x2 ws0 = C64x2::set(unit, wstart1);
    c64x2 ws1 = C64x2::set(unit, wstart2);
    c64x2 ws2 = C64x2::set(unit, wstart3);
    c64x2 ws3 = C64x2::set(unit, wstart4);

    c64x2 wsstart0 = C64x2::uni(wstart1 * wstart1);
    c64x2 wsstart1 = C64x2::uni(wstart2 * wstart2);
    c64x2 wsstart2 = C64x2::uni(wstart3 * wstart3);
    c64x2 wsstart3 = C64x2::uni(wstart4 * wstart4);

    c64x2 accumulator0 = C64x2::zero();
    c64x2 accumulator1 = C64x2::zero();
    c64x2 accumulator2 = C64x2::zero();
    c64x2 accumulator3 = C64x2::zero();

    for (i32 i = start; i < (end - rem); i += 8) {
      c64x2 acc = C64x2::set(array[i], array[i + 1]);
      accumulator0 = C64x2::add(accumulator0, C64x2::mul(acc, ws0));
      accumulator1 = C64x2::add(accumulator1, C64x2::mul(acc, ws1));
      accumulator2 = C64x2::add(accumulator2, C64x2::mul(acc, ws2));
      accumulator3 = C64x2::add(accumulator3, C64x2::mul(acc, ws3));
      ws0 = C64x2::mul(ws0, wsstart0);
      ws1 = C64x2::mul(ws1, wsstart1);
      ws2 = C64x2::mul(ws2, wsstart2);
      ws3 = C64x2::mul(ws3, wsstart3);

      acc = C64x2::set(array[i + 2], array[i + 3]);
      accumulator0 = C64x2::add(accumulator0, C64x2::mul(acc, ws0));
      accumulator1 = C64x2::add(accumulator1, C64x2::mul(acc, ws1));
      accumulator2 = C64x2::add(accumulator2, C64x2::mul(acc, ws2));
      accumulator3 = C64x2::add(accumulator3, C64x2::mul(acc, ws3));
      ws0 = C64x2::mul(ws0, wsstart0);
      ws1 = C64x2::mul(ws1, wsstart1);
      ws2 = C64x2::mul(ws2, wsstart2);
      ws3 = C64x2::mul(ws3, wsstart3);

      acc = C64x2::set(array[i + 4], array[i + 5]);
      accumulator0 = C64x2::add(accumulator0, C64x2::mul(acc, ws0));
      accumulator1 = C64x2::add(accumulator1, C64x2::mul(acc, ws1));
      accumulator2 = C64x2::add(accumulator2, C64x2::mul(acc, ws2));
      accumulator3 = C64x2::add(accumulator3, C64x2::mul(acc, ws3));
      ws0 = C64x2::mul(ws0, wsstart0);
      ws1 = C64x2::mul(ws1, wsstart1);
      ws2 = C64x2::mul(ws2, wsstart2);
      ws3 = C64x2::mul(ws3, wsstart3);

      acc = C64x2::set(array[i + 6], array[i + 7]);
      accumulator0 = C64x2::add(accumulator0, C64x2::mul(acc, ws0));
      accumulator1 = C64x2::add(accumulator1, C64x2::mul(acc, ws1));
      accumulator2 = C64x2::add(accumulator2, C64x2::mul(acc, ws2));
      accumulator3 = C64x2::add(accumulator3, C64x2::mul(acc, ws3));
      ws0 = C64x2::mul(ws0, wsstart0);
      ws1 = C64x2::mul(ws1, wsstart1);
      ws2 = C64x2::mul(ws2, wsstart2);
      ws3 = C64x2::mul(ws3, wsstart3);
    }
    C64x2::storeptr(buffer, ws0);
    c64 w0 = buffer[0];
    C64x2::storeptr(buffer, ws1);
    c64 w1 = buffer[0];
    C64x2::storeptr(buffer, ws2);
    c64 w2 = buffer[0];
    C64x2::storeptr(buffer, ws3);
    c64 w3 = buffer[0];

    for (i32 i = (end - rem); i < end; ++i) {
      c64 a = array[i];
      dest[index] += a * w0;
      w0 *= wstart1;
      dest[index + 1] += a * w1;
      w1 *= wstart2;
      dest[index + 2] += a * w2;
      w2 *= wstart3;
      dest[index + 3] += a * w3;
      w3 *= wstart4;
    }

    wstart *= wlen4;

    dest[index] += C64x2::reduce_sum(accumulator0);
    dest[index + 1] += C64x2::reduce_sum(accumulator1);
    dest[index + 2] += C64x2::reduce_sum(accumulator2);
    dest[index + 3] += C64x2::reduce_sum(accumulator3);
  }

  for (i32 index = (n - nrem); index < n; ++index) {
    c64 w = {1, 0};
    for (usize i = start; i < end; ++i) {
      dest[index] += array[i] * w;
      w *= wstart;
    }
    wstart *= wlen;
  }

  for (i32 i = start; i < end; ++i) {
    array[i] = dest[i - start];
  }

  // aligned_free(dest);
}

// For merge 2
const __m256d neg_m2 = _mm256_set_pd(-0.0, -0.0, 0.0, 0.0);
// For merge 4
const __m256d neg_m4 = _mm256_set_pd(-0.0, 0.0, 0.0, 0.0);

/**
 * Merging 2-4 in one loop. Better this way since we're only concerned
 * with shuffling, negating and adding values over mul.
 * @param array original array (won't consider offset for now).
 * @param size Array size.
 * @returns void
 */
void merge_2_4(c64 *array, const size_t size) {
  /* Skip would be 4 for merge_2_4 */
  for (size_t index = 0; index < size; index += 4) {
    size_t offset = index * 2;
    __m256d fh = _mm256_loadu_pd((double *)array + offset);
    __m256d sh = _mm256_loadu_pd((double *)array + offset + 4);

    // Merge 2
    // Merge twos should be simple:
    // ai2, ar2, ai1, ar1 => in first half (similar for second half)
    // First half should contain ai1 - ai2, ar1 - ar2, ai1 + ai2, ar1 + ar2
    // So, it should be permuted 2031
    __m256d fh_s = _mm256_permute4x64_pd(fh, 0b01001110);
    __m256d sh_s = _mm256_permute4x64_pd(sh, 0b01001110);
    // After this, both of them complete merge 2.
    fh = _mm256_add_pd(fh_s, _mm256_xor_pd(fh, neg_m2));
    sh = _mm256_add_pd(sh_s, _mm256_xor_pd(sh, neg_m2));

    // Merge 4.
    // fh => ai2, ar2, ai1, ar1
    // sh => bi2, br2, bi1, br1
    // sh[3] <-> sh[2] => br2, bi2, bi1, br1
    __m256d sh_shu = _mm256_permute_pd(sh, 0b0110);

    __m256d rfh = _mm256_add_pd(fh, _mm256_xor_pd(sh_shu, neg_m4));
    __m256d rsh = _mm256_sub_pd(fh, _mm256_xor_pd(sh_shu, neg_m4));

    _mm256_storeu_pd((double *)array + offset, rfh);
    _mm256_storeu_pd((double *)array + offset + 4, rsh);
  }
}

/**
 * Merging perfect FFT array (perfect: size 2^n).
 *
 * @param array array pointer.
 * @param n size for consideration
 * @param block block size to consider: meaning [0, block) and [block, 2*block)
 * will be considered.
 * @returns void
 */
void merge_perfect_2n(c64 *array, const size_t n, const size_t block) {
  // Taking pi instead of 2*PI: other half is already being considered
  // while negating.
  double angle = Math::pi / block;
  __m256d init = _mm256_set_pd(-sin(angle), cos(angle), 0, 1);
  __m256d wm = _mm256_set_pd(-sin(angle * 2), cos(angle * 2), -sin(angle * 2),
                             cos(angle * 2));
  __m256d w_next = cmul(wm, init);
  __m256d wmm = cmul(wm, wm);

  // As per description: 2 * block will be the skip.
  size_t skip = block << 1;
  for (size_t b = 0; b < n; b += skip) {
    // Try to use SIMD
    __m256d w0 = init;
    __m256d w1 = w_next;

    for (size_t index = 0; index < block; index += 4) {
      size_t offset_first = (b + index) * 2;
      size_t offset_second = (b + index + block) * 2;
      // ai2, ar2, ai1, ar1
      __m256d fh0 = _mm256_loadu_pd((double *)array + offset_first);
      __m256d fh1 = _mm256_loadu_pd((double *)array + offset_first + 4);
      // bi2, br2, bi1, br1
      __m256d sh0 = _mm256_loadu_pd((double *)array + offset_second);
      __m256d sh1 = _mm256_loadu_pd((double *)array + offset_second + 4);
      sh0 = cmul(sh0, w0);
      sh1 = cmul(sh1, w1);

      __m256d rfh0 = _mm256_add_pd(fh0, sh0);
      __m256d rfh1 = _mm256_add_pd(fh1, sh1);
      __m256d rsh0 = _mm256_sub_pd(fh0, sh0);
      __m256d rsh1 = _mm256_sub_pd(fh1, sh1);
      // Multiply
      _mm256_storeu_pd((double *)array + offset_first, rfh0);
      _mm256_storeu_pd((double *)array + offset_first + 4, rfh1);
      _mm256_storeu_pd((double *)array + offset_second, rsh0);
      _mm256_storeu_pd((double *)array + offset_second + 4, rsh1);

      w0 = cmul(w0, wmm);
      w1 = cmul(w1, wmm);
    }
  }
}

// OMITTED FOR REFERENCE
#if 0
#define MERGE_PASS(PASS_OFFSET, BLOCK, SUFFIX, RSUFFIX)                        \
  {                                                                            \
    size_t offset_first = (b + index + PASS_OFFSET) * 2;                       \
    size_t offset_second = (b + index + BLOCK + PASS_OFFSET) * 2;              \
                                                                               \
    __m256d fh0 = _mm256_loadu_pd((double *)array + offset_first);             \
    __m256d fh1 = _mm256_loadu_pd((double *)array + offset_first + 4);         \
                                                                               \
    __m256d sh0 = _mm256_loadu_pd((double *)array + offset_second);            \
    __m256d sh1 = _mm256_loadu_pd((double *)array + offset_second + 4);        \
    sh0 = cmul(sh0, w0##SUFFIX);                                               \
    sh1 = cmul(sh1, w1##SUFFIX);                                               \
                                                                               \
    __m256d rfh0 = _mm256_add_pd(fh0, sh0);                                    \
    __m256d rfh1 = _mm256_add_pd(fh1, sh1);                                    \
    __m256d rsh0 = _mm256_sub_pd(fh0, sh0);                                    \
    __m256d rsh1 = _mm256_sub_pd(fh1, sh1);                                    \
                                                                               \
    _mm256_storeu_pd((double *)array + offset_first, rfh0);                    \
    _mm256_storeu_pd((double *)array + offset_first + 4, rfh1);                \
    _mm256_storeu_pd((double *)array + offset_second, rsh0);                   \
    _mm256_storeu_pd((double *)array + offset_second + 4, rsh1);               \
  }

#undef MERGE_PASS
#endif

/**
 * Merging perfect FFT array (perfect: size 2^n).
 * [0, block) and [block, 2*block) will be one,
 * [2*block, 3*block) and [3*block, 4*block) will be the second
 * [0, 2*block) and [2*block, 4*block) will be the last one.
 *
 * @param array array pointer.
 * @param n size for consideration
 * @param block block size to consider: meaning [0, block) and [block, 2*block)
 * will be considered.
 * @returns void
 */
void merge_perfect_2n_radix_4(c64 *array, const size_t n, const size_t block) {
  // Taking pi instead of 2*PI: other half is already being considered
  // while negating.

  // INIT for BLOCK
  double angle = Math::pi / block;
  __m256d init = _mm256_set_pd(-sin(angle), cos(angle), 0, 1);
  __m256d wm = _mm256_set_pd(-sin(angle * 2), cos(angle * 2), -sin(angle * 2),
                             cos(angle * 2));
  __m256d w_next = cmul(wm, init);
  __m256d wmm = cmul(wm, wm);

  // INIT for BLOCK 2
  double angle_pass2 = Math::pi / (block * 2);
  __m256d init_pass2 = _mm256_set_pd(-sin(angle_pass2), cos(angle_pass2), 0, 1);
  __m256d wm_pass2 = _mm256_set_pd(-sin(angle_pass2 * 2), cos(angle_pass2 * 2),
                                   -sin(angle_pass2 * 2), cos(angle_pass2 * 2));
  __m256d w_next_pass2 = cmul(wm_pass2, init_pass2);
  __m256d wmm_pass2 = cmul(wm_pass2, wm_pass2);

  // INIT for second half of BLOCK 2
  double angle_pass2shf = Math::pi / 2,
         angle_pass2sfhs = ((block + 1) * Math::pi / (block * 2));

  __m256d init_pass2sh =
      _mm256_set_pd(-sin(angle_pass2sfhs), cos(angle_pass2sfhs),
                    -sin(angle_pass2shf), cos(angle_pass2shf));

  // DERIVED FROM MERGE_PASS.
  // INSTEAD OF PERFORMING STOREU, WE INSTEAD USE INTERMEDIATE VARIABLE USE.
#define MERGE_PASS1(PASS_OFFSET, BLOCK, SUFFIX, RSUFFIX)                       \
  __m256d rfh0##RSUFFIX, rfh1##RSUFFIX, rsh0##RSUFFIX, rsh1##RSUFFIX;          \
  {                                                                            \
    size_t offset_first = (b + index + PASS_OFFSET) * 2;                       \
    size_t offset_second = (b + index + BLOCK + PASS_OFFSET) * 2;              \
                                                                               \
    __m256d fh0 = _mm256_loadu_pd((double *)array + offset_first);             \
    __m256d fh1 = _mm256_loadu_pd((double *)array + offset_first + 4);         \
                                                                               \
    __m256d sh0 = _mm256_loadu_pd((double *)array + offset_second);            \
    __m256d sh1 = _mm256_loadu_pd((double *)array + offset_second + 4);        \
    sh0 = cmul(sh0, w0##SUFFIX);                                               \
    sh1 = cmul(sh1, w1##SUFFIX);                                               \
                                                                               \
    rfh0##RSUFFIX = _mm256_add_pd(fh0, sh0);                                   \
    rfh1##RSUFFIX = _mm256_add_pd(fh1, sh1);                                   \
    rsh0##RSUFFIX = _mm256_sub_pd(fh0, sh0);                                   \
    rsh1##RSUFFIX = _mm256_sub_pd(fh1, sh1);                                   \
  }

  // As per description: 4 * block will be the skip.
  size_t skip = block << 2;
  for (size_t b = 0; b < n; b += skip) {
    // Try to use SIMD
    __m256d w0 = init;
    __m256d w0_pass2 = init_pass2;
    __m256d w0_pass2sh = init_pass2sh;

    __m256d w1 = w_next;
    __m256d w1_pass2 = w_next_pass2;
    __m256d w1_pass2sh = cmul(wm_pass2, init_pass2sh);

    // TODO: Multiple writes to memory will take most of the
    // time now.
    for (size_t index = 0; index < block; index += 4) {
      // Pass 1
      // For [0..block) and [block..2block)
      // rfh00 -> 0
      // rfh10 -> block
      // rsh00 -> 0
      // rsh10 -> block
      MERGE_PASS1(0, block, , 0)
      // For [2block..3block) and [3block..4block)
      // rfh01 -> 2block
      // rfh11 -> 3block
      // rsh01 -> 2block
      // rsh11 -> 3block
      MERGE_PASS1((block * 2), block, , 1)

      // // Pass 2
      // // For [0*block..block) and [2*block..3*block)
      // MERGE_PASS(0, (block * 2), _pass2, 2)
      // // For [block..2*block) and [3*block..4*block)
      // MERGE_PASS(block, (block * 2), _pass2sh, 3)
      {
        size_t offset_first = (b + index + 0) * 2;
        size_t offset_second = (b + index + (block * 2) + 0) * 2;
        rfh01 = cmul(rfh01, w0_pass2);
        rfh11 = cmul(rfh11, w1_pass2);

        _mm256_storeu_pd((double *)array + offset_first,
                         _mm256_add_pd(rfh00, rfh01));
        _mm256_storeu_pd((double *)array + offset_first + 4,
                         _mm256_add_pd(rfh10, rfh11));
        _mm256_storeu_pd((double *)array + offset_second,
                         _mm256_sub_pd(rfh00, rfh01));
        _mm256_storeu_pd((double *)array + offset_second + 4,
                         _mm256_sub_pd(rfh10, rfh11));
      }
      {
        size_t offset_first = (b + index + block) * 2;
        size_t offset_second = (b + index + (block * 3)) * 2;
        rsh01 = cmul(rsh01, w0_pass2sh);
        rsh11 = cmul(rsh11, w1_pass2sh);

        _mm256_storeu_pd((double *)array + offset_first,
                         _mm256_add_pd(rsh00, rsh01));
        _mm256_storeu_pd((double *)array + offset_first + 4,
                         _mm256_add_pd(rsh10, rsh11));
        _mm256_storeu_pd((double *)array + offset_second,
                         _mm256_sub_pd(rsh00, rsh01));
        _mm256_storeu_pd((double *)array + offset_second + 4,
                         _mm256_sub_pd(rsh10, rsh11));
      }

      w0 = cmul(w0, wmm);
      w1 = cmul(w1, wmm);

      w0_pass2 = cmul(w0_pass2, wmm_pass2);
      w1_pass2 = cmul(w1_pass2, wmm_pass2);
      w0_pass2sh = cmul(w0_pass2sh, wmm_pass2);
      w1_pass2sh = cmul(w1_pass2sh, wmm_pass2);
    }
  }

#undef MERGE_PASS1
}

// Deprecating.
void fft_odd(c64 *array, i32 n, i32 block_size) {
  f64 angle = Math::pi_2 / block_size;
  c64 init = c64(::cos(angle), -::sin(angle));
  c64 wmul = init * init;
  c64 wmul2 = wmul * wmul;
  c64 wmul4 = wmul2 * wmul2;
  c64x2 wsmul = C64x2::uni(wmul);
  c64x2 wsmul4 = C64x2::uni(wmul4);

  i32 loop_len = block_size >> 1;
  i32 rem = loop_len & 7;
  for (i32 i = 0; i < n; i += block_size) {
    c64x2 ws0 = C64x2::set({1, 0}, init);
    c64x2 ws1 = C64x2::mul(ws0, wsmul);
    c64x2 ws2 = C64x2::mul(ws1, wsmul);
    c64x2 ws3 = C64x2::mul(ws2, wsmul);

    for (i32 j = 0; j < loop_len - rem; j += 8) {
      c64x2 u0 = C64x2::fromptr(array + i + j);
      c64x2 u1 = C64x2::fromptr(array + i + j + 2);
      c64x2 u2 = C64x2::fromptr(array + i + j + 4);
      c64x2 u3 = C64x2::fromptr(array + i + j + 6);

      c64x2 v0 = C64x2::fromptr(array + i + j + loop_len);
      c64x2 v1 = C64x2::fromptr(array + i + j + loop_len + 2);
      c64x2 v2 = C64x2::fromptr(array + i + j + loop_len + 4);
      c64x2 v3 = C64x2::fromptr(array + i + j + loop_len + 6);

      c64x2 tm0 = C64x2::mul(v0, ws0);
      c64x2 tm1 = C64x2::mul(v1, ws1);
      c64x2 tm2 = C64x2::mul(v2, ws2);
      c64x2 tm3 = C64x2::mul(v3, ws3);

      C64x2::storeptr(array + i + j, C64x2::add(u0, tm0));
      C64x2::storeptr(array + i + j + 2, C64x2::add(u1, tm1));
      C64x2::storeptr(array + i + j + 4, C64x2::add(u2, tm2));
      C64x2::storeptr(array + i + j + 6, C64x2::add(u3, tm3));

      C64x2::storeptr(array + i + j + loop_len, C64x2::sub(u0, tm0));
      C64x2::storeptr(array + i + j + 2 + loop_len, C64x2::sub(u1, tm1));
      C64x2::storeptr(array + i + j + 4 + loop_len, C64x2::sub(u2, tm2));
      C64x2::storeptr(array + i + j + 6 + loop_len, C64x2::sub(u3, tm3));

      ws0 = C64x2::mul(ws0, wsmul4);
      ws1 = C64x2::mul(ws1, wsmul4);
      ws2 = C64x2::mul(ws2, wsmul4);
      ws3 = C64x2::mul(ws3, wsmul4);
    }

    c64 buff[2];
    C64x2::storeptr(buff, ws0);
    c64 w = buff[0];

    for (i32 j = loop_len - rem; j < loop_len; ++j) {
      c64 u = array[i + j];
      c64 v = array[i + j + loop_len] * w;
      array[i + j] = u + v;
      array[i + j + loop_len] = u - v;
      w *= init;
    }
  }
}

// Initial
void fft_inplace(c64 *array, i32 n, i32 block_size) {
  if (block_size == 1) {
    merge_2_4(array, n);
    block_size <<= 2;
  }
  for (i32 operate_length = (block_size << 1); operate_length <= n;
       operate_length <<= 1) {
    fft_odd(array, n, operate_length);
  }
}

// Alternative: Uses merge_perfect_2n.
void fft_inplace_2(c64 *array, size_t n, size_t block) {
  if (block == 1) {
    merge_2_4(array, n);
    block <<= 2;
  }
  for (; block < n; block <<= 1) {
    merge_perfect_2n(array, n, block);
  }
}

/**
 * FFT inplace: using cached-blocks to help run the FFT faster.
 */
void fft_inplace_3(c64 *array, size_t n, size_t block) {
  if (block == 1) {
    merge_2_4(array, n);
    block <<= 2;
  }
  const size_t BLOCK = 8192;
  const size_t BLOCKED_FFT = BLOCK >= n ? (n >> 1) : BLOCK;
  const size_t LENGTH = BLOCKED_FFT << 1;

  // For just this once, we'll only perform block uptill BLOCKED_FFT
  // and combine the rest of it normally.
  for (size_t index = 0; index < n; index += LENGTH) {
    size_t b = block;
    for (; (b << 1) < BLOCKED_FFT; b <<= 2) {
      merge_perfect_2n_radix_4(array + index, LENGTH, b);
    }
    if (b < BLOCKED_FFT) {
      merge_perfect_2n(array + index, LENGTH, b);
    }
  }
  // Compute rest of it.
  block = BLOCKED_FFT;
  for (; (block << 1) < n; block <<= 2) {
    merge_perfect_2n_radix_4(array, n, block);
  }
  if (block < n) {
    merge_perfect_2n(array, n, block);
  }
}

void fft_inplace_naive(c64 *array, size_t n, size_t block) {
  constexpr double PI = 3.14159265358979323846;

  for (; block < n; block <<= 1) {
    size_t skip = block << 1;
    double angle = PI / static_cast<double>(block);
    c64 wm(std::cos(angle), -std::sin(angle));

    for (size_t b = 0; b < n; b += skip) {
      c64 w(1.0, 0.0);

      for (size_t index = 0; index < block; ++index) {
        c64 u = array[b + index];
        c64 t = w * array[b + index + block];

        array[b + index] = u + t;
        array[b + index + block] = u - t;

        w *= wm;
      }
    }
  }
}

#endif
