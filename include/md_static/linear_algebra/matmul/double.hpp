#pragma once
#ifndef _MAT_MULTIPLY_DOUBLE_HPP_
#define _MAT_MULTIPLY_DOUBLE_HPP_

#include <immintrin.h>

#include "../../../utility/alloc.hpp"
#include "../../../utility/simd.hpp"

// KBLOCK_SIZE.
constexpr size_t KBLOCK_SIZE = 32;
constexpr size_t JBLOCK_SIZE = 256;
constexpr size_t IBLOCK_SIZE = 128;

constexpr bool is_stride_even(size_t block, size_t stride) {
  return block % stride == 0;
}

// Multiply 4x8.
// Probably won't need to unroll the loop
static inline void mul_4x8(double *a, double *b, double *c, size_t m, size_t n,
                           size_t p, size_t i, size_t j, size_t kstart,
                           size_t kend) {
  __m256d ans0 = _mm256_setzero_pd();
  __m256d ans1 = _mm256_setzero_pd();
  __m256d ans2 = _mm256_setzero_pd();
  __m256d ans3 = _mm256_setzero_pd();

  __m256d ans01 = _mm256_setzero_pd();
  __m256d ans11 = _mm256_setzero_pd();
  __m256d ans21 = _mm256_setzero_pd();
  __m256d ans31 = _mm256_setzero_pd();

  for (size_t k = kstart; k < kend; ++k) {
    __m256d avec0 = _mm256_set1_pd(a[i * n + k]);
    __m256d avec1 = _mm256_set1_pd(a[(i + 1) * n + k]);
    __m256d avec2 = _mm256_set1_pd(a[(i + 2) * n + k]);
    __m256d avec3 = _mm256_set1_pd(a[(i + 3) * n + k]);

    __m256d bvec0 = _mm256_loadu_pd(b + (k * p) + j);
    __m256d bvec1 = _mm256_loadu_pd(b + (k * p) + j + 4);

    ans0 = _mm256_fmadd_pd(avec0, bvec0, ans0);
    ans1 = _mm256_fmadd_pd(avec1, bvec0, ans1);
    ans2 = _mm256_fmadd_pd(avec2, bvec0, ans2);
    ans3 = _mm256_fmadd_pd(avec3, bvec0, ans3);

    ans01 = _mm256_fmadd_pd(avec0, bvec1, ans01);
    ans11 = _mm256_fmadd_pd(avec1, bvec1, ans11);
    ans21 = _mm256_fmadd_pd(avec2, bvec1, ans21);
    ans31 = _mm256_fmadd_pd(avec3, bvec1, ans31);
  }
  __m256d vec0 = _mm256_loadu_pd(c + (i * p) + j);
  __m256d vec1 = _mm256_loadu_pd(c + ((i + 1) * p) + j);
  __m256d vec2 = _mm256_loadu_pd(c + ((i + 2) * p) + j);
  __m256d vec3 = _mm256_loadu_pd(c + ((i + 3) * p) + j);

  __m256d vec01 = _mm256_loadu_pd(c + (i * p) + j + 4);
  __m256d vec11 = _mm256_loadu_pd(c + ((i + 1) * p) + j + 4);
  __m256d vec21 = _mm256_loadu_pd(c + ((i + 2) * p) + j + 4);
  __m256d vec31 = _mm256_loadu_pd(c + ((i + 3) * p) + j + 4);

  _mm256_storeu_pd(c + (i * p) + j, _mm256_add_pd(ans0, vec0));
  _mm256_storeu_pd(c + ((i + 1) * p) + j, _mm256_add_pd(ans1, vec1));
  _mm256_storeu_pd(c + ((i + 2) * p) + j, _mm256_add_pd(ans2, vec2));
  _mm256_storeu_pd(c + ((i + 3) * p) + j, _mm256_add_pd(ans3, vec3));

  _mm256_storeu_pd(c + (i * p) + j + 4, _mm256_add_pd(ans01, vec01));
  _mm256_storeu_pd(c + ((i + 1) * p) + j + 4, _mm256_add_pd(ans11, vec11));
  _mm256_storeu_pd(c + ((i + 2) * p) + j + 4, _mm256_add_pd(ans21, vec21));
  _mm256_storeu_pd(c + ((i + 3) * p) + j + 4, _mm256_add_pd(ans31, vec31));
}

// Multiply 2x8.
static inline void mul_2x8(double *a, double *b, double *c, size_t m, size_t n,
                           size_t p, size_t i, size_t j, size_t kstart,
                           size_t kend) {
  __m256d ans0 = _mm256_setzero_pd();
  __m256d ans1 = _mm256_setzero_pd();

  __m256d ans01 = _mm256_setzero_pd();
  __m256d ans11 = _mm256_setzero_pd();

  for (size_t k = kstart; k < kend; ++k) {
    __m256d avec0 = _mm256_set1_pd(a[i * n + k]);
    __m256d avec1 = _mm256_set1_pd(a[(i + 1) * n + k]);

    __m256d bvec0 = _mm256_loadu_pd(b + (k * p) + j);
    __m256d bvec1 = _mm256_loadu_pd(b + (k * p) + j + 4);

    ans0 = _mm256_fmadd_pd(avec0, bvec0, ans0);
    ans1 = _mm256_fmadd_pd(avec1, bvec0, ans1);

    ans01 = _mm256_fmadd_pd(avec0, bvec1, ans01);
    ans11 = _mm256_fmadd_pd(avec1, bvec1, ans11);
  }
  __m256d vec0 = _mm256_loadu_pd(c + (i * p) + j);
  __m256d vec1 = _mm256_loadu_pd(c + ((i + 1) * p) + j);

  __m256d vec01 = _mm256_loadu_pd(c + (i * p) + j + 4);
  __m256d vec11 = _mm256_loadu_pd(c + ((i + 1) * p) + j + 4);

  _mm256_storeu_pd(c + (i * p) + j, _mm256_add_pd(ans0, vec0));
  _mm256_storeu_pd(c + ((i + 1) * p) + j, _mm256_add_pd(ans1, vec1));

  _mm256_storeu_pd(c + (i * p) + j + 4, _mm256_add_pd(ans01, vec01));
  _mm256_storeu_pd(c + ((i + 1) * p) + j + 4, _mm256_add_pd(ans11, vec11));
}

// Multiply 1x8.
static inline void mul_1x8(double *a, double *b, double *c, size_t m, size_t n,
                           size_t p, size_t i, size_t j, size_t kstart,
                           size_t kend) {
  __m256d ans0 = _mm256_setzero_pd();

  __m256d ans01 = _mm256_setzero_pd();

  for (size_t k = kstart; k < kend; ++k) {
    __m256d avec0 = _mm256_set1_pd(a[i * n + k]);

    __m256d bvec0 = _mm256_loadu_pd(b + (k * p) + j);
    __m256d bvec1 = _mm256_loadu_pd(b + (k * p) + j + 4);

    ans0 = _mm256_fmadd_pd(avec0, bvec0, ans0);
    ans01 = _mm256_fmadd_pd(avec0, bvec1, ans01);
  }
  __m256d vec0 = _mm256_loadu_pd(c + (i * p) + j);
  __m256d vec01 = _mm256_loadu_pd(c + (i * p) + j + 4);

  _mm256_storeu_pd(c + (i * p) + j, _mm256_add_pd(ans0, vec0));
  _mm256_storeu_pd(c + (i * p) + j + 4, _mm256_add_pd(ans01, vec01));
}

// Multiply 3x8.
static inline void mul_3x8(double *a, double *b, double *c, size_t m, size_t n,
                           size_t p, size_t i, size_t j, size_t kstart,
                           size_t kend) {
  __m256d ans0 = _mm256_setzero_pd();
  __m256d ans1 = _mm256_setzero_pd();
  __m256d ans2 = _mm256_setzero_pd();

  __m256d ans01 = _mm256_setzero_pd();
  __m256d ans11 = _mm256_setzero_pd();
  __m256d ans21 = _mm256_setzero_pd();

  for (size_t k = kstart; k < kend; ++k) {
    __m256d avec0 = _mm256_set1_pd(a[i * n + k]);
    __m256d avec1 = _mm256_set1_pd(a[(i + 1) * n + k]);
    __m256d avec2 = _mm256_set1_pd(a[(i + 2) * n + k]);

    __m256d bvec0 = _mm256_loadu_pd(b + (k * p) + j);
    __m256d bvec1 = _mm256_loadu_pd(b + (k * p) + j + 4);

    ans0 = _mm256_fmadd_pd(avec0, bvec0, ans0);
    ans1 = _mm256_fmadd_pd(avec1, bvec0, ans1);
    ans2 = _mm256_fmadd_pd(avec2, bvec0, ans2);

    ans01 = _mm256_fmadd_pd(avec0, bvec1, ans01);
    ans11 = _mm256_fmadd_pd(avec1, bvec1, ans11);
    ans21 = _mm256_fmadd_pd(avec2, bvec1, ans21);
  }
  __m256d vec0 = _mm256_loadu_pd(c + (i * p) + j);
  __m256d vec1 = _mm256_loadu_pd(c + ((i + 1) * p) + j);
  __m256d vec2 = _mm256_loadu_pd(c + ((i + 2) * p) + j);

  __m256d vec01 = _mm256_loadu_pd(c + (i * p) + j + 4);
  __m256d vec11 = _mm256_loadu_pd(c + ((i + 1) * p) + j + 4);
  __m256d vec21 = _mm256_loadu_pd(c + ((i + 2) * p) + j + 4);

  _mm256_storeu_pd(c + (i * p) + j, _mm256_add_pd(ans0, vec0));
  _mm256_storeu_pd(c + ((i + 1) * p) + j, _mm256_add_pd(ans1, vec1));
  _mm256_storeu_pd(c + ((i + 2) * p) + j, _mm256_add_pd(ans2, vec2));

  _mm256_storeu_pd(c + (i * p) + j + 4, _mm256_add_pd(ans01, vec01));
  _mm256_storeu_pd(c + ((i + 1) * p) + j + 4, _mm256_add_pd(ans11, vec11));
  _mm256_storeu_pd(c + ((i + 2) * p) + j + 4, _mm256_add_pd(ans21, vec21));
}

/**
 * @brief A faster attempt at matmul-ling.
 * Note: This currently takes 32 as a block size, and the
 * algorithm assumes size of power of 2. But we'll improve on this.
 *
 * TODO: Change strategy based on size.
 *
 * @param a double array (m * n).
 * @param b double array (n * p).
 * @param c resultant (should be preallocated m * p)
 */
void matmul_double(double *a, double *b, double *c, const size_t m,
                   const size_t n, const size_t p) {
  // For now, we keep IBLOCKSIZE and JBLOCKSIZE multiple of their strides.
  constexpr size_t ISTRIDE = 4;
  constexpr size_t JSTRIDE = 8;

  if constexpr (!is_stride_even(IBLOCK_SIZE, ISTRIDE)) {
    return;
  }

  if constexpr (!is_stride_even(JBLOCK_SIZE, JSTRIDE)) {
    return;
  }

  const size_t i_stride_rem = m % ISTRIDE;
  const size_t j_stride_rem = p % JSTRIDE;

  for (size_t block_i = 0; block_i < m; block_i += IBLOCK_SIZE) {
    const size_t istart = block_i;
    const size_t iend = std::min(m - i_stride_rem, block_i + IBLOCK_SIZE);

    // BLOCK doesn't matter probably unless the array is too big.
    for (size_t block_j = 0; block_j < p; block_j += JBLOCK_SIZE) {
      const size_t jstart = block_j;
      const size_t jend = std::min(p - j_stride_rem, block_j + JBLOCK_SIZE);

      for (size_t block_k = 0; block_k < n; block_k += KBLOCK_SIZE) {
        const size_t kstart = block_k;
        const size_t kend = std::min(n, block_k + KBLOCK_SIZE);

        // TODO: Remainders of i and j.
        size_t i = istart;
        for (; i < iend; i += ISTRIDE) {
          size_t j = jstart;
          for (; j < jend; j += JSTRIDE) {
            mul_4x8(a, b, c, m, n, p, i, j, kstart, kend);
          }

          if (jend == p - j_stride_rem) {
            // Remainders of j
            // Note that i is still multiple of 4.
            for (; j < p; ++j) {
              for (size_t k = kstart; k < kend; ++k) {
                c[i * p + j] += a[i * n + k] * b[k * p + j];
                c[(i + 1) * p + j] += a[(i + 1) * n + k] * b[k * p + j];
                c[(i + 2) * p + j] += a[(i + 2) * n + k] * b[k * p + j];
                c[(i + 3) * p + j] += a[(i + 3) * n + k] * b[k * p + j];
              }
            }
          }
        }

        // Remainders of i
        size_t j = jstart;
        // Remaining tail of i. Process them
        if (iend == m - i_stride_rem) {
          switch (i_stride_rem) {
          case 1:
            for (; j < p - j_stride_rem; j += JSTRIDE) {
              mul_1x8(a, b, c, m, n, p, i, j, kstart, kend);
            }
            break;
          case 2:
            for (; j < p - j_stride_rem; j += JSTRIDE) {
              mul_2x8(a, b, c, m, n, p, i, j, kstart, kend);
            }
            break;
          case 3:
            for (; j < p - j_stride_rem; j += JSTRIDE) {
              mul_3x8(a, b, c, m, n, p, i, j, kstart, kend);
            }
            break;
          default:
            break;
          }
          // Remainder of j
          if (jend == p - j_stride_rem) {
            for (; i < m; ++i) {
              for (j = p - j_stride_rem; j < p; ++j) {
                for (size_t k = kstart; k < kend; ++k) {
                  c[i * p + j] += a[i * n + k] * b[k * p + j];
                }
              }
            }
          }
        }
      }
    }
  }
}

/**
 * @brief This is used as a base for reference and equality between high
 * perf matrix multiplication.
 *
 * For arbitrary types, we can leverage this for generic types to very good
 * extent.
 */
void matmul_naive(double *a, double *b, double *c, const size_t m,
                  const size_t n, const size_t p) {
  for (size_t i = 0; i < m; ++i) {
    for (size_t k = 0; k < n; ++k) {
      for (size_t j = 0; j < p; ++j) {
        c[i * p + j] += a[i * n + k] * b[k * p + j];
      }
    }
  }
}

#endif
