#pragma once
#ifndef _MAT_MULTIPLY_DOUBLE_HPP_
#define _MAT_MULTIPLY_DOUBLE_HPP_

#include <immintrin.h>

#include "../../../utility/alloc.hpp"
#include "../../../utility/simd.hpp"

// KBLOCK_SIZE.
constexpr size_t KBLOCK_SIZE = 32;
constexpr size_t IBLOCK_SIZE = 64;
constexpr size_t JBLOCK_SIZE = 128;

// Multiply 6x8.
// Probably won't need to unroll the loop
static inline void mul_6x8(double *a, double *b, double *c, size_t m, size_t n,
                           size_t p, size_t i, size_t j, size_t kstart,
                           size_t kend) {
  __m256d ans0 = _mm256_setzero_pd();
  __m256d ans1 = _mm256_setzero_pd();
  __m256d ans2 = _mm256_setzero_pd();
  __m256d ans3 = _mm256_setzero_pd();
  __m256d ans4 = _mm256_setzero_pd();
  __m256d ans5 = _mm256_setzero_pd();

  __m256d ans01 = _mm256_setzero_pd();
  __m256d ans11 = _mm256_setzero_pd();
  __m256d ans21 = _mm256_setzero_pd();
  __m256d ans31 = _mm256_setzero_pd();
  __m256d ans41 = _mm256_setzero_pd();
  __m256d ans51 = _mm256_setzero_pd();

  for (size_t k = kstart; k < kend; ++k) {
    __m256d avec0 = _mm256_set1_pd(a[i * n + k]);
    __m256d avec1 = _mm256_set1_pd(a[(i + 1) * n + k]);
    __m256d avec2 = _mm256_set1_pd(a[(i + 2) * n + k]);
    __m256d avec3 = _mm256_set1_pd(a[(i + 3) * n + k]);
    __m256d avec4 = _mm256_set1_pd(a[(i + 4) * n + k]);
    __m256d avec5 = _mm256_set1_pd(a[(i + 5) * n + k]);

    __m256d bvec0 = _mm256_loadu_pd(b + (k * p) + j);
    __m256d bvec1 = _mm256_loadu_pd(b + (k * p) + j + 4);

    ans0 = _mm256_fmadd_pd(avec0, bvec0, ans0);
    ans1 = _mm256_fmadd_pd(avec1, bvec0, ans1);
    ans2 = _mm256_fmadd_pd(avec2, bvec0, ans2);
    ans3 = _mm256_fmadd_pd(avec3, bvec0, ans3);
    ans4 = _mm256_fmadd_pd(avec4, bvec0, ans4);
    ans5 = _mm256_fmadd_pd(avec5, bvec0, ans5);

    ans01 = _mm256_fmadd_pd(avec0, bvec1, ans01);
    ans11 = _mm256_fmadd_pd(avec1, bvec1, ans11);
    ans21 = _mm256_fmadd_pd(avec2, bvec1, ans21);
    ans31 = _mm256_fmadd_pd(avec3, bvec1, ans31);
    ans41 = _mm256_fmadd_pd(avec4, bvec1, ans41);
    ans51 = _mm256_fmadd_pd(avec5, bvec1, ans51);
  }
  __m256d vec0 = _mm256_loadu_pd(c + (i * p) + j);
  __m256d vec1 = _mm256_loadu_pd(c + ((i + 1) * p) + j);
  __m256d vec2 = _mm256_loadu_pd(c + ((i + 2) * p) + j);
  __m256d vec3 = _mm256_loadu_pd(c + ((i + 3) * p) + j);
  __m256d vec4 = _mm256_loadu_pd(c + ((i + 4) * p) + j);
  __m256d vec5 = _mm256_loadu_pd(c + ((i + 5) * p) + j);

  __m256d vec01 = _mm256_loadu_pd(c + (i * p) + j + 4);
  __m256d vec11 = _mm256_loadu_pd(c + ((i + 1) * p) + j + 4);
  __m256d vec21 = _mm256_loadu_pd(c + ((i + 2) * p) + j + 4);
  __m256d vec31 = _mm256_loadu_pd(c + ((i + 3) * p) + j + 4);
  __m256d vec41 = _mm256_loadu_pd(c + ((i + 4) * p) + j + 4);
  __m256d vec51 = _mm256_loadu_pd(c + ((i + 5) * p) + j + 4);

  _mm256_storeu_pd(c + (i * p) + j, _mm256_add_pd(ans0, vec0));
  _mm256_storeu_pd(c + ((i + 1) * p) + j, _mm256_add_pd(ans1, vec1));
  _mm256_storeu_pd(c + ((i + 2) * p) + j, _mm256_add_pd(ans2, vec2));
  _mm256_storeu_pd(c + ((i + 3) * p) + j, _mm256_add_pd(ans3, vec3));
  _mm256_storeu_pd(c + ((i + 4) * p) + j, _mm256_add_pd(ans4, vec4));
  _mm256_storeu_pd(c + ((i + 5) * p) + j, _mm256_add_pd(ans5, vec5));

  _mm256_storeu_pd(c + (i * p) + j + 4, _mm256_add_pd(ans01, vec01));
  _mm256_storeu_pd(c + ((i + 1) * p) + j + 4, _mm256_add_pd(ans11, vec11));
  _mm256_storeu_pd(c + ((i + 2) * p) + j + 4, _mm256_add_pd(ans21, vec21));
  _mm256_storeu_pd(c + ((i + 3) * p) + j + 4, _mm256_add_pd(ans31, vec31));
  _mm256_storeu_pd(c + ((i + 4) * p) + j + 4, _mm256_add_pd(ans41, vec41));
  _mm256_storeu_pd(c + ((i + 5) * p) + j + 4, _mm256_add_pd(ans51, vec51));
}

// Multiply 5x8.
// Probably won't need to unroll the loop
static inline void mul_5x8(double *a, double *b, double *c, size_t m, size_t n,
                           size_t p, size_t i, size_t j, size_t kstart,
                           size_t kend) {
  __m256d ans0 = _mm256_setzero_pd();
  __m256d ans1 = _mm256_setzero_pd();
  __m256d ans2 = _mm256_setzero_pd();
  __m256d ans3 = _mm256_setzero_pd();
  __m256d ans4 = _mm256_setzero_pd();

  __m256d ans01 = _mm256_setzero_pd();
  __m256d ans11 = _mm256_setzero_pd();
  __m256d ans21 = _mm256_setzero_pd();
  __m256d ans31 = _mm256_setzero_pd();
  __m256d ans41 = _mm256_setzero_pd();

  for (size_t k = kstart; k < kend; ++k) {
    __m256d avec0 = _mm256_set1_pd(a[i * n + k]);
    __m256d avec1 = _mm256_set1_pd(a[(i + 1) * n + k]);
    __m256d avec2 = _mm256_set1_pd(a[(i + 2) * n + k]);
    __m256d avec3 = _mm256_set1_pd(a[(i + 3) * n + k]);
    __m256d avec4 = _mm256_set1_pd(a[(i + 4) * n + k]);

    __m256d bvec0 = _mm256_loadu_pd(b + (k * p) + j);
    __m256d bvec1 = _mm256_loadu_pd(b + (k * p) + j + 4);

    ans0 = _mm256_fmadd_pd(avec0, bvec0, ans0);
    ans1 = _mm256_fmadd_pd(avec1, bvec0, ans1);
    ans2 = _mm256_fmadd_pd(avec2, bvec0, ans2);
    ans3 = _mm256_fmadd_pd(avec3, bvec0, ans3);
    ans4 = _mm256_fmadd_pd(avec4, bvec0, ans4);

    ans01 = _mm256_fmadd_pd(avec0, bvec1, ans01);
    ans11 = _mm256_fmadd_pd(avec1, bvec1, ans11);
    ans21 = _mm256_fmadd_pd(avec2, bvec1, ans21);
    ans31 = _mm256_fmadd_pd(avec3, bvec1, ans31);
    ans41 = _mm256_fmadd_pd(avec4, bvec1, ans41);
  }
  __m256d vec0 = _mm256_loadu_pd(c + (i * p) + j);
  __m256d vec1 = _mm256_loadu_pd(c + ((i + 1) * p) + j);
  __m256d vec2 = _mm256_loadu_pd(c + ((i + 2) * p) + j);
  __m256d vec3 = _mm256_loadu_pd(c + ((i + 3) * p) + j);
  __m256d vec4 = _mm256_loadu_pd(c + ((i + 4) * p) + j);

  __m256d vec01 = _mm256_loadu_pd(c + (i * p) + j + 4);
  __m256d vec11 = _mm256_loadu_pd(c + ((i + 1) * p) + j + 4);
  __m256d vec21 = _mm256_loadu_pd(c + ((i + 2) * p) + j + 4);
  __m256d vec31 = _mm256_loadu_pd(c + ((i + 3) * p) + j + 4);
  __m256d vec41 = _mm256_loadu_pd(c + ((i + 4) * p) + j + 4);

  _mm256_storeu_pd(c + (i * p) + j, _mm256_add_pd(ans0, vec0));
  _mm256_storeu_pd(c + ((i + 1) * p) + j, _mm256_add_pd(ans1, vec1));
  _mm256_storeu_pd(c + ((i + 2) * p) + j, _mm256_add_pd(ans2, vec2));
  _mm256_storeu_pd(c + ((i + 3) * p) + j, _mm256_add_pd(ans3, vec3));
  _mm256_storeu_pd(c + ((i + 4) * p) + j, _mm256_add_pd(ans4, vec4));

  _mm256_storeu_pd(c + (i * p) + j + 4, _mm256_add_pd(ans01, vec01));
  _mm256_storeu_pd(c + ((i + 1) * p) + j + 4, _mm256_add_pd(ans11, vec11));
  _mm256_storeu_pd(c + ((i + 2) * p) + j + 4, _mm256_add_pd(ans21, vec21));
  _mm256_storeu_pd(c + ((i + 3) * p) + j + 4, _mm256_add_pd(ans31, vec31));
  _mm256_storeu_pd(c + ((i + 4) * p) + j + 4, _mm256_add_pd(ans41, vec41));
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

// Multiply 2x8.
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
 * @param a double array (m * n).
 * @param b double array (n * p).
 * @param c resultant (should be preallocated m * p)
 */
void matmul_double(double *a, double *b, double *c, const size_t m,
                   const size_t n, const size_t p) {
  // TODO: Perform different kernel comparison.
  constexpr size_t ISTRIDE = 4;
  constexpr size_t JSTRIDE = 8;

  const size_t i_stride_rem = m % ISTRIDE;
  const size_t j_stride_rem = p % JSTRIDE;

  for (size_t block_k = 0; block_k < n; block_k += KBLOCK_SIZE) {
    const size_t kstart = block_k;
    const size_t kend = (block_k + KBLOCK_SIZE) > n ? n : block_k + KBLOCK_SIZE;
    // TODO: Remainders of i and j.
    size_t i = 0;
    for (; i < m - i_stride_rem; i += ISTRIDE) {
      size_t j = 0;
      for (; j < p - j_stride_rem; j += JSTRIDE) {
        mul_4x8(a, b, c, m, n, p, i, j, kstart, kend);
      }

      // Remainders of j
      // Note that i is still multiple of 4.
      for (; j < p; ++j) {
        for (size_t k = kstart; k < kend; ++k) {
          c[i * p + j] += a[i * n + k] * b[k * p + j];
          c[(i + 1) * p + j] += a[(i + 1) * n + k] * b[k * p + j];
          c[(i + 2) * p + j] += a[(i + 2) * n + k] * b[k * p + j];
          c[(i + 3) * p + j] += a[(i + 3) * n + k] * b[k * p + j];
          // c[(i + 4) * p + j] += a[(i + 4) * n + k] * b[k * p + j];
          // c[(i + 5) * p + j] += a[(i + 5) * n + k] * b[k * p + j];
        }
      }
    }

    // Remainders of i
    size_t j = 0;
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
    // case 4:
    //   for (; j < p - j_stride_rem; j += JSTRIDE) {
    //     mul_4x8(a, b, c, m, n, p, i, j, kstart, kend);
    //   }
    //   break;
    // case 5:
    //   for (; j < p - j_stride_rem; j += JSTRIDE) {
    //     mul_5x8(a, b, c, m, n, p, i, j, kstart, kend);
    //   }
    //   break;
    default:
      break;
    }
    for (; i < m; ++i) {
      for (j = p - j_stride_rem; j < p; ++j) {
        for (size_t k = kstart; k < kend; ++k) {
          c[i * p + j] += a[i * n + k] * b[k * p + j];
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
        c[i * n + j] += a[i * n + k] * b[k * n + j];
      }
    }
  }
}

/**
 * @brief Multiply two matrices A and transposed B matrix
 * This is a single-thread operation.
 * @param a matrix A
 * @param tb Transposed matrix B
 * @param m first axis of A
 * @param n second axis of A | first axis of B
 * @param p second axis of B
 * @returns third array containing result of matmul
 */
void mul_st(f64 *a, f64 *tb, f64 *c, i32 m, i32 n, i32 p) {
  size_t rem = (m * p) & 3;

  constexpr size_t block_size = 32;
  const size_t remainder_cols = p & 3;
  const size_t remainder_rows = m & 3;
  const size_t remainder_vec = n & 15;
  // Compute block by block
  for (size_t iblock = 0; iblock < m - remainder_rows; iblock += block_size) {
    // This will compute c tile by tile
    size_t ibound = std::min(iblock + block_size, m - remainder_rows);

    for (size_t jblock = 0; jblock < p - remainder_cols; jblock += block_size) {
      // now compute inner block_size x block_size matrices
      size_t jbound = std::min(jblock + block_size, p - remainder_cols);
      // Compute
      for (size_t i = iblock; i < ibound; i += 4) {
        // Process 4 values at a time
        for (size_t j = jblock; j < jbound; j += 4) {
          // Accumulator:
          // we compute 4x4 matrix at a time
          f64x4 acc00 = f64x4::def();
          f64x4 acc01 = f64x4::def();
          f64x4 acc02 = f64x4::def();
          f64x4 acc03 = f64x4::def();

          f64x4 acc10 = f64x4::def();
          f64x4 acc11 = f64x4::def();
          f64x4 acc12 = f64x4::def();
          f64x4 acc13 = f64x4::def();

          f64x4 acc20 = f64x4::def();
          f64x4 acc21 = f64x4::def();
          f64x4 acc22 = f64x4::def();
          f64x4 acc23 = f64x4::def();

          f64x4 acc30 = f64x4::def();
          f64x4 acc31 = f64x4::def();
          f64x4 acc32 = f64x4::def();
          f64x4 acc33 = f64x4::def();

          // Loop over second axis of A and first axis of B
          // Processing 4 values at a time, loop unrolled by 4,
          // we get
          for (size_t k = 0; k < n - remainder_vec; k += 16) {
            auto bvec00 = f64x4(tb + (j * n + k));
            auto bvec01 = f64x4(tb + (j * n + k + 4));
            auto bvec02 = f64x4(tb + (j * n + k + 8));
            auto bvec03 = f64x4(tb + (j * n + k + 12));

            auto bvec10 = f64x4(tb + ((j + 1) * n + k));
            auto bvec11 = f64x4(tb + ((j + 1) * n + k + 4));
            auto bvec12 = f64x4(tb + ((j + 1) * n + k + 8));
            auto bvec13 = f64x4(tb + ((j + 1) * n + k + 12));

            auto bvec20 = f64x4(tb + ((j + 2) * n + k));
            auto bvec21 = f64x4(tb + ((j + 2) * n + k + 4));
            auto bvec22 = f64x4(tb + ((j + 2) * n + k + 8));
            auto bvec23 = f64x4(tb + ((j + 2) * n + k + 12));

            auto bvec30 = f64x4(tb + ((j + 3) * n + k));
            auto bvec31 = f64x4(tb + ((j + 3) * n + k + 4));
            auto bvec32 = f64x4(tb + ((j + 3) * n + k + 8));
            auto bvec33 = f64x4(tb + ((j + 3) * n + k + 12));

            auto avec0 = f64x4(a + (i * n + k));
            auto avec1 = f64x4(a + (i * n + k + 4));
            auto avec2 = f64x4(a + (i * n + k + 8));
            auto avec3 = f64x4(a + (i * n + k + 12));

            acc00 += avec0 * bvec00;
            acc01 += avec0 * bvec10;
            acc02 += avec0 * bvec20;
            acc03 += avec0 * bvec30;

            acc00 += avec1 * bvec01;
            acc01 += avec1 * bvec11;
            acc02 += avec1 * bvec21;
            acc03 += avec1 * bvec31;

            acc00 += avec2 * bvec02;
            acc01 += avec2 * bvec12;
            acc02 += avec2 * bvec22;
            acc03 += avec2 * bvec32;

            acc00 += avec3 * bvec03;
            acc01 += avec3 * bvec13;
            acc02 += avec3 * bvec23;
            acc03 += avec3 * bvec33;

            /////////////////////////////////////////////////////////////////

            avec0 = f64x4(a + ((i + 1) * n + k));
            avec1 = f64x4(a + ((i + 1) * n + k + 4));
            avec2 = f64x4(a + ((i + 1) * n + k + 8));
            avec3 = f64x4(a + ((i + 1) * n + k + 12));

            acc10 += avec0 * bvec00;
            acc11 += avec0 * bvec10;
            acc12 += avec0 * bvec20;
            acc13 += avec0 * bvec30;

            acc10 += avec1 * bvec01;
            acc11 += avec1 * bvec11;
            acc12 += avec1 * bvec21;
            acc13 += avec1 * bvec31;

            acc10 += avec2 * bvec02;
            acc11 += avec2 * bvec12;
            acc12 += avec2 * bvec22;
            acc13 += avec2 * bvec32;

            acc10 += avec3 * bvec03;
            acc11 += avec3 * bvec13;
            acc12 += avec3 * bvec23;
            acc13 += avec3 * bvec33;

            ///////////////////////////////////////////////////////////////////

            avec0 = f64x4(a + ((i + 2) * n + k));
            avec1 = f64x4(a + ((i + 2) * n + k + 4));
            avec2 = f64x4(a + ((i + 2) * n + k + 8));
            avec3 = f64x4(a + ((i + 2) * n + k + 12));

            acc20 += avec0 * bvec00;
            acc21 += avec0 * bvec10;
            acc22 += avec0 * bvec20;
            acc23 += avec0 * bvec30;

            acc20 += avec1 * bvec01;
            acc21 += avec1 * bvec11;
            acc22 += avec1 * bvec21;
            acc23 += avec1 * bvec31;

            acc20 += avec2 * bvec02;
            acc21 += avec2 * bvec12;
            acc22 += avec2 * bvec22;
            acc23 += avec2 * bvec32;

            acc20 += avec3 * bvec03;
            acc21 += avec3 * bvec13;
            acc22 += avec3 * bvec23;
            acc23 += avec3 * bvec33;

            /////////////////////////////////////////////////////////////

            avec0 = f64x4(a + ((i + 3) * n + k));
            avec1 = f64x4(a + ((i + 3) * n + k + 4));
            avec2 = f64x4(a + ((i + 3) * n + k + 8));
            avec3 = f64x4(a + ((i + 3) * n + k + 12));

            acc30 += avec0 * bvec00;
            acc31 += avec0 * bvec10;
            acc32 += avec0 * bvec20;
            acc33 += avec0 * bvec30;

            acc30 += avec1 * bvec01;
            acc31 += avec1 * bvec11;
            acc32 += avec1 * bvec21;
            acc33 += avec1 * bvec31;

            acc30 += avec2 * bvec02;
            acc31 += avec2 * bvec12;
            acc32 += avec2 * bvec22;
            acc33 += avec2 * bvec32;

            acc30 += avec3 * bvec03;
            acc31 += avec3 * bvec13;
            acc32 += avec3 * bvec23;
            acc33 += avec3 * bvec33;
          }

          for (size_t k = n - remainder_vec; k < n; ++k) {
            const auto tb0 = tb[j * n + k], tb1 = tb[(j + 1) * n + k],
                       tb2 = tb[(j + 2) * n + k], tb3 = tb[(j + 3) * n + k];
            const auto a0 = a[i * n + k], a1 = a[(i + 1) * n + k],
                       a2 = a[(i + 2) * n + k], a3 = a[(i + 3) * n + k];

            c[i * p + j] += a0 * tb0;
            c[i * p + j + 1] += a0 * tb1;
            c[i * p + j + 2] += a0 * tb2;
            c[i * p + j + 3] += a0 * tb3;

            c[(i + 1) * p + j] += a1 * tb0;
            c[(i + 1) * p + j + 1] += a1 * tb1;
            c[(i + 1) * p + j + 2] += a1 * tb2;
            c[(i + 1) * p + j + 3] += a1 * tb3;

            c[(i + 2) * p + j] += a2 * tb0;
            c[(i + 2) * p + j + 1] += a2 * tb1;
            c[(i + 2) * p + j + 2] += a2 * tb2;
            c[(i + 2) * p + j + 3] += a2 * tb3;

            c[(i + 3) * p + j] += a3 * tb0;
            c[(i + 3) * p + j + 1] += a3 * tb1;
            c[(i + 3) * p + j + 2] += a3 * tb2;
            c[(i + 3) * p + j + 3] += a3 * tb3;
          }

          c[i * p + j] += acc00.reduce_sum();
          c[i * p + j + 1] += acc01.reduce_sum();
          c[i * p + j + 2] += acc02.reduce_sum();
          c[i * p + j + 3] += acc03.reduce_sum();

          c[(i + 1) * p + j] += acc10.reduce_sum();
          c[(i + 1) * p + j + 1] += acc11.reduce_sum();
          c[(i + 1) * p + j + 2] += acc12.reduce_sum();
          c[(i + 1) * p + j + 3] += acc13.reduce_sum();

          c[(i + 2) * p + j] += acc20.reduce_sum();
          c[(i + 2) * p + j + 1] += acc21.reduce_sum();
          c[(i + 2) * p + j + 2] += acc22.reduce_sum();
          c[(i + 2) * p + j + 3] += acc23.reduce_sum();

          c[(i + 3) * p + j] += acc30.reduce_sum();
          c[(i + 3) * p + j + 1] += acc31.reduce_sum();
          c[(i + 3) * p + j + 2] += acc32.reduce_sum();
          c[(i + 3) * p + j + 3] += acc33.reduce_sum();
        }
        for (size_t j = p - remainder_cols; j < p; ++j) {
          f64 ans0 = 0, ans1 = 0, ans2 = 0, ans3 = 0;
          for (size_t k = 0; k < n; ++k) {
            f64 tbv = tb[j * n + k];
            ans0 += a[i * n + k] * tbv;
            ans1 += a[(i + 1) * n + k] * tbv;
            ans2 += a[(i + 2) * n + k] * tbv;
            ans3 += a[(i + 3) * n + k] * tbv;
          }
          c[i * p + j] += ans0;
          c[(i + 1) * p + j] += ans1;
          c[(i + 2) * p + j] += ans2;
          c[(i + 3) * p + j] += ans3;
        }
      }
    }
  }
  for (size_t i = m - remainder_rows; i < m; ++i) {
    for (size_t j = 0; j < p; ++j) {
      f64 ans = 0;
      for (size_t k = 0; k < n; ++k) {
        ans += a[i * n + k] * tb[j * n + k];
      }
      c[i * p + j] = ans;
    }
  }
}

#endif
