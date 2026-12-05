#pragma once
#ifndef _MAT_MULTIPLY_DOUBLE_MT_HPP_
#define _MAT_MULTIPLY_DOUBLE_MT_HPP_

#include <immintrin.h>

#include <thread>
#include <vector>

#include "../../../utility/alloc.hpp"
#include "../../../utility/simd.hpp"
#include "../../md_static_array/md_static_array.hpp"

constexpr size_t KERNEL_SIZE = 32;
constexpr size_t KERNEL_MAT_SIZE = KERNEL_SIZE * KERNEL_SIZE;

/**
 * @details For now, we consider the size to be 32x32x3.
 * 32x32 for a, next 32x32 for b and rest for c.
 * These should reside
 * Note that the onus of handling correct pointer is left to it's caller or
 * it's initializer.
 * @param kernel
 * @returns nothing, but computes matmul.
 */
void kernel32_matmul(double *kernel) {
  double *a = kernel;
  double *b = kernel + KERNEL_MAT_SIZE;
  double *c = kernel + (KERNEL_MAT_SIZE << 1);
  // Accumulator
  double buffer[16];

  for (size_t i = 0; i < KERNEL_SIZE; ++i) {
    for (size_t j = 0; j < KERNEL_SIZE; j += 4) {
      __m256d acc0 = _mm256_setzero_pd();
      __m256d acc1 = _mm256_setzero_pd();
      __m256d acc2 = _mm256_setzero_pd();
      __m256d acc3 = _mm256_setzero_pd();

      for (size_t k = 0; k < KERNEL_SIZE; k += 4) {
        __m256d a_vec = _mm256_loadu_pd(a + (i * KERNEL_SIZE + k));

        __m256d b_vec0 = _mm256_loadu_pd(b + (j * KERNEL_SIZE + k));
        __m256d b_vec1 = _mm256_loadu_pd(b + ((j + 1) * KERNEL_SIZE + k));
        __m256d b_vec2 = _mm256_loadu_pd(b + ((j + 2) * KERNEL_SIZE + k));
        __m256d b_vec3 = _mm256_loadu_pd(b + ((j + 3) * KERNEL_SIZE + k));
        // Perform a * b + c
        acc0 = _mm256_fmadd_pd(a_vec, b_vec0, acc0);
        acc1 = _mm256_fmadd_pd(a_vec, b_vec1, acc1);
        acc2 = _mm256_fmadd_pd(a_vec, b_vec2, acc2);
        acc3 = _mm256_fmadd_pd(a_vec, b_vec3, acc3);
      }
      _mm256_storeu_pd(buffer, acc0);
      _mm256_storeu_pd(buffer + 4, acc1);
      _mm256_storeu_pd(buffer + 8, acc2);
      _mm256_storeu_pd(buffer + 12, acc3);

      auto result0 = buffer[0] + buffer[1] + buffer[2] + buffer[3];
      auto result1 = buffer[4] + buffer[5] + buffer[6] + buffer[7];
      auto result2 = buffer[8] + buffer[9] + buffer[10] + buffer[11];
      auto result3 = buffer[12] + buffer[13] + buffer[14] + buffer[15];

      c[i * KERNEL_SIZE + j] += result0;
      c[i * KERNEL_SIZE + j + 1] += result1;
      c[i * KERNEL_SIZE + j + 2] += result2;
      c[i * KERNEL_SIZE + j + 3] += result3;
    }
  }
}

/**
 * Kernel multiplication.
 *
 * Instead of using existing array, we allow cache misses while copying into
 * smaller blocks.
 * These are theoretical computations.
 * Current Approach
 * Reads: (32*1)*(128)*(128)=
 * Newer Approach
 * Consider 32x32x3 array that computes matmul:
 * Reads L2 (32*4ns)for a + (32*4ns) for b
 * L1 cache: (32*32*32)*1ns ~ 32768ns.
 * Writes: L2 (0 or L3) for writes (32*10ns)
 *
 * We'll go with kernel multiplication here.
 * Output: This is worse than intended though.
 */
void matmul_double(const double *a, const double *bt, double *c, const size_t m,
                   const size_t n, const size_t p) {
  // Currently testing this with size that are divisible by 32.
  double *kernel = (double *)malloc(KERNEL_MAT_SIZE * 3 * sizeof(double));
  double *a_kernel = kernel;
  double *b_kernel = kernel + KERNEL_MAT_SIZE;
  double *c_kernel = kernel + (KERNEL_MAT_SIZE << 1);

  for (size_t block_i = 0; block_i < m; block_i += KERNEL_SIZE) {
    for (size_t block_j = 0; block_j < p; block_j += KERNEL_SIZE) {
      // memcpy KERNEL_SIZE c
      for (size_t i = 0; i < KERNEL_SIZE; ++i) {
        memcpy(c_kernel + KERNEL_SIZE * i, c + ((block_i + i) * p + block_j),
               KERNEL_SIZE * sizeof(double));
      }

      for (size_t block_k = 0; block_k < n; block_k += KERNEL_SIZE) {
        // memcpy KERNEL_SIZE a and bt
        for (size_t i = 0; i < KERNEL_SIZE; ++i) {
          memcpy(a_kernel + KERNEL_SIZE * i, a + ((block_i + i) * n + block_k),
                 KERNEL_SIZE * sizeof(double));
          memcpy(b_kernel + KERNEL_SIZE * i, bt + ((block_j + i) * n + block_k),
                 KERNEL_SIZE * sizeof(double));
        }
        kernel32_matmul(kernel);
      }

      for (size_t i = 0; i < KERNEL_SIZE; ++i) {
        memcpy(c + ((block_i + i) * p + block_j), c_kernel + KERNEL_SIZE * i,
               KERNEL_SIZE * sizeof(double));
      }
    }
  }

  free(kernel);
}

void mul_mt_internal_f64(f64 *a, f64 *tb, f64 *c, i32 m, i32 n, i32 p,
                         i32 start_row, i32 end_row) {
  constexpr size_t block_size = 64;
  const size_t remainder_cols = p & 3;
  const size_t remainder_rows = (end_row - start_row) & 3;
  const size_t remainder_vec = n & 15;
  // Compute block by block
  for (size_t iblock = start_row; iblock < end_row - remainder_rows;
       iblock += block_size) {
    // This will compute c tile by tile
    size_t ibound = std::min(iblock + block_size, end_row - remainder_rows);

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
          // Processing 4 values at a time, loop unrolled by 4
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

            acc00 = acc00.fmadd(avec0, bvec00);
            acc01 = acc00.fmadd(avec0, bvec10);
            acc02 = acc02.fmadd(avec0, bvec20);
            acc03 = acc03.fmadd(avec0, bvec30);

            acc00 = acc00.fmadd(avec1, bvec01);
            acc01 = acc01.fmadd(avec1, bvec11);
            acc02 = acc02.fmadd(avec1, bvec21);
            acc03 = acc03.fmadd(avec1, bvec31);

            acc00 = acc00.fmadd(avec2, bvec02);
            acc01 = acc01.fmadd(avec2, bvec12);
            acc02 = acc02.fmadd(avec2, bvec22);
            acc03 = acc03.fmadd(avec2, bvec32);

            acc00 = acc00.fmadd(avec3, bvec03);
            acc01 = acc01.fmadd(avec3, bvec13);
            acc02 = acc02.fmadd(avec3, bvec23);
            acc03 = acc03.fmadd(avec3, bvec33);

            /////////////////////////////////////////////////////////////////

            avec0 = f64x4(a + ((i + 1) * n + k));
            avec1 = f64x4(a + ((i + 1) * n + k + 4));
            avec2 = f64x4(a + ((i + 1) * n + k + 8));
            avec3 = f64x4(a + ((i + 1) * n + k + 12));

            acc10 = acc10.fmadd(avec0, bvec00);
            acc11 = acc11.fmadd(avec0, bvec10);
            acc12 = acc12.fmadd(avec0, bvec20);
            acc13 = acc13.fmadd(avec0, bvec30);

            acc10 = acc10.fmadd(avec1, bvec01);
            acc11 = acc11.fmadd(avec1, bvec11);
            acc12 = acc12.fmadd(avec1, bvec21);
            acc13 = acc13.fmadd(avec1, bvec31);

            acc10 = acc10.fmadd(avec2, bvec02);
            acc11 = acc11.fmadd(avec2, bvec12);
            acc12 = acc12.fmadd(avec2, bvec22);
            acc13 = acc13.fmadd(avec2, bvec32);

            acc10 = acc10.fmadd(avec3, bvec03);
            acc11 = acc11.fmadd(avec3, bvec13);
            acc12 = acc12.fmadd(avec3, bvec23);
            acc13 = acc13.fmadd(avec3, bvec33);

            ///////////////////////////////////////////////////////////////////

            avec0 = f64x4(a + ((i + 2) * n + k));
            avec1 = f64x4(a + ((i + 2) * n + k + 4));
            avec2 = f64x4(a + ((i + 2) * n + k + 8));
            avec3 = f64x4(a + ((i + 2) * n + k + 12));

            acc20 = acc20.fmadd(avec0, bvec00);
            acc21 = acc21.fmadd(avec0, bvec10);
            acc22 = acc22.fmadd(avec0, bvec20);
            acc23 = acc23.fmadd(avec0, bvec30);

            acc20 = acc20.fmadd(avec1, bvec01);
            acc21 = acc21.fmadd(avec1, bvec11);
            acc22 = acc22.fmadd(avec1, bvec21);
            acc23 = acc23.fmadd(avec1, bvec31);

            acc20 = acc20.fmadd(avec2, bvec02);
            acc21 = acc21.fmadd(avec2, bvec12);
            acc22 = acc22.fmadd(avec2, bvec22);
            acc23 = acc23.fmadd(avec2, bvec32);

            acc20 = acc20.fmadd(avec3, bvec03);
            acc21 = acc21.fmadd(avec3, bvec13);
            acc22 = acc22.fmadd(avec3, bvec23);
            acc23 = acc23.fmadd(avec3, bvec33);

            /////////////////////////////////////////////////////////////

            avec0 = f64x4(a + ((i + 3) * n + k));
            avec1 = f64x4(a + ((i + 3) * n + k + 4));
            avec2 = f64x4(a + ((i + 3) * n + k + 8));
            avec3 = f64x4(a + ((i + 3) * n + k + 12));

            acc30 = acc30.fmadd(avec0, bvec00);
            acc31 = acc31.fmadd(avec0, bvec10);
            acc32 = acc32.fmadd(avec0, bvec20);
            acc33 = acc33.fmadd(avec0, bvec30);

            acc30 = acc30.fmadd(avec1, bvec01);
            acc31 = acc31.fmadd(avec1, bvec11);
            acc32 = acc32.fmadd(avec1, bvec21);
            acc33 = acc33.fmadd(avec1, bvec31);

            acc30 = acc30.fmadd(avec2, bvec02);
            acc31 = acc31.fmadd(avec2, bvec12);
            acc32 = acc32.fmadd(avec2, bvec22);
            acc33 = acc33.fmadd(avec2, bvec32);

            acc30 = acc30.fmadd(avec3, bvec03);
            acc31 = acc31.fmadd(avec3, bvec13);
            acc32 = acc32.fmadd(avec3, bvec23);
            acc33 = acc33.fmadd(avec3, bvec33);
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
  for (size_t i = end_row - remainder_rows; i < end_row; ++i) {
    for (size_t j = 0; j < p; ++j) {
      f64 ans = 0;
      for (size_t k = 0; k < n; ++k) {
        ans += a[i * n + k] * tb[j * n + k];
      }
      c[i * p + j] = ans;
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
 */
void mul_mt(f64 *a, f64 *tb, f64 *c, i32 m, i32 n, i32 p) {
  size_t rem = (m * p) & 3;

  std::vector<std::thread> threads;

  size_t clamped_thread_count =
      std::min(size_t(::s_thread_count), size_t(m) / 64);
  size_t total_rows_per_thread = m / clamped_thread_count;

  for (usize index = 0; index < clamped_thread_count - 1; ++index) {
    threads.emplace_back(mul_mt_internal_f64, a, tb, c, m, n, p,
                         index * total_rows_per_thread,
                         (index + 1) * total_rows_per_thread);
  }

  threads.emplace_back(mul_mt_internal_f64, a, tb, c, m, n, p,
                       (clamped_thread_count - 1) * total_rows_per_thread, m);

  for (auto &thread : threads) {
    thread.join();
  }
}

#endif
