#ifndef __FFT_DFT_HPP__
#define __FFT_DFT_HPP__

#include "../../../utility/math.hpp"
#include "../../../utility/simd.hpp"
#include "../../functions/range.hpp"
#include "../md_fft.hpp"

// Reduce sum of 4 SIMD simultaneously.
inline c64 reduce_sum(const __m256d a, const __m256d b, const __m256d c,
                      const __m256d d) {
  c64 buffer[8];
  // Store all the values in buffer.
  _mm256_storeu_pd((double *)buffer, a);
  _mm256_storeu_pd((double *)buffer + 4, b);
  _mm256_storeu_pd((double *)buffer + 8, c);
  _mm256_storeu_pd((double *)buffer + 12, d);

  auto result1 = buffer[0] + buffer[1];
  auto result2 = buffer[2] + buffer[3];
  auto result3 = buffer[4] + buffer[5];
  auto result4 = buffer[6] + buffer[7];

  return result1 + result2 + result3 + result4;
}

// Reduce sum of 4 SIMD simultaneously.
inline double reduce_sum_double(const __m256d a, const __m256d b,
                                const __m256d c, const __m256d d) {
  double buffer[16];
  // Store all the values in buffer.
  _mm256_storeu_pd(buffer, a);
  _mm256_storeu_pd(buffer + 4, b);
  _mm256_storeu_pd(buffer + 8, c);
  _mm256_storeu_pd(buffer + 12, d);

  auto result1 = buffer[0] + buffer[1] + buffer[2] + buffer[3];
  auto result2 = buffer[4] + buffer[5] + buffer[6] + buffer[7];
  auto result3 = buffer[8] + buffer[9] + buffer[10] + buffer[11];
  auto result4 = buffer[12] + buffer[13] + buffer[14] + buffer[15];

  return result1 + result2 + result3 + result4;
}

// Multiplication.
// TODO: Fused mul-add.
__m256d cmul(__m256d a, __m256d b) {
  // ai2, ar2, ai1, ar1.
  // bi2, br2, bi1, br1.

  // Multiplication of a1 and b1
  // result is (ar1 * br1 - ai1 * bi1, ar1 * bi1 + ai1 * br1)
  // Result: ai2 * bi2, ar2 * br2, ai1 * bi1, ar1 * br1
  __m256d real = _mm256_mul_pd(a, b);
  // Result: ai2 * br2, ar2 * bi2, ai1 * br1, ar1 * bi1
  __m256d img = _mm256_mul_pd(a, _mm256_permute_pd(b, 0b0101));
  // Result: ar2 * br2, ar2 * br2, ar1 * br1, ar1 * br1
  __m256d real_rmul = _mm256_permute_pd(real, 0b0000);
  // Result: ar2 * br2 - ai2 * bi2, 0, ar1 * br1 - ai1 * bi1, 0
  __m256d realf = _mm256_sub_pd(real_rmul, real);
  // Result: ar2 * bi2, ar2 * bi2, ar1 * bi1, ar1 * bi1
  __m256d img_perm = _mm256_permute_pd(img, 0b0000);
  // Result:
  // ai2 * br2 + ar2 * bi2, 2 * ar2 * bi2, ai1 * br1 + ar1 * bi1, 2 * ar1 * bi1
  __m256d imgf = _mm256_add_pd(img_perm, img);
  // Returning:
  //
  return _mm256_shuffle_pd(realf, imgf, 0b1111);
}

/**
 * Normal DFT. An attempt to make DFT better than previous implementation.
 * @param array source
 * @param dest complex double pointer
 * @param start starting offset.
 * @param end ending offset (that particular position is excluded), size
 * of array in consideration (and the resultant) would be `end - start`.
 * @returns void.
 */
void dft_subarray_double(const double *array, c64 *dest, size_t start,
                         size_t end) {
  const size_t n = end - start;

  // Initialize 4 acc to zero
  __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
  __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
  size_t rem = n & 15;

  // Double the actual index: sizeof(double) == sizeof(double) * 2
  // Setting offset according to this.
  for (size_t i = start; i < (end - rem); i += 16) {
    __m256d l0 = _mm256_loadu_pd(array + i);
    __m256d l1 = _mm256_loadu_pd(array + i + 4);
    __m256d l2 = _mm256_loadu_pd(array + i + 8);
    __m256d l3 = _mm256_loadu_pd(array + i + 12);

    a0 = _mm256_add_pd(l0, a0);
    a1 = _mm256_add_pd(l1, a1);
    a2 = _mm256_add_pd(l2, a2);
    a3 = _mm256_add_pd(l3, a3);
  }

  dest[start] = reduce_sum_double(a0, a1, a2, a3);

  // Remainder
  for (size_t i = (end - rem); i < end; ++i) {
    dest[start] += array[i];
  }

  size_t index = start + 1;
  // Helpful for storing and accumulating.
  c64 buffer[8];
  // Batch of 4.
  for (; index + 4 < end; index += 4) {
    size_t i = index - start;
    // Considering this as negligible impact in perf.
    double angle0 = i * Math::pi_2 / n;
    double angle1 = (i + 1) * Math::pi_2 / n;
    double angle2 = (i + 2) * Math::pi_2 / n;
    double angle3 = (i + 3) * Math::pi_2 / n;

    c64 wmi0 = {::cos(angle0), -::sin(angle0)};
    c64 wmi1 = {::cos(angle1), -::sin(angle1)};
    c64 wmi2 = {::cos(angle2), -::sin(angle2)};
    c64 wmi3 = {::cos(angle3), -::sin(angle3)};

    __m256d w0 = _mm256_set_pd(-::sin(angle0), ::cos(angle0), 0, 1);
    __m256d w1 = _mm256_set_pd(-::sin(angle1), ::cos(angle1), 0, 1);
    __m256d w2 = _mm256_set_pd(-::sin(angle2), ::cos(angle2), 0, 1);
    __m256d w3 = _mm256_set_pd(-::sin(angle3), ::cos(angle3), 0, 1);

    __m256d wm0 = _mm256_set_pd(-::sin(angle0 * 2), ::cos(angle0 * 2),
                                -::sin(angle0 * 2), ::cos(angle0 * 2));
    __m256d wm1 = _mm256_set_pd(-::sin(angle1 * 2), ::cos(angle1 * 2),
                                -::sin(angle1 * 2), ::cos(angle1 * 2));
    __m256d wm2 = _mm256_set_pd(-::sin(angle2 * 2), ::cos(angle2 * 2),
                                -::sin(angle2 * 2), ::cos(angle2 * 2));
    __m256d wm3 = _mm256_set_pd(-::sin(angle3 * 2), ::cos(angle3 * 2),
                                -::sin(angle3 * 2), ::cos(angle3 * 2));

    // accumulator
    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
    __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();

    // Instead of setting in vector individually, we should get them in
    // pointers.
    size_t inner_rem = n & 3;
    for (size_t i = start; i < (end - inner_rem); i += 4) {
      // [3, 2, 1, 0]
      __m256d init = _mm256_loadu_pd(array + i);
      // [2, _, 0, _]
      // Alternative: Permute init first so [1, 0] is in both lanes, and [3, 2]
      // is in both lanes
      __m256d p_10 =
          _mm256_permute4x64_pd(init, _MM_SHUFFLE(1, 0, 1, 0)); // [1, 0, 1, 0]
      __m256d p_32 =
          _mm256_permute4x64_pd(init, _MM_SHUFFLE(3, 2, 3, 2)); // [3, 2, 3, 2]

      // Then blend with zero using a compile-time immediate mask (0b1010 = 0xA
      // keeps elements 3 and 1, zeros 2 and 0)
      __m256d vec0 =
          _mm256_blend_pd(_mm256_setzero_pd(), p_10, 0b0101); // [1, 0, 0, 0]
      __m256d vec1 =
          _mm256_blend_pd(_mm256_setzero_pd(), p_32, 0b0101); // [3, 0, 2, 0]
      // Hopefully, this cmul takes care of ooo.
      a0 = _mm256_add_pd(a0, cmul(vec0, w0));
      a1 = _mm256_add_pd(a1, cmul(vec0, w1));
      a2 = _mm256_add_pd(a2, cmul(vec0, w2));
      a3 = _mm256_add_pd(a3, cmul(vec0, w3));

      w0 = cmul(w0, wm0);
      w1 = cmul(w1, wm1);
      w2 = cmul(w2, wm2);
      w3 = cmul(w3, wm3);

      a0 = _mm256_add_pd(a0, cmul(vec1, w0));
      a1 = _mm256_add_pd(a1, cmul(vec1, w1));
      a2 = _mm256_add_pd(a2, cmul(vec1, w2));
      a3 = _mm256_add_pd(a3, cmul(vec1, w3));

      w0 = cmul(w0, wm0);
      w1 = cmul(w1, wm1);
      w2 = cmul(w2, wm2);
      w3 = cmul(w3, wm3);
    }

    _mm256_storeu_pd((double *)buffer, a0);
    _mm256_storeu_pd((double *)buffer + 4, a1);
    _mm256_storeu_pd((double *)buffer + 8, a2);
    _mm256_storeu_pd((double *)buffer + 12, a3);

    dest[index] += buffer[0] + buffer[1];
    dest[index + 1] += buffer[2] + buffer[3];
    dest[index + 2] += buffer[4] + buffer[5];
    dest[index + 3] += buffer[6] + buffer[7];

    _mm256_storeu_pd((double *)buffer, w0);
    _mm256_storeu_pd((double *)buffer + 4, w1);
    _mm256_storeu_pd((double *)buffer + 8, w2);
    _mm256_storeu_pd((double *)buffer + 12, w3);

    c64 wi0 = buffer[0];
    c64 wi1 = buffer[2];
    c64 wi2 = buffer[4];
    c64 wi3 = buffer[6];

    for (size_t i = (end - inner_rem); i < end; ++i) {
      dest[index] += array[i] * wi0;
      wi0 *= wmi0;
      dest[index + 1] += array[i] * wi1;
      wi1 *= wmi1;
      dest[index + 2] += array[i] * wi2;
      wi2 *= wmi2;
      dest[index + 3] += array[i] * wi3;
      wi3 *= wmi3;
    }
  }

  // Remainders one-by-one.
  for (; index < end; ++index) {
    // Trying and considering this as negligible impact in perf.
    f64 angle0 = (index - start) * Math::pi_2 / n;
    c64 wmi0 = {::cos(angle0), -::sin(angle0)};

    __m256d w0 = _mm256_set_pd(-::sin(angle0), ::cos(angle0), 0, 1);

    __m256d wm0 = _mm256_set_pd(-::sin(angle0 * 2), ::cos(angle0 * 2),
                                -::sin(angle0 * 2), ::cos(angle0 * 2));
    // A single accumulator
    __m256d a0 = _mm256_setzero_pd();

    // Instead of setting in vector individually, we should get them in
    // pointers.
    size_t inner_rem = n & 3;

    for (size_t i = start; i < (end - inner_rem); i += 4) {
      // [3, 2, 1, 0]
      __m256d init = _mm256_loadu_pd(array + i);
      // [2, _, 0, _]
      // Alternative: Permute init first so [1, 0] is in both lanes, and [3, 2]
      // is in both lanes
      __m256d p_10 =
          _mm256_permute4x64_pd(init, _MM_SHUFFLE(1, 0, 1, 0)); // [1, 0, 1, 0]
      __m256d p_32 =
          _mm256_permute4x64_pd(init, _MM_SHUFFLE(3, 2, 3, 2)); // [3, 2, 3, 2]

      // Then blend with zero using a compile-time immediate mask (0b1010 = 0xA
      // keeps elements 3 and 1, zeros 2 and 0)
      __m256d vec0 =
          _mm256_blend_pd(_mm256_setzero_pd(), p_10, 0b0101); // [1, 0, 0, 0]
      __m256d vec1 =
          _mm256_blend_pd(_mm256_setzero_pd(), p_32, 0b0101); // [3, 0, 2, 0]

      a0 = _mm256_add_pd(a0, cmul(vec0, w0));
      w0 = cmul(w0, wm0);
      a0 = _mm256_add_pd(a0, cmul(vec1, w0));
      w0 = cmul(w0, wm0);
    }
    _mm256_storeu_pd((double *)buffer, a0);
    _mm256_storeu_pd((double *)buffer + 4, w0);
    dest[index] += buffer[0] + buffer[1];
    // For single remaining values.
    c64 wi0 = buffer[2];
    for (size_t i = (end - inner_rem); i < end; ++i) {
      dest[index] += array[i] * wi0;
      wi0 *= wmi0;
    }
  }
}

/**
 * Normal DFT. An attempt to make DFT better than previous implementation.
 * @param array source
 * @param dest complex double pointer
 * @param start starting offset.
 * @param end ending offset (that particular position is excluded), size
 * of array in consideration (and the resultant) would be `end - start`.
 * @returns void.
 */
void dft_subarray(const c64 *array, c64 *dest, size_t start, size_t end) {
  const size_t n = end - start;

  // Initialize 4 acc to zero
  __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
  __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
  size_t rem = n & 7;

  // Double the actual index: sizeof(cdouble) == sizeof(double) * 2
  // Setting offset according to this.
  for (size_t i = start; i < (end - rem); i += 8) {
    size_t offset = i * 2;
    __m256d l0 = _mm256_loadu_pd((double *)array + offset);
    __m256d l1 = _mm256_loadu_pd((double *)array + offset + 4);
    __m256d l2 = _mm256_loadu_pd((double *)array + offset + 8);
    __m256d l3 = _mm256_loadu_pd((double *)array + offset + 12);

    a0 = _mm256_add_pd(l0, a0);
    a1 = _mm256_add_pd(l1, a1);
    a2 = _mm256_add_pd(l2, a2);
    a3 = _mm256_add_pd(l3, a3);
  }

  dest[start] = reduce_sum(a0, a1, a2, a3);
  // Remainder
  for (size_t i = (end - rem); i < end; ++i) {
    dest[start] += array[i];
  }

  size_t index = start + 1;
  // Helpful for storing and accumulating.
  c64 buffer[8];
  // Batch of 4.
  for (; index + 4 < end; index += 4) {
    size_t i = index - start;
    // Considering this as negligible impact in perf.
    double angle0 = i * Math::pi_2 / n;
    double angle1 = (i + 1) * Math::pi_2 / n;
    double angle2 = (i + 2) * Math::pi_2 / n;
    double angle3 = (i + 3) * Math::pi_2 / n;

    c64 wmi0 = {::cos(angle0), -::sin(angle0)};
    c64 wmi1 = {::cos(angle1), -::sin(angle1)};
    c64 wmi2 = {::cos(angle2), -::sin(angle2)};
    c64 wmi3 = {::cos(angle3), -::sin(angle3)};

    __m256d w0 = _mm256_set_pd(-::sin(angle0), ::cos(angle0), 0, 1);
    __m256d w1 = _mm256_set_pd(-::sin(angle1), ::cos(angle1), 0, 1);
    __m256d w2 = _mm256_set_pd(-::sin(angle2), ::cos(angle2), 0, 1);
    __m256d w3 = _mm256_set_pd(-::sin(angle3), ::cos(angle3), 0, 1);

    __m256d wm0 = _mm256_set_pd(-::sin(angle0 * 2), ::cos(angle0 * 2),
                                -::sin(angle0 * 2), ::cos(angle0 * 2));
    __m256d wm1 = _mm256_set_pd(-::sin(angle1 * 2), ::cos(angle1 * 2),
                                -::sin(angle1 * 2), ::cos(angle1 * 2));
    __m256d wm2 = _mm256_set_pd(-::sin(angle2 * 2), ::cos(angle2 * 2),
                                -::sin(angle2 * 2), ::cos(angle2 * 2));
    __m256d wm3 = _mm256_set_pd(-::sin(angle3 * 2), ::cos(angle3 * 2),
                                -::sin(angle3 * 2), ::cos(angle3 * 2));

    // accumulator
    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
    __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();

    // Instead of setting in vector individually, we should get them in
    // pointers.
    for (size_t i = start; i < (end - rem); i += 2) {
      // Offset for pointer (double* to c64*).
      size_t offset = i * 2;
      __m256d vec = _mm256_loadu_pd((double *)array + offset);
      // Hopefully, this cmul takes care of ooo.
      a0 = _mm256_add_pd(a0, cmul(vec, w0));
      a1 = _mm256_add_pd(a1, cmul(vec, w1));
      a2 = _mm256_add_pd(a2, cmul(vec, w2));
      a3 = _mm256_add_pd(a3, cmul(vec, w3));

      w0 = cmul(w0, wm0);
      w1 = cmul(w1, wm1);
      w2 = cmul(w2, wm2);
      w3 = cmul(w3, wm3);
    }

    _mm256_storeu_pd((double *)buffer, a0);
    _mm256_storeu_pd((double *)buffer + 4, a1);
    _mm256_storeu_pd((double *)buffer + 8, a2);
    _mm256_storeu_pd((double *)buffer + 12, a3);

    dest[index] += buffer[0] + buffer[1];
    dest[index + 1] += buffer[2] + buffer[3];
    dest[index + 2] += buffer[4] + buffer[5];
    dest[index + 3] += buffer[6] + buffer[7];

    _mm256_storeu_pd((double *)buffer, w0);
    _mm256_storeu_pd((double *)buffer + 4, w1);
    _mm256_storeu_pd((double *)buffer + 8, w2);
    _mm256_storeu_pd((double *)buffer + 12, w3);

    c64 wi0 = buffer[0];
    c64 wi1 = buffer[2];
    c64 wi2 = buffer[4];
    c64 wi3 = buffer[6];

    for (size_t i = (end - rem); i < end; ++i) {
      dest[index] += array[i] * wi0;
      wi0 *= wmi0;
      dest[index + 1] += array[i] * wi1;
      wi1 *= wmi1;
      dest[index + 2] += array[i] * wi2;
      wi2 *= wmi2;
      dest[index + 3] += array[i] * wi3;
      wi3 *= wmi3;
    }
  }

  // Remainders one-by-one.
  for (; index < end; ++index) {
    // Trying and considering this as negligible impact in perf.
    f64 angle0 = (index - start) * Math::pi_2 / n;
    c64 wmi0 = {::cos(angle0), -::sin(angle0)};

    __m256d w0 = _mm256_set_pd(-::sin(angle0), ::cos(angle0), 0, 1);

    __m256d wm0 = _mm256_set_pd(-::sin(angle0 * 2), ::cos(angle0 * 2),
                                -::sin(angle0 * 2), ::cos(angle0 * 2));
    // A single accumulator
    __m256d a0 = _mm256_setzero_pd();

    // Instead of setting in vector individually, we should get them in
    // pointers.
    for (size_t i = start; i < (end - rem); i += 2) {
      // Offset for pointer (double* to c64*).
      size_t offset = i * 2;
      __m256d vec = _mm256_loadu_pd((double *)array + offset);
      a0 = _mm256_add_pd(a0, cmul(vec, w0));
      w0 = cmul(w0, wm0);
    }
    _mm256_storeu_pd((double *)buffer, a0);
    _mm256_storeu_pd((double *)buffer + 4, w0);
    dest[index] += buffer[0] + buffer[1];
    // For single remaining values.
    c64 wi0 = buffer[2];
    for (size_t i = (end - rem); i < end; ++i) {
      dest[index] += array[i] * wi0;
      wi0 *= wmi0;
    }
  }
}

#endif
