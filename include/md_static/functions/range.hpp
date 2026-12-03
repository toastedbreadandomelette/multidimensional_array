#pragma once
#ifndef _RANGE_HPP_
#define _RANGE_HPP_

#include "./md_static_array_utility.hpp"

// To do: improve and update since it does not work for all cases
template <typename T, typename Ts, class T1>
Array<T> Utils::range(const T start, const T end, const Ts spacing) {
  size_t size = 0;
  T start_value = 0;
  Ts increment = 1;

  if (end < start && spacing > 0) {
    throw std::runtime_error(
        "Spacing given should be negative for ranges: [end (" +
        std::to_string(end) + ") < start (" + std::to_string(start) + ")]");
  }

  if (end == -1 && spacing == 0) {
    size = start;
    increment = 1;
  } else if (spacing == 0 && end > start) {
    const T value = end - start;
    const T max_value = std::max(value, static_cast<decltype(value)>(0));

    // Use standard ceil
    size = static_cast<size_t>(std::ceil(max_value));
    start_value = start;
    increment = 1;
  } else {
    const double value = std::abs((end - start) / (spacing * 1.0));
    const T max_value = std::max(value, static_cast<f64>(0));

    // Use standard ceil
    size = static_cast<size_t>(std::ceil(max_value));
    start_value = start;
    increment = spacing;
  }

  Array<T> result(size);

  auto eval_range_ = [&result](const T init, const size_t start,
                               const size_t end, const T incr) {
    T value = init;
    for (size_t index = start; index < end; ++index, value += incr) {
      result.array_[index] = value;
      std::cout << value << ' ';
    }
  };

  if (::s_thread_count == 1 || size < ::s_threshold_size) {
    eval_range_(start_value, 0, size, increment);
    return result;
  }

  const size_t block = size / s_thread_count;
  const Ts b_increment = increment * block;

  std::vector<std::thread> thread_pool;
  T block_start = start_value;
  size_t index = 0;

  for (; index < s_thread_count - 1; ++index, block_start += b_increment) {
    const size_t istart = block * index;
    const size_t iend = istart + block;
    thread_pool.emplace_back(eval_range_, block_start, istart, iend, increment);
  }

  const size_t istart = block * index;
  const size_t iend = size;
  thread_pool.emplace_back(eval_range_, block_start, istart, iend, increment);

  for (std::thread &thread : thread_pool) {
    thread.join();
  }

  return result;
}

#endif
