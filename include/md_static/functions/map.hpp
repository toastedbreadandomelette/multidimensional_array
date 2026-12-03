#pragma once
#ifndef _MAP_HPP_
#define _MAP_HPP_
#include "./md_static_array_utility.hpp"

template <typename T>
Array<T> Utils::map(const Array<T> &values,
                    const fn<T(const T &)> &function_exec) {
  const size_t size = values.get_size();
  const size_t shape_size = values.get_shape_size();

  std::vector<size_t> shape(values.shape, values.shape + shape_size);
  Array<T> result(shape, 0);

  const size_t thread_count = ::s_thread_count;
  const size_t threshold_size = ::s_threshold_size;

  if (thread_count == 1 || size <= threshold_size) {
    for (size_t index = 0; index < size; ++index) {
      result.array_[index] = function_exec(values.array_[index]);
    }
  } else {
    std::function<void(size_t, size_t)> map_fn;
    std::vector<std::thread> threads;
    threads.reserve(thread_count);

    map_fn = [&result, &function_exec, &values](size_t start, size_t end) {
      for (usize index = start; index < end; ++index) {
        result.array_[index] = function_exec(values.array_[index]);
      }
    };

    const size_t block = size / thread_count;
    const size_t thread_but_one = thread_count - 1;

    for (size_t i = 0; i < thread_but_one; ++i) {
      threads.emplace_back(std::thread(map_fn, block * i, block * (i + 1)));
    }

    threads.emplace_back(std::thread(map_fn, block * thread_but_one, size));

    for (std::thread &th : threads) {
      th.join();
    }
  }
  return result;
}

template <typename T>
Array<T> Utils::map(const ArraySlice<T> &values,
                    const fn<T(const T &)> &function_exec) {
  return map<T>(
      Array(*values.array_reference_, values.offset, values.shp_offset),
      function_exec);
}

#endif
