#pragma once
#ifndef _REDUCE_HPP_
#define _REDUCE_HPP_
#include <vector>

#include "./md_static_array_utility.hpp"

template <typename T, typename fn_>
Array<T> Utils::reduce(const Array<T> &values, const fn_ &function_exec,
                       const T init, const i32 axis) {
  if (axis == -1) {
    const size_t size = values.get_size();
    Array<T> result(1, init);
    const u8 thread_count = ::s_thread_count;
    const size_t threshold_size = ::s_threshold_size;

    if (thread_count == 1 || size <= threshold_size) {
      T res = init;

      for (size_t index = 0; index < size; ++index) {
        res = function_exec(res, values.array_[index]);
      }

      result.array_[0] = res;
    } else {
      std::vector<std::thread> threads;
      std::vector<T> accumulator(thread_count, init);

      auto accumulate = [&accumulator, &values, &function_exec,
                         init](const u8 thread_number, const size_t start,
                               const size_t end) {
        T result = init;

        for (size_t index = start; index < end; ++index) {
          result = function_exec(result, values.array_[index]);
        }

        accumulator[thread_number] = result;
      };

      const size_t block = size / thread_count;
      const u8 thread_but_one = thread_count - 1;
      size_t index = 0, start = 0, end = block;

      for (; index < thread_but_one; ++index, start += block, end += block) {
        threads.emplace_back(accumulate, index, start, end);
      }

      threads.emplace_back(accumulate, index, start, size);

      for (auto &thread : threads) {
        thread.join();
      }

      for (auto &thread_result : accumulator) {
        result.array_[0] = function_exec(result.array_[0], thread_result);
      }
    }

    return result;
  } else {
    if (axis < 0 || axis >= values.get_shape_size()) {
      throw std::runtime_error("Unknown axis requested for function map.");
    }
    std::vector<size_t> result_shape;

    for (size_t index = 0; index < values.get_shape_size(); ++index) {
      if (axis != index) {
        result_shape.emplace_back(values.shape[index]);
      }
    }

    Array<T> result(result_shape, init);

    const size_t size = values.get_size();
    const size_t skip_index = values.skip_vec[axis];
    const size_t loop_index = axis - 1 >= 0 ? values.skip_vec[axis - 1] : size;
    const size_t total_threads = ::s_thread_count;

    const size_t dispatched_threads =
        std::min(result.get_size(), total_threads);

    auto reduce_par_ = [&values, &function_exec, &result, skip_index,
                        loop_index, total_threads](const size_t thread_number) {
      size_t value_index = thread_number * loop_index;
      size_t index = thread_number * skip_index;
      const size_t index_stride = total_threads * skip_index;
      const size_t val_index_stride = total_threads * loop_index;
      const size_t size = result.get_size();

      for (; index < size;
           index += index_stride, value_index += val_index_stride) {
        for (size_t loop_time = 0; loop_time < loop_index;
             loop_time += skip_index) {
          for (size_t block_index = 0; block_index < skip_index;
               ++block_index) {
            result.array_[index + block_index] = function_exec(
                result.array_[index + block_index],
                values.array_[value_index + loop_time + block_index]);
          }
        }
      }
    };

    std::vector<std::thread> thread_pool;

    for (size_t index = 0; index < dispatched_threads; ++index) {
      thread_pool.emplace_back(reduce_par_, index);
    }

    for (auto &thread : thread_pool) {
      thread.join();
    }

    return result;
  }
}

template <typename T, typename fn_>
Array<T> Utils::reduce(const ArraySlice<T> &values, const fn_ &function_exec,
                       const T init, const i32 axis) {
  return reduce<T, fn_>(
      Array<T>(*values.array_reference_, values.offset, values.shp_offset),
      function_exec, init, axis);
}

#endif
