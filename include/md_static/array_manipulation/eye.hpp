#pragma once
#ifndef _EYE_HPP_
#define _EYE_HPP_

#include "./md_array_manipulation.hpp"

template <typename T>
Array<T> Manip::eye(const size_t rows, const size_t cols, const size_t koff) {
  const size_t r = rows, c = (cols == -1 ? rows : cols), incr = c + 1;
  Array<T> result({rows, cols}, 0);

  for (size_t i = koff; i < result.get_size(); i += incr) {
    result.array_[i] = 1;
  }

  return result;
}

#endif
