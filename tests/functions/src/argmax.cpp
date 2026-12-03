#include <cassert>
#include <iostream>
#include <vector>

#include "../../../include/md_static/functions.hpp"
#include "../../../include/md_static/md_static_array/md_static_array.hpp"
#include "../../tests.hpp"

int main() {
  {
    Array<u32> range_test = Utils::range<u32>(12);
    auto result = Utils::argmax(range_test);
    assert(result[0] == 11);
  }

  {
    Array<f64> float_range = Utils::range(-10.0, 10.0, 0.5);
    auto result = Utils::argmax(float_range);
    assert_eq(result[0], 39);
  }

  {
    Array<f64> float_range = Array<f64>({10, 23, 45, 67, 78.3});
    auto result = Utils::argmax(float_range);
    assert_eq(result[0], 4);
  }

  return 0;
}
