#pragma once
#ifndef _POW_HPP_
#define _POW_HPP_
#include <cmath>

#include "./map.hpp"
#include "./md_static_array_utility.hpp"

double custom_power(double value, double exp) { return value; }

template <typename T>
Array<T> Utils::power(const Array<T> &values, double power) {
  return Utils::map<T>(values,
                       [power](const T value) { return ::pow(value, power); });
}

template <typename T>
Array<T> Utils::power(const ArraySlice<T> &values, double power) {
  return Utils::power<T>(
      Array<T>(*values.array_reference_, values.offset, values.shp_offset),
      power);
}

#endif
