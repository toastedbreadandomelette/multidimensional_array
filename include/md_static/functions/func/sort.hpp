#ifndef __FUNC_SORT_HPP__
#define __FUNC_SORT_HPP__

#include <stdlib.h>

template <typename T> static inline bool compare(T first, T second) {
  return first < second;
}

// TODO: Write tests for these sorting.
template <typename T, typename Fn = bool (*)(T, T)>
void insert(T *start, T *end, const Fn cmp = compare<T>) {
  size_t n = (end - start) / sizeof(T);

  for (size_t i = 1; i < n; ++i) {
    T assumed = start[i];
    size_t j = i;
    // j < n, since j is unsigned long.
    for (; j - 1 < n && cmp(start[j - 1], assumed); --j) {
      start[j] = start[j - 1];
    }
    start[j - 1] = assumed;
  }
}

// TODO: Probably this strategy is useful?
template <typename T> void reverse(T *start, T *end) {
  size_t n = (end - start) / sizeof(T);
  // Swap for reversal.
  for (size_t i = 0, j = n - 1; i < j; ++i, --j) {
    T temp = start[i];
    start[i] = start[j];
    start[j] = temp;
  }
}

// TODO: Use this strategy initially, then move to merge sort.
template <typename T> void q_sort(T *start, T *end) {}

/**
 * @details An attempt to write custom sorting algorithm. TBD.
 */
template <typename T, typename Fn = bool (*)(T, T)>
void sort(T *start, T *end, const Fn cmp = compare<T>) {}

#endif
