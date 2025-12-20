#pragma once

#ifndef __INDEX_GEN_HPP__

#include "../../utility/math.hpp"
#include <stddef.h>
#include <tuple>
#include <utility>

// #[derive(Debug, Clone, Copy)]
// pub struct IndexGen {
//     len: usize,
//     base: usize,
//     head: usize,
//     head_lim: usize,
//     head_log: usize,
//     base_log: u8,
//     done: usize,
//     end: bool,
// }

// impl IndexGen {
//     const fn trailing_zeroes_and_len(value: usize) -> (usize, usize) {
//         if value == 0 {
//             return (0, 0);
//         }

//         let count_trailing_zeroes = value.trailing_zeros() as usize;
//         let length = 64 - value.leading_zeros() as usize;

//         (count_trailing_zeroes, length)
//     }

//     pub const fn new(len: usize) -> Self {
//         let (trailing, digit_len) = Self::trailing_zeroes_and_len(len);
//         let head_log = trailing;
//         let shift =
//             digit_len - trailing - if len.is_power_of_two() { 1 } else { 0 };
//         let head_lim = 1 << shift;

//         Self {
//             len,
//             head: 0,
//             head_log,
//             head_lim,
//             base: 0,
//             done: 0,
//             base_log: (trailing - 1) as u8,
//             end: false,
//         }
//     }

//     #[inline(always)]
//     pub const fn get_base_size(&self) -> usize {
//         self.len >> self.head_log
//     }

//     #[inline]
//     fn add_head(&mut self) {
//         self.head += 1;
//         self.head %= self.head_lim;
//     }

//     #[inline]
//     fn add_base(&mut self) {
//         let mut start = 1 << self.base_log;

//         while start > 0 && (start & self.base) > 1 {
//             self.base ^= start;
//             start >>= 1;
//         }

//         self.base |= start;
//     }

//     #[inline(always)]
//     fn join(&mut self) -> usize {
//         (self.head << self.head_log) | self.base
//     }
// }

// impl Iterator for IndexGen {
//     type Item = usize;

//     fn next(&mut self) -> Option<Self::Item> {
//         (self.done < self.len).then(|| {
//             let mut value = self.join();
//             loop {
//                 self.end = value == self.len - 1;
//                 self.add_head();

//                 (self.head == 0).then(|| self.add_base());

//                 if value < self.len || self.done >= self.len {
//                     break;
//                 }
//                 value = self.join();
//             }
//             self.done += 1;

//             value
//         })
//     }

//     #[inline]
//     fn size_hint(&self) -> (usize, Option<usize>) {
//         (self.len, Some(self.len))
//     }
// }

struct IndexGenerator {
  size_t len;
  size_t base;
  size_t head;
  size_t head_lim;
  size_t head_log;
  unsigned char base_log;
  size_t done;
  bool end;

  static std::pair<size_t, size_t>
  get_trailing_zeroes_and_digit_length(size_t value) {
    if (value == 0) {
      return {0, 0};
    }

    size_t count_trailing_zeroes = get_trailing_zeroes(value);
    size_t length = 64 - get_leading_zeroes(value);

    return {count_trailing_zeroes, length};
  }

  IndexGenerator(size_t n) : len(n), end(false), head(0), base(0), done(0) {
    size_t trailing, digit_len;
    std::tie(trailing, digit_len) = get_trailing_zeroes_and_digit_length(len);
    size_t head_log = trailing;
    size_t shift = digit_len - trailing - (len & (len - 1)) == 0;
    size_t head_lim = 1 << shift;

    head = 0;
    this->head_log = head_log;
    this->head_lim = head_lim;
    this->base_log = (trailing - 1);
  }

  bool is_done() { return done == len; }

  size_t get_base_size() { return len >> head_log; }

  void add_head() {
    ++head;
    head %= head_lim;
  }

  void add_base() {
    size_t start = 1 << base_log;

    while (start > 0 && (start & base) > 1) {
      base ^= start;
      start >>= 1;
    }

    base |= start;
  }

  size_t join() { return (head << head_log) | base; }

  size_t next() {
    // assert(done < len);
    if (done >= len) {
      return 0;
    }

    size_t value = join();
    while (true) {
      end = value == len - 1;
      add_head();

      if (head == 0) {
        add_base();
      }

      if (value < len || done >= len) {
        break;
      }
      value = join();
    }
    done += 1;

    return value;
  }
};

#endif // __INDEX_GEN_HPP__
