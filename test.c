#define _POSIX_C_SOURCE 199309L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// ==========================================
// VERSION 1: Arena + Byte-Offset Trie
// ==========================================
typedef struct {
  bool is_a_word;
  unsigned next[26];
} trie_t;

typedef struct arena {
  void *arena_ptr;
  size_t size;
  size_t offset;
} arena;

static arena create_arena(const size_t byte_size) {
  return (arena){
      .arena_ptr = malloc(byte_size),
      .size = byte_size,
      .offset = 0,
  };
}

static void resize_arena(arena *arena_) {
  size_t new_size = arena_->size * 2;
  void *new_ptr = realloc(arena_->arena_ptr, new_size);
  arena_->arena_ptr = new_ptr;
  arena_->size = new_size;
}

static void *get_arena_alloc(arena *arena_, const size_t byte_size) {
  if (arena_->offset + byte_size > arena_->size) {
    resize_arena(arena_);
  }
  void *to_return = ((char *)arena_->arena_ptr + arena_->offset);
  arena_->offset += byte_size;
  return to_return;
}

static trie_t *create_trie_node(arena *arena_) {
  trie_t *ptr = (trie_t *)get_arena_alloc(arena_, sizeof(trie_t));
  memset(ptr->next, 0, sizeof(ptr->next[0]) * 26);
  ptr->is_a_word = false;
  return ptr;
}

static void add_v1(trie_t *trie, const char *word, arena *arena_) {
  trie_t *ptr = trie;
  for (unsigned i = 0; word[i] != '\0'; ++i) {
    unsigned offset_to_next_ptr = ptr->next[word[i] - 'a'];

    if (offset_to_next_ptr == 0) {
      char *old_ptr = (char *)arena_->arena_ptr;
      trie_t *new_ptr = create_trie_node(arena_);

      if (old_ptr != (char *)arena_->arena_ptr) {
        size_t offset = (char *)ptr - old_ptr;
        ptr = (trie_t *)((char *)arena_->arena_ptr + offset);
      }

      offset_to_next_ptr =
          (unsigned)((char *)new_ptr - (char *)arena_->arena_ptr);
      ptr->next[word[i] - 'a'] = offset_to_next_ptr;
      ptr = new_ptr;
    } else {
      ptr = (trie_t *)((char *)arena_->arena_ptr + offset_to_next_ptr);
    }
  }
  ptr->is_a_word = true;
}

static bool search_v1(trie_t *trie, const char *word, arena *arena_,
                      bool check_prefix) {
  trie_t *ptr = trie;
  if (!ptr)
    return false;
  for (unsigned i = 0; word[i] != '\0'; ++i) {
    unsigned offset_to_next_ptr = ptr->next[word[i] - 'a'];
    if (!offset_to_next_ptr) {
      return false;
    }
    ptr = (trie_t *)((char *)arena_->arena_ptr + offset_to_next_ptr);
  }
  return ptr && (ptr->is_a_word || check_prefix);
}

typedef struct {
  trie_t *trie;
  arena arena_;
} TrieV1;

TrieV1 *trieCreate_v1(void) {
  TrieV1 *actual_trie = malloc(sizeof(TrieV1));
  arena ar = create_arena(131072);
  actual_trie->trie = create_trie_node(&ar);
  actual_trie->arena_ = ar;
  return actual_trie;
}

void trieInsert_v1(TrieV1 *obj, const char *word) {
  add_v1(obj->trie, word, &obj->arena_);
  obj->trie = (trie_t *)obj->arena_.arena_ptr;
}

bool trieSearch_v1(TrieV1 *obj, const char *word) {
  return search_v1(obj->trie, word, &obj->arena_, false);
}

void trieFree_v1(TrieV1 *obj) {
  free(obj->arena_.arena_ptr);
  free(obj);
}

// ==========================================
// VERSION 2: Standard Pointer-Based Trie
// ==========================================
typedef struct TrieV2 {
  struct TrieV2 *children[26];
  bool isEnd;
} TrieV2;

TrieV2 *trieCreate_v2(void) { return calloc(1, sizeof(TrieV2)); }

void trieInsert_v2(TrieV2 *obj, const char *word) {
  TrieV2 *current = obj;
  for (int i = 0; word[i] != '\0'; i++) {
    int index = word[i] - 'a';
    if (current->children[index] == NULL)
      current->children[index] = trieCreate_v2();
    current = current->children[index];
  }
  current->isEnd = true;
}

bool trieSearch_v2(TrieV2 *obj, const char *word) {
  TrieV2 *current = obj;
  for (int i = 0; word[i] != '\0'; i++) {
    int index = word[i] - 'a';
    if (current->children[index] == NULL)
      return false;
    current = current->children[index];
  }
  return current->isEnd;
}

void trieFree_v2(TrieV2 *obj) {
  if (obj == NULL)
    return;
  for (int i = 0; i < 26; i++)
    trieFree_v2(obj->children[i]);
  free(obj);
}

// ==========================================
// BENCHMARK UTILITIES
// ==========================================
static uint64_t get_time_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static char **generate_words(int count, int len) {
  char **words = malloc((size_t)count * sizeof(char *));
  uint32_t seed = 123456789U;
  for (int i = 0; i < count; ++i) {
    words[i] = malloc((size_t)len + 1);
    for (int j = 0; j < len; ++j) {
      seed = seed * 1664525U + 1013904223U;
      words[i][j] = (char)('a' + (seed % 26));
    }
    words[i][len] = '\0';
  }
  return words;
}

static void free_words(char **words, int count) {
  for (int i = 0; i < count; ++i)
    free(words[i]);
  free(words);
}

static void bench_v1(char **words, int n, int iters) {
  volatile int sink = 0;
  uint64_t t_create_insert = 0, t_search = 0, t_free = 0;

  for (int it = 0; it < iters; ++it) {
    uint64_t t0 = get_time_ns();
    TrieV1 *t = trieCreate_v1();
    for (int i = 0; i < n; ++i)
      trieInsert_v1(t, words[i]);
    uint64_t t1 = get_time_ns();

    for (int i = 0; i < n; ++i)
      sink ^= trieSearch_v1(t, words[i]);
    uint64_t t2 = get_time_ns();

    trieFree_v1(t);
    uint64_t t3 = get_time_ns();

    t_create_insert += (t1 - t0);
    t_search += (t2 - t1);
    t_free += (t3 - t2);
  }

  printf("Version 1 | Words: %-6d | Insert: %9.2f us | Search: %9.2f us | "
         "Free: %8.2f us | Total: %9.2f us\n",
         n, (double)t_create_insert / iters / 1000.0,
         (double)t_search / iters / 1000.0, (double)t_free / iters / 1000.0,
         (double)(t_create_insert + t_search + t_free) / iters / 1000.0);
}

static void bench_v2(char **words, int n, int iters) {
  volatile int sink = 0;
  uint64_t t_create_insert = 0, t_search = 0, t_free = 0;

  for (int it = 0; it < iters; ++it) {
    uint64_t t0 = get_time_ns();
    TrieV2 *t = trieCreate_v2();
    for (int i = 0; i < n; ++i)
      trieInsert_v2(t, words[i]);
    uint64_t t1 = get_time_ns();

    for (int i = 0; i < n; ++i)
      sink ^= trieSearch_v2(t, words[i]);
    uint64_t t2 = get_time_ns();

    trieFree_v2(t);
    uint64_t t3 = get_time_ns();

    t_create_insert += (t1 - t0);
    t_search += (t2 - t1);
    t_free += (t3 - t2);
  }

  printf("Version 2 | Words: %-6d | Insert: %9.2f us | Search: %9.2f us | "
         "Free: %8.2f us | Total: %9.2f us\n",
         n, (double)t_create_insert / iters / 1000.0,
         (double)t_search / iters / 1000.0, (double)t_free / iters / 1000.0,
         (double)(t_create_insert + t_search + t_free) / iters / 1000.0);
}

int main(void) {
  int word_counts[] = {20, 500, 5000, 25000, 100000, 250000};
  int iters[] = {50000, 2000, 200, 40, 10, 4};
  int num_tests = sizeof(word_counts) / sizeof(word_counts[0]);

  printf("=== Trie Implementation Benchmark (Word length = 10) ===\n\n");

  for (int i = 0; i < num_tests; ++i) {
    int n = word_counts[i];
    char **words = generate_words(n, 10);

    bench_v1(words, n, iters[i]);
    bench_v2(words, n, iters[i]);
    printf("-------------------------------------------------------------------"
           "--------------------------------------\n");

    free_words(words, n);
  }

  return 0;
}
