#pragma once
// Same interface as the C entry in bddicken/languages, so lev_cpu.cpp also runs in that suite's harness.
// Distances of all pairs (i<j) in order. The caller frees both the array and the struct.
// Uses every core; set LEV_THREADS to change that. Not reentrant.
extern "C" {
typedef struct { long *distances; int count; } distances_result_t;
distances_result_t *distances(char **words, int word_count);
}
