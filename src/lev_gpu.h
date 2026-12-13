#pragma once
#include <cstddef>
#include <cstdint>
#ifdef __CUDACC__
__host__ __device__
#endif
inline size_t lev_stride(int pairs) { return (pairs + 7) & ~7; }   // u16 slots per batch in the result

// words: batches*nwords C strings; word i has the same length in every batch.
// Returns host memory: for batch b, pairs (i<j) in order start at b * lev_stride(nwords*(nwords-1)/2).
void lev_gpu_init(int max_batches);
const uint16_t *lev_gpu_run(const char *const *words, int nwords, int batches);
