// CPU counterpart of bench_gpu.cpp. Timed region: one call, C strings -> all distances of one batch.
// Consecutive calls get different text (its own random renaming of the alphabet plus,
// for odd batches, reversed words), both of which leave the true distances
// unchanged, so results are checked against the reference matrix.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#include "lev_cpu.h"
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }
static int ref(const std::string &a, const std::string &b) {   // plain Wagner-Fischer
  std::vector<int> p(b.size() + 1), c(b.size() + 1); std::iota(p.begin(), p.end(), 0);
  for (size_t i = 1; i <= a.size(); i++) { c[0] = i;
    for (size_t j = 1; j <= b.size(); j++) c[j] = std::min({p[j] + 1, c[j - 1] + 1, p[j - 1] + (a[i - 1] != b[j - 1])});
    std::swap(p, c); }
  return p[b.size()];
}
int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s words.txt [batches=64] [runs=10000] [shuffle_seed]\n", argv[0]); return 1; }
  int B = argc > 2 ? atoi(argv[2]) : 64, runs = argc > 3 ? atoi(argv[3]) : 10000;
  std::vector<std::string> w; { std::ifstream f(argv[1]); std::string l; while (std::getline(f, l)) if (!l.empty()) w.push_back(l); }
  if (argc > 4) { std::mt19937 r(atoi(argv[4])); std::shuffle(w.begin(), w.end(), r); }
  const int n = w.size(); std::vector<int> want;
  for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) want.push_back(ref(w[i], w[j]));
  long sum = std::accumulate(want.begin(), want.end(), 0L); const int P = want.size();
  std::mt19937 rng(1); std::vector<std::string> all; std::string alpha;
  for (auto &x : w) alpha += x; std::sort(alpha.begin(), alpha.end()); alpha.erase(std::unique(alpha.begin(), alpha.end()), alpha.end());
  for (int b = 0; b < B; b++) { std::string p = alpha; if (b) std::shuffle(p.begin(), p.end(), rng);
    char m[256]; for (size_t i = 0; i < p.size(); i++) m[(uint8_t)alpha[i]] = p[i];
    for (auto x : w) { for (char &c : x) c = m[(uint8_t)c]; if (b & 1) std::reverse(x.begin(), x.end()); all.push_back(x); } }
  std::vector<char *> ptr; for (auto &x : all) ptr.push_back(x.data());
  std::vector<double> t; long bad = 0;
  for (int r = 0; r < runs + 500; r++) {
    double a = now(); distances_result_t *o = distances(&ptr[(size_t)(r % B) * n], n); double e = now();
    if (r >= 500) t.push_back(e - a);
    if (r % 49 == 0) for (int k = 0; k < P; k++) bad += o->distances[k] != want[k];   // 49: visits every batch
    free(o->distances); free(o);
  }
  double mean = std::accumulate(t.begin(), t.end(), 0.0) / t.size(); std::sort(t.begin(), t.end());
  printf("words=%d pairs=%d checksum=%ld batches=%d runs=%d wrong=%ld\n", n, P, sum, B, runs, bad);
  printf("per batch: mean %.1f us  median %.1f  p10 %.1f  min %.1f  p99 %.1f\n",
         mean, t[t.size() / 2], t[t.size() / 10], t[0], t[t.size() * 99 / 100]);
  return bad != 0;
}
