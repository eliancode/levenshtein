// Checks every distance against textbook Wagner-Fischer on adversarial word lists.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "lev_cpu.h"
static int naive(const std::string& a, const std::string& b) {
  static std::vector<int> p; p.resize(b.size() + 1); for (size_t j = 0; j <= b.size(); ++j) p[j] = int(j);
  for (size_t i = 1; i <= a.size(); ++i) { int d = p[0]; p[0] = int(i);
    for (size_t j = 1; j <= b.size(); ++j) { int o = p[j]; p[j] = std::min({o + 1, p[j - 1] + 1, d + (a[i - 1] != b[j - 1])}); d = o; } }
  return p[b.size()];
}
int main(int c, char** v) {
  std::mt19937 g(c > 1 ? atoi(v[1]) : 1); const int rounds = c > 2 ? atoi(v[2]) : 300; long pairs = 0;
  auto R = [&](int lo, int hi) { return int(lo + g() % unsigned(hi - lo + 1)); };
  for (int r = 0; r < rounds; ++r) {
    const int n = r % 50 == 0 ? R(0, 2) : R(2, r % 10 == 0 ? 120 : 30), maxlen = std::vector<int>{4, 20, 66, 130, 260, 700, 1300}[R(0, 6)];
    const int sigma = std::vector<int>{1, 2, 4, 26, 62, 255}[R(0, 5)], group = R(0, 3) ? R(1, maxlen) : 0; std::vector<std::string> w;
    static const int edges[] = {0, 1, 61, 62, 63, 64, 65, 123, 124, 125, 126, 127, 128, 187, 188, 189, 190, 250, 251, 252, 1005, 1006, 1007, 1008, 1009, 1070};
    for (int i = 0; i < n; ++i) {
      std::string s; const int kind = R(0, 9); int len = kind < 3 ? R(0, maxlen) : kind < 5 ? std::min(edges[R(0, 25)], maxlen) : group ? group : R(0, maxlen);
      if (kind == 9 && i) {  // an edited copy of an earlier word, so true distances are small
        s = w[R(0, i - 1)]; for (int e = R(0, 8); e-- && !s.empty();) { int at = R(0, int(s.size()) - 1), k = R(0, 2); if (k == 0) s[at] = char(R(1, sigma)); else if (k == 1) s.erase(at, 1); else s.insert(at, 1, char(R(1, sigma))); }
        if (group && R(0, 1)) { while (int(s.size()) < group) s += char(R(1, sigma)); s.resize(group); }
      } else if (kind == 8) s.assign(len, char(R(1, sigma)));                        // one-letter word
      else if (kind == 7) for (int i = 0, per = R(1, 9); i < len; ++i) s += char(1 + (i / per) % sigma);  // periodic
      else { const int shift = R(0, 3) ? 0 : 255 - sigma; for (int i = 0; i < len; ++i) s += char(shift + R(1, sigma)); }
      w.push_back(s);
    }
    std::vector<char*> p; for (auto& s : w) p.push_back(strdup(s.c_str()));
    auto* d = distances(p.data(), n); int k = 0;
    for (int i = 0; i < n; ++i) for (int j = i + 1; j < n; ++j, ++k, ++pairs) if (int e = naive(w[i], w[j]); d->distances[k] != e) {
      printf("MISMATCH round %d pair %d,%d lengths %zu,%zu: got %ld want %d\n", r, i, j, w[i].size(), w[j].size(), d->distances[k], e); return 1; }
    free(d->distances); free(d); for (char* s : p) free(s);
  }
  printf("ok: %d lists, %ld pairs\n", rounds, pairs);
}
