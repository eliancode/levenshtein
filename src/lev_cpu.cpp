// All-pairs Levenshtein on x86-64 with AVX2. Hot loops: gen_cpu_kernels.py, which writes the assembly.
// Every call recomputes everything from the words; nothing is cached between calls.
//
// SHORTCUTS=1 adds two exact shortcuts:
//  - one-letter words ("aaaa"): d = max(m,n) - min(m, count of that letter in the other word)
//  - equal-length long words: skip blocks no optimal path can enter. The skip uses a guessed
//    bound K; each run proves its result (d <= K) or is redone with no skipping.
#include <array>
#include <atomic>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <linux/futex.h>
#include <malloc.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include <immintrin.h>
#include "lev_cpu.h"
#ifndef SPLIT
#define SPLIT 2
#endif
#ifndef SHORTCUTS
#define SHORTCUTS 1
#endif

using u8 = uint8_t; using u32 = uint32_t; using u64 = uint64_t; using i64 = long long;
using StackFn = void(const u8*, long, const u32*, const void*, void*, const void*);
using AnyFn = void(const u8*, long, const u32*, const void*, void*, const void*, long);
extern "C" {
AnyFn stkany_0, stkany_1;
StackFn flat1, flat2, flat3, flat4;
extern StackFn* const stk_table[17][17];  // [rows][first masked row]
}
namespace {
constexpr int B = 63, MAXR = 16;
constexpr u64 LOW63 = ~u64(0) >> 1, TOP = ~LOW63;
StackFn* const flat[5] = {nullptr, flat1, flat2, flat3, flat4};

struct alignas(32) Vec { u64 l[4]; };
struct State { Vec p, m; };

// Aligned scratch that only grows.
template <class T> struct Buf {
  T* p = nullptr; size_t cap = 0;
  T* need(size_t n) {
    if (n > cap) { free(p); cap = n + n / 2 + 8; p = (T*)aligned_alloc(4096, (cap * sizeof(T) + 4095) & ~size_t(4095)); }
    return p;
  }
};

// Rows [plain, R) have masks.
inline void run_stack(int plain, const u8* t, long n, const u32* off, const Vec* tbl, State* st, const Vec* masks, int R) {
  if (R <= MAXR) {
    long e = n & ~3L;
    if (e) stk_table[R][plain](t, e, off, tbl, st, masks);
    t += e; n -= e;
  }
  if (n) (plain < R ? stkany_1 : stkany_0)(t, n, off, tbl, st, masks, R);
}

int nthreads = 0;

// Blocks of 63 rows, with room for two guard bits on top of the last one.
constexpr int blocks_of(int len) { return len <= B ? 1 : (len + 2 + B - 1) / B; }
// Rows of block k that belong to a word. The last block may hold guard bits only (length 62 or 0 mod 63),
// and the one before it is then not necessarily full.
constexpr u64 rows_mask(int len, int k) { const int n = len - B * k; return n <= 0 ? 0 : n >= B ? LOW63 : (u64(1) << n) - 1; }
struct Word { const u8* s; int len, idx, rank, blocks; bool operator==(const Word&) const = default; };

/// Match masks: one row of vectors per letter that occurs in a pattern; row 0 serves all others.
/// Everything a kernel touches sits in one contiguous block: offsets, lane masks, state, masks by
/// letter. Separate buffers can collide in Zen 1's L1 way predictor, which made whole runs up to 2x
/// slower depending on where malloc happened to put them. Tables are private to a thread: building
/// one per thread costs less than moving a shared one between cores.
struct Table {
  Buf<Vec> buf; u32* off; Vec *mask, *t; State* state; u32 bytes, next; int rows, stackRows;
  static size_t pad(size_t vecs) { return (vecs + 3) & ~size_t(3); }
  void clear(Vec* v) {  // stack rows keep bit 63 set: see gen_cpu_kernels.py
    const __m256i top = _mm256_set1_epi64x(i64(TOP)); int r = 0;
    for (; r < stackRows; ++r) _mm256_store_si256((__m256i*)v + r, top);
    for (; r < rows; ++r) _mm256_store_si256((__m256i*)v + r, _mm256_setzero_si256());
  }
  void reset(int rows_, int stackRows_) {
    rows = rows_; stackRows = stackRows_; bytes = u32(rows * sizeof(Vec));
    Vec* p = buf.need(32 + pad(rows) + pad(2 * rows) + size_t(257) * rows);
    off = (u32*)p; mask = p + 32; state = (State*)(mask + pad(rows)); t = (Vec*)state + pad(2 * rows);
    memset(off, 0, 1024); memset(mask, 0, rows * sizeof(Vec)); clear(t); next = bytes;
  }
  /// Sets one bit per letter, upward from `bit`, in one 64-bit lane of one row.
  __attribute__((always_inline)) void put(const u8* s, int n, int row, int lane, u64 bit) {
    char* base = (char*)t + row * sizeof(Vec) + lane * 8; u32 nx = next;
    for (const u8* e = s + n; s != e; ++s, bit += bit) {
      u32 o = off[*s];
      if (__builtin_expect(!o, 0)) { o = off[*s] = nx; clear((Vec*)((char*)t + o)); nx += bytes; }
      *(u64*)(base + o) |= bit;
    }
    next = nx;
  }
  void word(const u8* s, int n, int row, int lane) {
    for (; n > B; s += B, n -= B) put(s, B, row++, lane, 1);
    put(s, n, row, lane, 1);
  }
  void wipe_lane(int lane, u64 to) {
    for (char *p = (char*)t + lane * 8, *e = p + next; p != e; p += sizeof(Vec)) *(u64*)p = to;
  }
};

struct Place { int w, row, lane, shift; u64 mask; int idx, rank, blocks; };  // row is global over a layout's stacks, then its flats
struct Layout {
  std::vector<Place> places;
  struct Stack { int rows, plain; };
  std::vector<Stack> stacks;  // plain: leading rows that need no mask
  int stackRows = 0, rows = 0;
  std::vector<int> top;       // highest rank in each flat vector; never increases
  Table tbl; u32 call = 0;  // the call it was built for
};

struct Job {
  std::vector<Word> pool; std::vector<Word*> w, unary;  // w: non-trivial words by length
  int count; u32 call = 0; int S, mid, gb; long* out; // ranks: [0,S) one block, [gb,N) longest length group, [mid,gb) see ties()
 
  // Cores first write distances to one compact row per text, then merge tasks fill the output in
  // contiguous pieces. Writing the output directly made cores fight over its cache lines.
  // Row: rank of the longer word, then the one-letter words. Rows only hold what they need and start on
  // cache lines: every merging core has to fetch the table from the others, so its size matters.
  // 16-bit cells unless some word is too long for them.
  Buf<u32> cells; std::vector<size_t> row; bool wide; std::vector<int> pos;
  void set(int longer, int col, long d) {
    const size_t at = row[longer] + col; if (wide) cells.p[at] = u32(d); else ((uint16_t*)cells.p)[at] = uint16_t(d);
  }
} J;

// Tasks are claimed in list order. Only merges wait, and they come last.
struct Task { enum K : u8 { Ties, Mid, Rest, Small, Stack, Flat, Merge } k; int a, b; int q = 0, m = 0, d = 0; bool operator==(const Task&) const = default; };
std::vector<Task> tasks;

/// Hands freshly computed setup data to the workers. Storing a value that is already there would still
/// take its cache line away from every other core, so equal values are not stored again.
template <class T> void publish(std::vector<T>& to, const std::vector<T>& from) {
  const size_t n = from.size(); if (to.size() != n) to.resize(n);
  for (size_t i = 0; i < n; ++i) if (!(to[i] == from[i])) to[i] = from[i];
}

/// Bit layout: long words stacked first-fit, short words in the holes, the rest in flat lanes.
/// Fields are separated by two zero-masked guard bits, which absorb every carry between them.
void plan(Layout& L, Word* const* ws, int n, bool longs, bool fill) {
  static thread_local std::vector<std::array<int, 4>> used; // per stack row and lane: bits taken
  L.places.clear(); L.stacks.clear(); used.clear();
  struct S { int h, base; int f[4]; }; static thread_local std::vector<S> stacks; stacks.clear();
  int H = 0;
  if (longs) for (int i = n - 1; i >= 0 && ws[i]->blocks > 1; --i) {
    int b = ws[i]->blocks; if (!H) H = b;
    S* at = nullptr; int lane = 0;
    int best = 99;  // the lane that grows its stack least, then the fullest one
    for (S& s : stacks) for (int l = 0; l < 4; ++l) if (s.f[l] + b <= H) {
      int grow = std::max(0, s.f[l] + b - s.h); if (grow < best) best = grow, at = &s, lane = l;
    }
    if (!at) stacks.push_back({0, 0, {0, 0, 0, 0}}), at = &stacks.back(), lane = 0;
    L.places.push_back({i, int(at - stacks.data()), lane, at->f[lane], 0, 0, 0, 0});
    at->f[lane] += b; at->h = std::max(at->h, at->f[lane]);
  }
  int rows = 0;
  for (S& s : stacks) s.base = rows, rows += s.h, L.stacks.push_back({s.h, 0});
  L.stackRows = rows; used.assign(rows, {0, 0, 0, 0});
  for (Place& p : L.places) {
    p.row = stacks[p.row].base + p.shift; p.shift = 0;
    int b = ws[p.w]->blocks;
    for (int k = 0; k < b; ++k) used[p.row + k][p.lane] = k + 1 < b ? (ws[p.w]->len - B * k >= B ? 64 : 65) : ws[p.w]->len - B * k + 2;  // 65: taken, but needs its mask
  }
  int lanes = 0;
  static thread_local std::vector<int> fl; fl.clear();
  if (fill) for (int i = n - 1; i >= 0; --i) if (ws[i]->blocks == 1) {
    int len = ws[i]->len, br = -1, bl = 0, best = 99;
    for (int r = 0; r < rows; ++r) for (int l = 0; l < 4; ++l) {
      int rest = B - 2 - used[r][l] - len; if (rest >= 0 && rest < best) best = rest, br = r, bl = l;
    }
    if (br >= 0) { L.places.push_back({i, br, bl, used[br][bl], 0, 0, 0, 0}); used[br][bl] += len + 2; continue; }
    int k = 0; while (k < lanes && fl[k] + len > 64) ++k;
    if (k == lanes) fl.push_back(0), ++lanes;
    L.places.push_back({i, rows + k / 4, k % 4, fl[k], 0, 0, 0, 0}); fl[k] += len + 2;
  }
  for (int i = 0; i < int(stacks.size()); ++i) {
    int& u = L.stacks[i].plain; auto full = [&](int r) { for (int x : used[stacks[i].base + r]) if (x != 64) return false; return true; };
    while (u < stacks[i].h && full(u)) ++u;
  }
  L.rows = rows + (lanes + 3) / 4; L.top.assign(L.rows - rows, -1);
  L.tbl.reset(L.rows, L.stackRows); Vec* M = L.tbl.mask;
  for (Place& p : L.places) {
    const Word& w = *ws[p.w]; const int b = w.blocks;
    for (int k = 0; k + 1 < b; ++k) M[p.row + k].l[p.lane] = rows_mask(w.len, k);
    p.mask = rows_mask(w.len, b - 1) << p.shift; p.idx = w.idx; p.rank = w.rank; p.blocks = b;
    M[p.row + b - 1].l[p.lane] |= p.mask;
    if (p.row >= rows) L.top[p.row - rows] = std::max(L.top[p.row - rows], w.rank);
  }
}

void fill_table(Layout& L, Word* const* ws) {
  for (const Place& p : L.places) {
    const Word& w = *ws[p.w];
    if (w.blocks == 1) L.tbl.put(w.s, w.len, p.row, p.lane, u64(1) << p.shift);
    else L.tbl.word(w.s, w.len, p.row, p.lane);
  }
}

inline int pops(const State& s, int lane, u64 mask) {
  return int(_mm_popcnt_u64(s.p.l[lane] & mask)) - int(_mm_popcnt_u64(s.m.l[lane] & mask));
}

/// Runs text t over layout rows [r0, r1): whole stacks, then flats. Reports the pairs in which the
/// pattern is the shorter word, or with `longer` the ones in which it is the longer word.
void run_layout(Layout& L, const Word& t, int r0, int r1, bool longer = false) {
  State* st = L.tbl.state;
  const Vec *M = L.tbl.mask, *T = L.tbl.t;
  for (int r = r0; r < r1; ++r) st[r].p = M[r], memset(&st[r].m, 0, sizeof(Vec));
  if (r0 < L.stackRows) { int r = 0; for (auto [h, plain] : L.stacks) run_stack(plain, t.s, t.len, L.tbl.off, T + r, st + r, M + r, h), r += h; }
  for (int r = L.stackRows; r < r1;) {
    const int left = r1 - r, k = left == 5 ? 3 : std::min(left, 4);
    flat[k](t.s, t.len, L.tbl.off, T + r, st + r, M + r); r += k;
  }
  for (const Place& p : L.places) {
    if (p.row < r0 || p.row >= r1 || p.rank == t.rank || (p.rank > t.rank) != longer) continue;
    long d = t.len; const State* q = st + p.row;
    for (int k = 1; k < p.blocks; ++k) d += pops(*q++, p.lane, LOW63);
    d += pops(*q, p.lane, p.mask);
    J.set(std::max(p.rank, t.rank), std::min(p.rank, t.rank), d);
  }
}

template <class C> void unary_pairs_(const Word& t) {
  C cnt[256]; memset(cnt, 0, sizeof cnt); for (int x = 0; x < t.len; ++x) ++cnt[t.s[x]];
  int col = t.rank;
  for (const Word* u : J.unary) {
    const int m = u->len, c = m ? int(cnt[u->s[0]]) : 0;
    J.set(t.rank, col++, std::max(m, t.len) - std::min(m, c));
  }
}
void unary_pairs(const Word& t) {
  if (J.unary.empty()) return;
  if (t.len < 256) unary_pairs_<u8>(t); else unary_pairs_<u32>(t);
}

/// Four patterns of m letters against text t, m >= n. Returns false when bound K proved too low.
/// Invariant: a path leaving the computed region costs at least K, counting the insertions needed to
/// get back to the final diagonal m - n. Rows above `lo` are frozen at the column where they were
/// dropped, so d = n + popcounts over all rows still holds.
bool pruned_run(const Word& t, int m, const Vec* T, const u32* off, State* st, long K, long* d) {
  const int n = t.len, H = blocks_of(m), skew = m - n;
  for (int r = 0; r < H; ++r) memset(&st[r].p, -1, sizeof(Vec)), memset(&st[r].m, 0, sizeof(Vec));
  if (K == LONG_MAX) run_stack(H, t.s, n, off, T, st, nullptr, H);
  else {
    // Both bounds move by at most 2 per column, so each check also says when to look again.
    long top[4] = {0, 0, 0, 0}, bot = 0;  // D above row lo per lane; least D below row hi-1
    int lo = 0, hi = 0, j = 0, dropAt = 0, growAt = 0; constexpr int GROW = 24, DROP = 32, EARLY = 16;
    while (j < n) {
      if (j + EARLY >= dropAt) for (;;) {  // drop the top row once everything right of it is hopeless
        long v[4], mn = LONG_MAX; const int i = B * (lo + 1);
        if (lo + 1 >= hi || j < i - skew) { dropAt = std::max(i - skew, j + DROP); break; }
        for (int l = 0; l < 4; ++l) v[l] = top[l] + pops(st[lo], l, LOW63), mn = std::min(mn, v[l]);
        if (const long need = K - (mn + skew + j - i); need > 0) { dropAt = j + std::max(int(need / 2), DROP); break; }
        for (int l = 0; l < 4; ++l) top[l] = v[l];
        ++lo;
      }
      if (hi < H && j + EARLY >= growAt) {  // row hi stays out while entering it this early is hopeless
        if (hi > lo) {
          bot = LONG_MAX;
          for (int l = 0; l < 4; ++l) { long v = top[l]; for (int r = lo; r < hi; ++r) v += pops(st[r], l, LOW63); bot = std::min(bot, v); }
        }
        long slack = 0;
        while (hi < H && (slack = bot + B * hi - j - skew - K) < 2 * GROW) ++hi, bot += B;
        growAt = hi < H ? j + int(slack / 2) : n + EARLY + 1;
      }
      const int to = std::min({n, dropAt, growAt}), step = to == n ? n - j : (to - j) & ~3;
      run_stack(hi - lo, t.s + j, step, off, T + lo, st + lo, nullptr, hi - lo);
      j += step; for (long& v : top) v += step;
    }
    if (hi < H) return false;
  }
  long worst = 0;
  for (int l = 0; l < 4; ++l) {
    d[l] = n; for (int r = 0; r < H; ++r) d[l] += pops(st[r], l, rows_mask(m, r));
    worst = std::max(worst, d[l]);
  }
  return worst <= K;
}

void store(const Word& a, const Word& b, long d) {
  J.set(std::max(a.rank, b.rank), std::min(a.rank, b.rank), d);
}

/// Distances from t to the four m-letter patterns in T. The first bound is a guess for random-like
/// text; a run that cannot prove its result with it is redone without skipping.
void four(const Word& t, int m, Table& T, long* d) {
  const long guess = m - t.len + (2 * t.len > m ? t.len - t.len / 12 : t.len * 7 / 10);
  if (!SHORTCUTS || !pruned_run(t, m, T.t, T.off, T.state, guess, d)) pruned_run(t, m, T.t, T.off, T.state, LONG_MAX, d);
}

/// Texts q0 .. q0+m-1 of the length group at b (g words), each against the words d0 .. d0+3 places
/// further round the cycle. Consecutive texts share three patterns, so the table rolls.
/// In the longest group, every fourth table also serves the mid-length words [mid, gb) as texts:
/// together those tables cover group positions 1 .. 4*((g-1)/4); the Rest tasks take the others.
void ties(int b, int g, int q0, int m, int d0) {
  static thread_local Table T;
  const int H = J.w[b]->blocks, n = J.w[b]->len; const bool roll = g >= 5; long d[4];
  for (int q = q0; q < q0 + m; ++q) {
    const Word& t = *J.w[b + q]; const int last = g % 2 || q < g / 2 ? g / 2 : g / 2 - 1;
    auto pat = [&](int l) -> const Word& { return *J.w[b + (q + (roll ? d0 + l : std::min(d0 + l, last))) % g]; };
    auto lane = [&](int l) { return roll ? (q + d0 + l) % 4 : l; };
    if (q == q0 || !roll) { T.reset(H, H); for (int l = 0; l < 4; ++l) T.word(pat(l).s, n, 0, lane(l)); }
    else T.wipe_lane(lane(3), TOP), T.word(pat(3).s, n, 0, lane(3));
    four(t, n, T, d);
    for (int l = 0; l < 4 && d0 + l <= last; ++l) store(t, pat(l), d[lane(l)]);
    if (b == J.gb && d0 == 1 && q % 4 == 0 && q + 4 < g) for (int i = J.mid; i < J.gb; ++i) {
      four(*J.w[i], n, T, d); for (int l = 0; l < 4; ++l) store(*J.w[i], pat(l), d[lane(l)]);
    }
  }
}

int group_begin(int r) { while (r > 0 && J.w[r - 1]->len == J.w[r]->len) --r; return r; }

void merge(int i0, int i1);

/// This thread's layout for the current call, built on first use.
/// All: shorter words, for the longest length group. Below: shorter words, for the texts [mid, gb).
/// Mids: the words [mid, gb), for the longest words that ties() leaves over. Shorts: one-block words.
enum Kind { All, Below, Mids, Shorts };
Layout& layout(Kind k) {
  static thread_local Layout own[4]; Layout& L = own[k];
  if (L.call == J.call) return L;
  L.call = J.call;
  const int lo = k == Mids ? J.mid : 0, hi = k == All ? J.mid : k == Below ? J.gb - 1 : k == Mids ? J.gb : J.S;
  plan(L, J.w.data() + lo, hi - lo, k != Shorts, k != Mids); fill_table(L, J.w.data() + lo);
  return L;
}

void execute(const Task& k) {
  switch (k.k) {
    case Task::Ties: ties(k.a, k.b, k.q, k.m, k.d); break;
    case Task::Stack: { Layout& L = layout(All); run_layout(L, *J.w[k.a], 0, L.stackRows); } break;
    case Task::Flat: {  // all flat rows (b = 0), or one half of them
      Layout& L = layout(All); const int half = L.stackRows + (L.rows - L.stackRows) / 2;
      if (k.b != 1) unary_pairs(*J.w[k.a]);
      run_layout(L, *J.w[k.a], k.b == 2 ? half : L.stackRows, k.b == 1 ? half : L.rows);
    } break;
    case Task::Mid: for (int i = k.a; i < k.b; ++i) { Layout& L = layout(Below); unary_pairs(*J.w[i]); run_layout(L, *J.w[i], 0, L.rows); } break;
    case Task::Rest: { Layout& L = layout(Mids); run_layout(L, *J.w[k.a], 0, L.rows); } break;
    case Task::Small: for (int i = k.a; i < k.b; ++i) {
      const Word& t = *J.w[i]; unary_pairs(t);
      if (i < J.S) {  // the longer word is the pattern: long texts then need few vectors
        Layout& L = layout(Shorts); int r = 0; while (r < L.rows && L.top[r] > i) ++r;
        if (r) run_layout(L, t, 0, r, true);
        continue;
      }
      if (J.S) { Layout& L = layout(Shorts); run_layout(L, t, 0, L.rows); }
      if (const int b = group_begin(i); b > J.S) {  // its own stack of shorter long words
        static thread_local Layout L;
        plan(L, J.w.data(), b, true, false); fill_table(L, J.w.data()); run_layout(L, t, 0, L.rows);
      }
    } break;
    case Task::Merge: merge(k.a, k.b); break;
  }
}

// ---- worker pool: workers spin between calls, then sleep on a futex after ~1 ms ----
struct alignas(64) Pad { std::atomic<u32> v{0}; };
Pad gen, next_, done, sleepers; int ntasks = 0, nwork = 0;  // nwork: tasks before the first merge
long futex(std::atomic<u32>* a, int op, u32 v) { return syscall(SYS_futex, a, op | FUTEX_PRIVATE_FLAG, v, nullptr, nullptr, 0); }
// next_ packs the low 16 bits of the generation with the task index, so a late worker can't claim stale work.
void drain(u32 g) {
  for (;;) {
    u32 x = next_.v.load(std::memory_order_acquire);
    if ((x >> 16) != (g & 0xffff) || int(x & 0xffff) >= ntasks) return;
    if (!next_.v.compare_exchange_weak(x, x + 1, std::memory_order_acq_rel)) continue;
    execute(tasks[x & 0xffff]); done.v.fetch_add(1, std::memory_order_release);
  }
}
void worker() {
  u32 seen = 0;
  for (;;) {
    u32 g; int spin = 0;
    while ((g = gen.v.load(std::memory_order_acquire)) == seen) {
      _mm_pause();
      if (++spin > 30000) { sleepers.v.fetch_add(1); futex(&gen.v, FUTEX_WAIT, seen); sleepers.v.fetch_sub(1); spin = 0; }
    }
    seen = g; drain(g);
  }
}
/// Fills output rows [i0, i1) once every task listed before the merges is done.
template <class Cell> void fill_output(int i0, int i1) {
  const int N = int(J.w.size()), *pos = J.pos.data(), n = J.count; const size_t* row = J.row.data(); const Cell* M = (const Cell*)J.cells.p;
  long* out = J.out + long(i0) * (2L * n - i0 - 1) / 2;
  for (int i = i0; i < i1; ++i) {
    const int a = pos[i];
    if (a < N) for (int j = i + 1; j < n; ++j) { const int b = pos[j]; *out++ = b < a ? M[row[a] + b] : b >= N ? M[row[a] + a + b - N] : M[row[b] + a]; }
    else for (int j = i + 1; j < n; ++j) {
      const int b = pos[j]; if (b < N) { *out++ = M[row[b] + b + a - N]; continue; }
      const Word &x = J.pool[i], &y = J.pool[j]; const int m = x.len, k = y.len;  // both one-letter words
      *out++ = std::max(m, k) - (m && k && x.s[0] == y.s[0] ? std::min(m, k) : 0);
    }
  }
}
void merge(int i0, int i1) {
  if (nthreads > 1) while (int(done.v.load(std::memory_order_acquire)) < nwork) _mm_pause();
  if (J.wide) fill_output<u32>(i0, i1); else fill_output<uint16_t>(i0, i1);
}
int threads() {
  if (!nthreads) {
    const char* e = getenv("LEV_THREADS"); nthreads = e ? std::max(1, atoi(e)) : std::max(1u, std::thread::hardware_concurrency());
    for (int i = 1; i < nthreads; ++i) std::thread(worker).detach();
  }
  return nthreads;
}
void run_tasks() {
  // The task counter has 16 bits; larger lists (about 65k+ words) go in slices.
  static std::vector<Task> full; 
  if (tasks.size() > 60000) {
    full.swap(tasks);
    for (size_t i = 0; i < full.size(); i += 60000) { tasks.assign(full.begin() + i, full.begin() + std::min(full.size(), i + 60000)); run_tasks(); }
    full.clear(); return;
  }
  if (nthreads == 1) { for (Task& t : tasks) execute(t); return; }
  ntasks = int(tasks.size()); nwork = ntasks; while (nwork && tasks[nwork - 1].k == Task::Merge) --nwork;
  done.v.store(0, std::memory_order_relaxed);
  u32 g = gen.v.load(std::memory_order_relaxed) + 1;
  next_.v.store(g << 16, std::memory_order_release); gen.v.store(g);
  if (sleepers.v.load()) futex(&gen.v, FUTEX_WAKE, INT_MAX);
  drain(g);
  while (int(done.v.load(std::memory_order_acquire)) < ntasks) _mm_pause();
}

/// strlen, also reporting whether all letters are the same. Aligned loads never cross into the next page.
__attribute__((no_sanitize("address"))) int scan(const u8* s, bool& same) {
  const __m256i zero = _mm256_setzero_si256(), first = _mm256_set1_epi8(char(*s));
  const uintptr_t a = uintptr_t(s) & ~uintptr_t(31); const int skip = int(uintptr_t(s) - a);
  const __m256i* p = (const __m256i*)a; u32 keep = ~u32(0) << skip, diff = 0;
  for (;; ++p, keep = ~u32(0)) {
    const __m256i v = _mm256_load_si256(p);
    const u32 z = u32(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, zero))) & keep, d = ~u32(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, first))) & keep;
    if (z) { same = !(diff | (d & (z - 1) & ~z)); return int((const u8*)p - s) + __builtin_ctz(z); }
    diff |= d;
  }
}
}  // namespace

extern "C" distances_result_t* distances(char** words, int count) {
  // Grow the heap in large steps so transparent huge pages back it: the caller keeps every result,
  // so each call writes fresh memory, and 4 KB first-touch faults alone cost about 14 us.
  static const int once = mallopt(M_TOP_PAD, 64 << 20); (void)once;
  auto* r = (distances_result_t*)malloc(sizeof(distances_result_t));
  r->count = count * (count - 1) / 2;
  r->distances = (long*)malloc(sizeof(long) * std::max(1, r->count));
  // This thread's own copies, filled anew on every call and then published.
  static std::vector<Word> pool; static std::vector<Word*> ws, unary; static std::vector<Task> todo;
  static std::vector<size_t> row; static std::vector<int> pos; static std::vector<u64> key;
  J.count = count; J.out = r->distances; pool.resize(count); J.pool.resize(count); ws.clear(); unary.clear(); key.clear();
  int longest = 0, S = 0;
  for (int i = 0; i < count; ++i) {
    Word& w = pool[i]; bool same; w.s = (const u8*)words[i]; w.len = scan(w.s, same); w.idx = i; w.rank = w.blocks = 0; longest = std::max(longest, w.len);
    if (w.len == 0 || (SHORTCUTS && same)) unary.push_back(&J.pool[i]);
    else key.push_back(u64(w.len) << 32 | u32(i));
  }
  for (size_t i = 1; i < key.size() && key.size() < 200; ++i) { u64 x = key[i]; size_t k = i; for (; k && key[k - 1] > x; --k) key[k] = key[k - 1]; key[k] = x; }
  if (key.size() >= 200) std::sort(key.begin(), key.end());
  for (u64 k : key) {
    Word& w = pool[u32(k)]; w.rank = int(ws.size()); ws.push_back(&J.pool[u32(k)]);
    w.blocks = blocks_of(w.len); S += w.blocks == 1;
  }
  publish(J.pool, pool); publish(J.w, ws); publish(J.unary, unary); J.S = S;
  // The longest length group shares one layout of all shorter words if that pays for building it.
  const int N = int(J.w.size());
  const int gb = J.gb = N > S ? group_begin(N - 1) : N; const bool shared = N - gb >= 3 && gb > 0;
  const int cores = threads(); J.wide = longest > 65535;
  J.mid = gb;  // with five or more longest words, words of three or more blocks switch roles
  if (shared && N - gb >= 5) while (J.mid > S && J.w[J.mid - 1]->blocks >= 3) --J.mid;
  ++J.call; todo.clear();
  for (int e = N; e > S;) {
    const int b = group_begin(e - 1), g = e - b, sets = (g / 2 + 3) / 4, chunk = std::clamp(g * sets / cores + 1, 1, 8);
    for (int d = 1; d <= g / 2; d += 4)
      for (int q = 0; q < g; q += chunk) todo.push_back({Task::Ties, b, g, q, std::min(chunk, g - q), d});
    e = b;
  }
  // Related small texts stay together so that one core builds and keeps their layout.
  auto chunks = [&](Task::K k, int lo, int hi, int least) {
    const int c = std::max(least, (hi - lo) / (cores * 8) + 1);
    for (int e = hi; e > lo; e -= std::min(c, e - lo)) todo.push_back({k, std::max(lo, e - c), e});
  };
  chunks(Task::Mid, J.mid, gb, 4);
  if (J.mid < gb) for (int q = 0; q < N - gb; ++q) if (q == 0 || q > (N - gb - 1) / 4 * 4) todo.push_back({Task::Rest, gb + q, 0});
  if (shared) { chunks(Task::Small, S, J.mid, 8); chunks(Task::Small, 0, S, 32); }
  else { chunks(Task::Small, S, N, 1); chunks(Task::Small, 0, S, 8); }
  if (shared) for (int i = gb; i < N; ++i) todo.push_back({Task::Stack, i, 0});
  // The last ones are split: the call ends when the slowest core does, so it should end on small tasks.
  if (shared) for (int i = gb, split = cores > 1 ? std::max(gb, N - SPLIT) : N; i < N; ++i) {
    if (i < split) todo.push_back({Task::Flat, i, 0}); else todo.push_back({Task::Flat, i, 2}), todo.push_back({Task::Flat, i, 1});
  }
  row.resize(N + 1); pos.resize(count); size_t cells = 0;
  for (int i = 0; i <= N; ++i) row[i] = cells, cells += (i + J.unary.size() + 31) & ~size_t(31);
  J.cells.need(cells);
  for (int i = 0; i < N; ++i) pos[J.w[i]->idx] = i;
  for (size_t i = 0; i < J.unary.size(); ++i) pos[J.unary[i]->idx] = N + int(i);
  for (long i = 0, r0 = 0, acc = 0, part = r->count / (cores) + 1; i < count; ++i)
    if ((acc += count - 1 - i) >= part || i == count - 1) todo.push_back({Task::Merge, int(r0), int(i + 1)}), r0 = i + 1, acc = 0;
  publish(J.row, row); publish(J.pos, pos); publish(tasks, todo);
  run_tasks();
  return r;
}
