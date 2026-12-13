// Batched all-pairs Levenshtein on an NVIDIA GPU: striped, bit-parallel Wagner-Fischer.
//
// Patterns live in 768-position columns, striped over W words of N*32 bits: position p is bit
// (p / W) of word (p % W). Moving up one pattern position is then a register rename, not a
// shift, and the add-carry of Myers' algorithm becomes a chain of one LOP3 per word:
//     hn[i] = vp[i] & (eq[i] | hn[i-1])
// The chain wraps from the last word to word 0 (shifted by one bit). A first pass finds, for each
// stripe, whether it generates a carry by itself (G) or passes one through (P = all vp set);
// one multi-word addition then resolves every wrap carry at once, and a second pass uses them.
// Words start on a multiple of W, so boundaries only need handling at the wrap.
//
// Two shortcuts, both exact for any input:
//  - a word u made of a single repeated letter c has
//        distance(u, w) = max(|u|,|w|) - min(|u|, count of c in w)
//  - the distance is at most max(|u|,|w|), so corners of the grid that only costlier paths can
//    reach are skipped (long x long pairs, in blocks of 256 positions; see bands())
// Nothing is reused between batches except
// the packing plan, which depends on word lengths and on which words are single-letter.
#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "lev_gpu.h"

#ifndef LANES
#define LANES 64
#endif
#ifndef SPLIT
#define SPLIT 4
#endif
constexpr int N = 3, W = 8, CB = W * N * 32, STR = N * 32;   // stripe depth, positions and stripes per column
constexpr int CSTRIDE = 24, PLANES = 5, DW = 4;            // table words per column; dump = DW uint4 per item
constexpr int MAXCOL = 20, TABLE_WORDS = 11900;
constexpr int WARPS = LANES / 32; static_assert(LANES % 32 == 0);
constexpr int MAXW = 128, MAXP = MAXW * (MAXW - 1) / 2, MAXITEM = 512;

// kind 0: DP       a=slot  lane0 m n=|text|
// kind 1: unary    a=col   lane0 m n cap=|u| u
// kind 2: both     a=u2              n cap   u
struct Pair { uint64_t kind : 2, a : 10, lane0 : 7, m : 10, n : 10, cap : 10, u : 8; };
struct Item { uint16_t text_off, text_len, col, slot; };
struct Plan {
  int npairs, n0, n1, nL, ncol, nslots, img, uoff;            // uoff: image offset of the unary letters
  int lane_first[LANES + 1];
  struct { int j1, j2, len; } band[WARPS];            // rows where a warp skips corners; len = 0: never
  uint32_t start[MAXCOL][N];                          // stripe bits where a word begins
  uint32_t valid[MAXCOL][W][N];                       // positions that hold a character
  alignas(16) Item items[MAXITEM];
  alignas(16) Pair pairs[MAXP + MAXP / 4 + 1];                       // last: used prefix is uploaded, with the u16 output index of each pair behind it
};

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

// ---------------------------------------------------------------- device ----
#define L3(LUT, a, b, c) ({ uint32_t r_; \
  asm("lop3.b32 %0,%1,%2,%3," #LUT ";" : "=r"(r_) : "r"(a), "r"(b), "r"(c)); r_; })
#define UNR _Pragma("unroll") for (int i = 0; i < W; i++)
#define UNN _Pragma("unroll") for (int n = 0; n < N; n++)
#define UNB _Pragma("unroll") for (int n = LO; n < HI; n++)

// bits of word n covered by stripes [l, l + len)
__host__ __device__ __forceinline__ uint32_t span(int l, int len, int n) {
  const int a = l - 32 * n, b = a + len, lo = a > 0 ? a : 0, hi = b < 32 ? b : 32;
  return hi <= lo ? 0 : (~0u << lo) & (~0u >> (32 - hi));
}
__device__ __forceinline__ void csa(uint32_t &hi, uint32_t &lo, uint32_t a, uint32_t b, uint32_t c) {
  hi = L3(0xE8, a, b, c); lo = L3(0x96, a, b, c);
}
// bit-sliced sum of x[0..15] into 5 planes
__device__ __forceinline__ void sum16(const uint32_t *x, uint32_t *p) {
  uint32_t a, b, c, d, e, f, g, t0, t1, t2, u0, u1, u2, v0;
  csa(a, t0, x[0], x[1], x[2]); csa(b, t1, x[3], x[4], x[5]); csa(c, t2, x[6], x[7], x[8]);
  csa(d, u0, x[9], x[10], x[11]); csa(e, u1, x[12], x[13], x[14]);
  csa(f, v0, t0, t1, t2); csa(g, u2, u0, u1, x[15]);          // ones left: v0 u2; twos: a b c d e f g
  uint32_t h; p[0] = v0 ^ u2; h = v0 & u2;                    // twos: + h
  uint32_t A, B, C, D, r, q, w;
  csa(A, r, a, b, c); csa(B, q, d, e, f); csa(C, w, g, h, r); p[1] = q ^ w; D = q & w;   // fours: A B C D
  uint32_t E, y; csa(E, y, A, B, C); p[2] = y ^ D; uint32_t F = y & D;                   // eights: E F
  p[3] = E ^ F; p[4] = E & F;
}
// x + y over N words; returns the carry into every bit
template <int LO, int HI>
__device__ __forceinline__ void carries(uint32_t *c, const uint32_t *x, const uint32_t *y) {
  uint32_t s[N];
  if constexpr (HI - LO == 2)
    asm("{add.cc.u32 %0,%2,%4;\n\taddc.u32 %1,%3,%5;}" : "=&r"(s[LO]), "=r"(s[LO + 1])
        : "r"(x[LO]), "r"(x[LO + 1]), "r"(y[LO]), "r"(y[LO + 1]));
  else asm("{add.cc.u32 %0,%3,%6;\n\taddc.cc.u32 %1,%4,%7;\n\taddc.u32 %2,%5,%8;}" : "=&r"(s[0]), "=&r"(s[1]), "=r"(s[2])
      : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(y[0]), "r"(y[1]), "r"(y[2]));
  UNB c[n] = L3(0x96, s[n], x[n], y[n]);
}

__global__ void __launch_bounds__(LANES)
lev_kernel(const uint8_t *__restrict__ img_all, const Plan *__restrict__ H, uint4 *__restrict__ dump_all,
           uint16_t *__restrict__ out_all, int *__restrict__ err) {
  __shared__ __align__(16) uint32_t tab[TABLE_WORDS];
  __shared__ uint32_t maskA[8], maskL[8];
  __shared__ uint16_t lutL[256], lutS[256];
  uint32_t *flagA = tab, *flagL = tab + 64;
  const int tid = threadIdx.x, b = blockIdx.x;
  const uint8_t *img = img_all + (size_t)b * H->img;
  const uint4 *img16 = (const uint4 *)img;
  const int nL = H->nL, ncol = H->ncol, nS = ncol - nL;
  uint4 *dump = dump_all + (size_t)b * H->nslots * DW;
  uint16_t *out = out_all + (size_t)b * lev_stride(H->npairs);

  // 1. alphabet: characters of long texts get the lowest codes
  for (int i = tid; i < 128; i += LANES) tab[i] = 0;
  __syncthreads();
  for (int g = tid; g < H->img / 16; g += LANES) {
    const uint4 q = img16[g]; const bool isL = g < nL * (CB / 16);
    const uint32_t v[4] = {q.x, q.y, q.z, q.w};
    _Pragma("unroll") for (int i = 0; i < 4; i++) _Pragma("unroll") for (int k = 0; k < 32; k += 8) {
      const uint32_t c = (v[i] >> k) & 255;
      ((uint8_t *)flagA)[c] = 1; if (isL) ((uint8_t *)flagL)[c] = 1;
    }
  }
  __syncthreads();
  if (tid < 8) {
    uint32_t a = 0, l = 0;
    _Pragma("unroll") for (int i = 0; i < 8; i++) {
      a |= ((flagA[tid * 8 + i] * 0x10204080u) >> 28) << (4 * i);
      l |= ((flagL[tid * 8 + i] * 0x10204080u) >> 28) << (4 * i);
    }
    if (tid == 0) a &= ~1u, l &= ~1u;                 // NUL is padding
    maskA[tid] = a; maskL[tid] = l;
  }
  __syncthreads();
  int nLc = 0, nAc = 0;
  _Pragma("unroll") for (int i = 0; i < 8; i++) nLc += __popc(maskL[i]), nAc += __popc(maskA[i]);
  // table L: long-text letters x long columns. table S: all letters x short columns.
  // The last row of each is all zero, for letters that never occur there.
  const int sL = nL * CSTRIDE, sS = nS * CSTRIDE, baseS = (nLc + 1) * sL, used = baseS + nAc * sS;
  if (((used + 3) & ~3) + ((H->npairs + 7) & ~7) / 2 > TABLE_WORDS) { *err = used; return; }
  for (int ch = tid; ch < 256; ch += LANES) {
    int w = ch >> 5, rl = 0, ra = 0;
    _Pragma("unroll") for (int i = 0; i < 8; i++) {
      uint32_t lim = i < w ? ~0u : i == w ? (1u << (ch & 31)) - 1 : 0;
      rl += __popc(maskL[i] & lim); ra += __popc(maskA[i] & ~maskL[i] & lim);
    }
    const bool l = maskL[w] >> (ch & 31) & 1;
    lutL[ch] = (l ? rl : nLc) * sL; lutS[ch] = baseS + (l ? rl : nLc + ra) * sS;
  }
  for (int i = tid * 2; i < used; i += LANES * 2) *(uint2 *)(tab + i) = make_uint2(0, 0);
  __syncthreads();

  // 2. match table: one thread per table word column, so no atomics
  for (int g = tid; g < ncol * 24; g += LANES) {
    const int col = g / 24, cw = g % 24, i = cw % W, n = cw / W; const bool L = col < nL;
    uint32_t *t = tab + (L ? col : col - nL) * CSTRIDE + cw;
    const uint8_t *p = img + col * CB + n * 32 * W + i;
    uint8_t ch[32];
    _Pragma("unroll") for (int k = 0; k < 32; k++) ch[k] = p[k * W];
    _Pragma("unroll") for (int k = 0; k < 32; k++) if (ch[k]) t[L ? lutL[ch[k]] : lutS[ch[k]]] |= 1u << k;
  }
  __syncthreads();

  // 3. the DP: one thread per item, all state in registers
  {
    int it = H->lane_first[tid]; const int itend = H->lane_first[tid + 1];
    uint32_t vp[W][N], vn[W][N], st[N], en[N];
    int rem = 0, slot = 0, col = 0; const uint32_t *tb = tab; const uint16_t *lut = lutS; const uint8_t *tx = img;
    bool live = true; uint32_t ne[W][N];                // match words of the next row, loaded one row early
    UNR UNN ne[i][n] = 0;
    uint32_t code = 0;                                  // table offset of the character after that
    UNR UNN vp[i][n] = ~0u, vn[i][n] = 0;
    UNN st[n] = en[n] = 0;
    uint32_t have = 0;                                  // table offset that ne was loaded from
    auto fetch = [&]<int LO, int HI>(uint32_t off) {
      const uint4 *e = (const uint4 *)(tb + off); have = off;
      UNB _Pragma("unroll") for (int k = 0; k < W; k += 4) {
        const uint4 q = e[(n * W + k) / 4]; ne[k][n] = q.x; ne[k + 1][n] = q.y; ne[k + 2][n] = q.z; ne[k + 3][n] = q.w;
      }
    };
    auto load = [&]() {
      live = it < itend; if (!live) return;
      const Item I = H->items[it++];
      tx = img + I.text_off; rem = I.text_len; slot = I.slot; col = I.col;
      const bool L = col < nL; lut = L ? lutL : lutS; tb = tab + (L ? col : col - nL) * CSTRIDE;
      UNN st[n] = H->start[col][n];
      UNN en[n] = ~(st[n] >> 1 | (n < N - 1 ? st[n + 1] << 31 : 0));   // stripes not right below a word start
      UNR UNN vp[i][n] = ~0u, vn[i][n] = 0;
      fetch.template operator()<0, N>(lut[tx[0]]); code = lut[tx[1]]; tx += 2;
    };
    // LO, HI: blocks of 256 positions to compute. A block not started yet keeps its initial state
    // (cost +1 per position); one already finished stays frozen and feeds +1 per row into the next.
    // Both are real edit paths, so skipping cells that no best path can visit changes nothing.
    auto row = [&]<int LO, int HI>() {
      uint32_t eq[W][N]; UNR UNB eq[i][n] = ne[i][n];
      fetch.template operator()<LO, HI>(code); code = lut[*tx++];                   // past the end this reads other image bytes, unused
      uint32_t G[N], P[N], x[N], y[N], w[N], h[W][N], c[N], d[W][N], p[W][N], z[N];
      UNB G[n] = 0;
      UNR UNB G[n] = L3(0xE0, vp[i][n], eq[i][n], G[n]);                       // vp&(eq|h)
      UNB { P[n] = en[n]; _Pragma("unroll") for (int i = 0; i < W; i += 2) P[n] = L3(0x80, P[n], vp[i][n], vp[i + 1][n]); }
      UNB { y[n] = G[n] & en[n]; x[n] = y[n] | P[n]; }
      carries<LO, HI>(w, x, y);                                                       // hn entering word 0
      UNB c[n] = w[n];
      UNR UNB h[i][n] = c[n] = L3(0xE0, vp[i][n], eq[i][n], c[n]);
      UNR UNB {
        d[i][n] = L3(0xFE, eq[i][n], vn[i][n], i ? h[i - 1][n] : w[n]);        // d0 = eq|vn|hn_in
        p[i][n] = L3(0xF1, vn[i][n], vp[i][n], d[i][n]);                       // hp = vn|~(vp|d0)
      }
      UNB z[n] = (n > LO ? __funnelshift_l(p[W - 1][n - 1], p[W - 1][n], 1) : p[W - 1][n] + p[W - 1][n]) | (LO && n == LO ? 1u : st[n]);
      UNR UNB {
        const uint32_t q = i ? p[i - 1][n] : z[n];
        vp[i][n] = L3(0xF1, i ? h[i - 1][n] : w[n], d[i][n], q);               // vp = hn|~(d0|hp)
        vn[i][n] = d[i][n] & q;
      }
    };
#define ROW(LO, HI) row.template operator()<LO, HI>()
    load();
    if (const auto B = H->band[tid / 32]; B.len) {      // the whole warp starts on long x long items of B.len rows
      for (int j = 0; j < B.j1; j += 2) { ROW(0, 2); ROW(0, 2); }
      fetch.template operator()<2, 3>(have);
      for (int j = B.j1; j < B.j2; j += 2) { ROW(0, 3); ROW(0, 3); }
      for (int j = B.j2; j < B.len; j += 2) { ROW(1, 3); ROW(1, 3); }
      rem = 0;
    }
    while (live) {
      if (!rem) {}
      else if (rem & 1) { ROW(0, N); rem--; }
      else { ROW(0, N); ROW(0, N); rem -= 2; }                  // two rows per trip lets the scheduler overlap them
      if (!rem) {
        // per stripe, count vp + !vn over its characters, as 5 bit planes
        uint32_t o[16] = {0};
        UNN {
          uint32_t v[16], r[PLANES];
          UNR { const uint32_t k = H->valid[col][i][n]; v[i] = vp[i][n] & k; v[W + i] = ~vn[i][n] & k; }
          sum16(v, r);
          _Pragma("unroll") for (int k = 0; k < PLANES; k++) o[k * N + n] = r[k];
        }
        uint4 *D = dump + slot * DW;
        _Pragma("unroll") for (int k = 0; k < DW; k++) D[k] = make_uint4(o[4 * k], o[4 * k + 1], o[4 * k + 2], o[4 * k + 3]);
        load();
      }
    }
  }
  __syncthreads();

  // 4. distances; pairs are sorted by kind, gathered in shared memory, then written to the
  // host in 16-byte pieces (single u16 writes over PCIe are very slow)
  uint32_t *stage = tab + ((used + 3) & ~3); uint16_t *res = (uint16_t *)stage;
  const uint16_t *where = (const uint16_t *)&H->pairs[H->npairs];
  const int n0 = H->n0, n1 = H->n1, np = H->npairs;
#define PAIR(p) const uint2 r_ = *(const uint2 *)&H->pairs[p]; const uint64_t u = (uint64_t)r_.y << 32 | r_.x; const int o = where[p]; \
  const int a = u >> 2 & 1023, lane0 = u >> 12 & 127, m = u >> 19 & 1023, len = u >> 29 & 1023, cap = u >> 39 & 1023, ch = u >> 49 & 255;
  for (int p = tid; p < n0; p += LANES) {              // rows + sum of vertical deltas
    PAIR(p);
    const uint4 *D = dump + a * DW; uint32_t v[16];
    _Pragma("unroll") for (int k = 0; k < DW; k++) { const uint4 q = D[k]; v[4 * k] = q.x; v[4 * k + 1] = q.y; v[4 * k + 2] = q.z; v[4 * k + 3] = q.w; }
    int d = len - m;
    UNN { const uint32_t k = span(lane0, (m + W - 1) / W, n);
          _Pragma("unroll") for (int j = 0; j < PLANES; j++) d += __popc(v[j * N + n] & k) << j; }
    res[o] = d;
  }
  for (int p = n0 + tid; p < n1; p += LANES) {         // max - min(|u|, count of u's letter)
    PAIR(p);
    const int c = img[H->uoff + ch]; int cnt = 0;
    const uint4 *e = (const uint4 *)(tab + (a < nL ? lutL[c] + a * CSTRIDE : lutS[c] + (a - nL) * CSTRIDE)); uint32_t v[24];
    _Pragma("unroll") for (int k = 0; k < 6; k++) { const uint4 q = e[k]; v[4 * k] = q.x; v[4 * k + 1] = q.y; v[4 * k + 2] = q.z; v[4 * k + 3] = q.w; }
    UNN { const uint32_t k = span(lane0, (m + W - 1) / W, n); UNR cnt += __popc(v[n * W + i] & k); }
    res[o] = len - min(cnt, cap);
  }
  for (int p = n1 + tid; p < np; p += LANES) {
    PAIR(p);
    res[o] = img[H->uoff + a] == img[H->uoff + ch] ? len - cap : len;
  }
  __syncthreads();
  for (int i = tid; i < (np + 7) / 8; i += LANES) ((uint4 *)out)[i] = ((uint4 *)stage)[i];
}

// ------------------------------------------------------------------ host ----
static struct {
  Plan *hp, *dp; uint8_t *hi, *di; uint16_t *ho, *dho; uint4 *dd; int *he, *dhe; cudaStream_t st[SPLIT];
} g;
constexpr size_t IMG_CAP = MAXCOL * CB + 256;

void lev_gpu_init(int B) {
  CK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
  CK(cudaHostAlloc(&g.hp, sizeof(Plan), 0)); CK(cudaMalloc(&g.dp, sizeof(Plan)));
  CK(cudaHostAlloc(&g.hi, IMG_CAP * B, 0)); CK(cudaMalloc(&g.di, IMG_CAP * B)); memset(g.hi, 0, IMG_CAP * B);
  CK(cudaHostAlloc(&g.ho, (size_t)MAXP * 2 * B, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&g.dho, g.ho, 0));
  CK(cudaMalloc(&g.dd, (size_t)MAXITEM * DW * 16 * B));
  CK(cudaHostAlloc(&g.he, 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&g.dhe, g.he, 0));
  for (auto &s : g.st) CK(cudaStreamCreate(&s));
}

static void die(const char *m) { fprintf(stderr, "unsupported input: %s\n", m); exit(2); }
static bool unary(const char *s, int n) { return memcmp(s, s + 1, n - 1) == 0; }

// pos[i] = byte offset of word i in a batch image (for unary words: of its letter)
static void make_plan(const int *len, const bool *un, int n, int *pos) {
  Plan &H = *g.hp; static int ord[MAXW], rank[MAXW], col[MAXW], l0[MAXW]; int room[MAXCOL], last[MAXCOL];
  if (n < 2 || n > MAXW) die("word count");
  int m = 0, nu = 0;                                   // m = words that need the DP, longest first
  { int cnt[CB + 2] = {0};
    for (int i = 0; i < n; i++) { if (len[i] < 1 || len[i] > CB) die("word length"); if (!un[i]) cnt[len[i]]++, m++; }
    for (int l = CB, s = 0; l >= 0; l--) { int c = cnt[l]; cnt[l] = s; s += c; }
    for (int i = 0; i < n; i++) if (!un[i]) { rank[i] = cnt[len[i]]++; ord[rank[i]] = i; } else rank[i] = nu++; }
  memset(H.start, 0, sizeof H.start); memset(H.valid, 0, sizeof H.valid);
  int nL = 0, ncol = 0; while (nL < m && len[ord[nL]] > CB / 2) nL++;
  if (nL > MAXCOL) die("too many long words");
  for (int r = 0; r < nL; r++) last[ncol] = r, l0[r] = 0, H.start[ncol][0] = 1, col[r] = ncol++;
  for (int r = nL; r < m; r++) {                       // best-fit decreasing, in stripes of W
    int S = (len[ord[r]] + W - 1) / W, best = -1;
    for (int c = nL; c < ncol; c++) if (room[c] >= S && (best < 0 || room[c] < room[best])) best = c;
    if (best < 0) { if (ncol == MAXCOL) die("too many columns"); best = ncol++; room[best] = STR; }
    col[r] = best; l0[r] = STR - room[best]; room[best] -= S; last[best] = r;
    H.start[best][l0[r] / 32] |= 1u << (l0[r] % 32);
  }
  for (int r = 0; r < m; r++) {
    const int S = len[ord[r]] / W, x = len[ord[r]] % W;  // S full stripes, then x characters
    for (int n = 0; n < N; n++) {
      const uint32_t a = span(l0[r], S + 1, n), b = span(l0[r], S, n);
      for (int i = 0; i < W; i++) H.valid[col[r]][i][n] |= i < x ? a : b;
    }
  }
  H.nL = nL; H.ncol = ncol; H.uoff = ncol * CB; H.img = (H.uoff + nu + 63) & ~63;
  for (int i = 0; i < n; i++) pos[i] = un[i] ? H.uoff + rank[i] : col[rank[i]] * CB + l0[rank[i]] * W;

  static int16_t slot[MAXW][MAXCOL], lane_of[MAXITEM]; static Item its[MAXITEM];
  int load[LANES] = {0}, cnt[LANES + 1] = {0}, k = 0, full = 0;
  memset(H.band, 0, sizeof H.band);
  // d <= max(m, n), and a path through cell (j, p) costs at least |p-j| + |(m-p)-(n-j)|. Cells where
  // that is larger cannot matter: positions > 512 in early rows, positions <= 256 in late rows.
  auto bands = [&]() {
    for (int w = 0; w < WARPS; w++) {
      const int n = its[w * 32].text_len; int j1 = n, j2 = 0; bool ok = n % 2 == 0;
      for (int i = w * 32; i < w * 32 + 32 && ok; i++) {
        if (its[i].text_len != n || its[i].col >= nL) { ok = false; break; }
        const int m = len[ord[its[i].col]], mx = std::max(m, n);
        auto out = [&](int j, int p) { return abs(p - j) + abs((m - p) - (n - j)) > mx; };
        int a = 0, b = n; if (m <= 512) a = n; else while (a < n && out(a + 1, 513)) a++;
        while (b > 0 && out(b, 256)) b--;
        j1 = std::min(j1, a); j2 = std::max(j2, b);
      }
      if (!ok) continue;
      j1 &= ~1; j2 = std::max(j1, (j2 + 1) & ~1);
      H.band[w] = {j1, j2, n};
      for (int l = w * 32; l < w * 32 + 32; l++) load[l] -= (j1 + n - j2) / 3;
    }
  };
  auto add = [&](int r, int c) {
    if (k == MAXITEM) die("too many items");
    int L = len[ord[r]], b = 0;
    if (full < LANES) b = full++; else for (int l = 1; l < LANES; l++) if (load[l] < load[b]) b = l;
    load[b] += L; cnt[b]++; lane_of[k] = b; slot[r][c] = k;
    its[k] = {(uint16_t)pos[ord[r]], (uint16_t)L, (uint16_t)c, (uint16_t)k}; k++;
    if (k == LANES) bands();
  };
  // long x long, long x short columns, then short x short: the word in the later column
  // (shorter words) is the text, which keeps the leftover items small and easy to balance
  for (int r = 0; r < nL; r++) for (int c = r + 1; c < nL; c++) add(r, c);
  for (int r = 0; r < nL; r++) for (int c = nL; c < ncol; c++) add(r, c);
  for (int r = nL; r < m; r++) for (int c = nL; c <= col[r]; c++) if (c < col[r] || last[c] > r) add(r, c);
  H.nslots = k;
  for (int l = 0, s = 0; l <= LANES; l++) { int c = l < LANES ? cnt[l] : 0; H.lane_first[l] = cnt[l] = s; s += c; }
  for (int i = 0; i < k; i++) H.items[cnt[lane_of[i]]++] = its[i];

  // pairs, sorted by kind
  int nk[3] = {m * (m - 1) / 2, m * nu, nu * (nu - 1) / 2}, at[3] = {0, nk[0], nk[0] + nk[1]}, idx = 0;
  H.n0 = at[1]; H.n1 = at[2]; H.npairs = at[2] + nk[2];
  uint16_t *where = (uint16_t *)&H.pairs[H.npairs];
  for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++, idx++) {
    const uint64_t mx = std::max(len[i], len[j]), mn = std::min(len[i], len[j]); int k;
    if (!un[i] && !un[j]) {
      int a = std::min(rank[i], rank[j]), b = std::max(rank[i], rank[j]);
      if (a >= nL && col[b] > col[a]) std::swap(a, b);  // a = text, b = pattern
      H.pairs[k = at[0]++] = {0, (uint64_t)slot[a][col[b]], (uint64_t)l0[b], (uint64_t)len[ord[b]], (uint64_t)len[ord[a]], 0, 0};
    } else if (un[i] && un[j]) {
      H.pairs[k = at[2]++] = {2, (uint64_t)rank[i], 0, 0, mx, mn, (uint64_t)rank[j]};
    } else {
      int u = un[i] ? i : j, w = un[i] ? j : i, r = rank[w];
      H.pairs[k = at[1]++] = {1, (uint64_t)col[r], (uint64_t)l0[r], (uint64_t)len[w], mx, (uint64_t)len[u], (uint64_t)rank[u]};
    }
    where[k] = idx;
  }
}

static bool run(const char *const *words, int n, int B, bool shortcut) {
  static int len[MAXW], pos[MAXW]; static bool un[MAXW]; static size_t old_key = 0;
  size_t key = 1469598103u;
  for (int i = 0; i < n; i++) { len[i] = strlen(words[i]); un[i] = shortcut && len[i] && unary(words[i], len[i]); }
  make_plan(len, un, n, pos);
  for (int i = 0; i < n; i++) key = (key ^ (pos[i] * 1024u + len[i])) * 1099511628211ull;
  const Plan &H = *g.hp; *g.he = 0;
  if (key != old_key) { memset(g.hi, 0, IMG_CAP * B); old_key = key; }   // padding must be zero
  CK(cudaMemcpyAsync(g.dp, g.hp, offsetof(Plan, pairs) + H.npairs * (sizeof(Pair) + 2), cudaMemcpyHostToDevice, g.st[0]));
  static cudaEvent_t ev = nullptr; if (!ev) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
  if (SPLIT > 1) CK(cudaEventRecord(ev, g.st[0]));
  bool ok = true;
  for (int s = 0; s < SPLIT && ok; s++) {
    const int b0 = B * s / SPLIT, b1 = B * (s + 1) / SPLIT; if (b0 == b1) continue;
    for (int b = b0; b < b1; b++) {
      uint8_t *d = g.hi + (size_t)b * H.img; const char *const *w = words + b * n;
      for (int i = 0; i < n; i++)
        if (un[i]) { d[pos[i]] = w[i][0]; ok &= unary(w[i], len[i]); } else memcpy(d + pos[i], w[i], len[i]);
    }
    if (s) CK(cudaStreamWaitEvent(g.st[s], ev, 0));
    CK(cudaMemcpyAsync(g.di + (size_t)b0 * H.img, g.hi + (size_t)b0 * H.img, (size_t)H.img * (b1 - b0), cudaMemcpyHostToDevice, g.st[s]));
    lev_kernel<<<b1 - b0, LANES, 0, g.st[s]>>>(g.di + (size_t)b0 * H.img, g.dp, g.dd + (size_t)b0 * H.nslots * DW,
        g.dho + (size_t)b0 * lev_stride(H.npairs), g.dhe);
  }
  for (auto &s : g.st) CK(cudaStreamSynchronize(s));
  if (*g.he) die("alphabet x words too large for the match table");
  return ok;
}

const uint16_t *lev_gpu_run(const char *const *words, int n, int B) {
  if (n > MAXW) die("word count");
  // The plan takes single-letter words from batch 0; if another batch disagrees, redo without.
  if (!run(words, n, B, true)) run(words, n, B, false);
  return g.ho;
}
