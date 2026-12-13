// Batched all-pairs Levenshtein on an NVIDIA GPU. Bit-parallel Wagner-Fischer
// (Myers/Hyyro): every DP cell of every pair is evaluated, 32 cells per word step.
// No distance cutoffs, no closed forms. Batches share only the packing plan (word lengths).
//
// Layout: patterns live in 768-bit "columns" (24 x u32). A long word gets its own
// column; short words are bin-packed with one guard bit between neighbours. The
// host uploads the same thing as bytes (1 byte per bit position, 0 = guard), so
// byte p of the image is bit p of the match vectors.
//
// An "item" = (text, column). SEG threads run one item, each owning 24/SEG words;
// segment s trails segment s-1 by one row and receives its horizontal deltas
// through shared memory. All threads of a warp stay in lockstep.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "lev_gpu.h"

#ifndef LANES
#define LANES 96
#endif
#ifndef SEG
#define SEG 4
#endif
#ifndef SPLIT
#define SPLIT 2
#endif
constexpr int CW = 24, CB = CW * 32, SW = CW / SEG;  // words & bits per column, words per segment
constexpr int MAXCOL = 24, THREADS = LANES * SEG, WARPS = (THREADS + 31) / 32;
constexpr int TABLE_WORDS = 11040;
constexpr int MAXW = 128, MAXP = MAXW * (MAXW - 1) / 2, MAXITEM = 512;

struct Pair { uint16_t slot, start, m, n; };          // out = n + deltas of bits [start, start+m)
struct Item { uint16_t text_off, text_len, col, slot; };
struct Plan {
  int npairs, nL, nLcol, ncol, nslots, img;           // img = bytes per batch image
  int lane_first[LANES + 1], warp_rows[WARPS];
  alignas(16) uint32_t top[MAXCOL][CW], guard[MAXCOL][CW];
  alignas(16) Item items[MAXITEM];
  alignas(16) Pair pairs[MAXP];                       // last: only the used prefix is uploaded
};

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

// ---------------------------------------------------------------- device ----
// Explicit LOP3 truth tables; left alone, the compiler re-associates these into ~40% more ops.
#define L3(LUT, a, b, c) ({ uint32_t r_; \
  asm("lop3.b32 %0,%1,%2,%3," #LUT ";" : "=r"(r_) : "r"(a), "r"(b), "r"(c)); r_; })
#define UNR _Pragma("unroll") for (int i = 0; i < SW; i++)

__device__ __forceinline__ void add_chain(uint32_t *t, const uint32_t *a, const uint32_t *b) {
#if SEG == 4
  asm("{\n\tadd.cc.u32 %0,%6,%12;\n\t" "addc.cc.u32 %1,%7,%13;\n\t" "addc.cc.u32 %2,%8,%14;\n\t"
      "addc.cc.u32 %3,%9,%15;\n\t" "addc.cc.u32 %4,%10,%16;\n\t" "addc.u32 %5,%11,%17;\n\t}"
      : "=&r"(t[0]), "=&r"(t[1]), "=&r"(t[2]), "=&r"(t[3]), "=&r"(t[4]), "=&r"(t[5])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]),
        "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(b[4]), "r"(b[5]));
#else
  asm("{\n\t"
      "add.cc.u32 %0,%12,%24;\n\t"  "addc.cc.u32 %1,%13,%25;\n\t" "addc.cc.u32 %2,%14,%26;\n\t"
      "addc.cc.u32 %3,%15,%27;\n\t" "addc.cc.u32 %4,%16,%28;\n\t" "addc.cc.u32 %5,%17,%29;\n\t"
      "addc.cc.u32 %6,%18,%30;\n\t" "addc.cc.u32 %7,%19,%31;\n\t" "addc.cc.u32 %8,%20,%32;\n\t"
      "addc.cc.u32 %9,%21,%33;\n\t" "addc.cc.u32 %10,%22,%34;\n\t" "addc.u32 %11,%23,%35;\n\t"
      "}" : "=&r"(t[0]), "=&r"(t[1]), "=&r"(t[2]), "=&r"(t[3]), "=&r"(t[4]), "=&r"(t[5]),
            "=&r"(t[6]), "=&r"(t[7]), "=&r"(t[8]), "=&r"(t[9]), "=&r"(t[10]), "=&r"(t[11])
          : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]),
            "r"(a[8]), "r"(a[9]), "r"(a[10]), "r"(a[11]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]),
            "r"(b[4]), "r"(b[5]), "r"(b[6]), "r"(b[7]), "r"(b[8]), "r"(b[9]), "r"(b[10]), "r"(b[11]));
#endif
}

__global__ void __launch_bounds__(THREADS)
lev_kernel(const uint8_t *__restrict__ img_all, const Plan *__restrict__ H, uint4 *__restrict__ dump_all,
           uint16_t *__restrict__ out_all, int *__restrict__ err, const uint32_t two) {
  __shared__ uint32_t tab[TABLE_WORDS];
  __shared__ uint32_t maskA[8], maskL[8];
  __shared__ uint8_t lut[256];
  __shared__ uint2 xch[THREADS + 1];
  __shared__ int tot[THREADS + 1];
  uint32_t *flagA = tab, *flagL = tab + 64;           // 256 byte flags each, reusing table space
  const int tid = threadIdx.x, b = blockIdx.x;
  const uint8_t *img = img_all + (size_t)b * H->img;
  const uint4 *img16 = (const uint4 *)img;
  const int nLcol = H->nLcol, ncol = H->ncol, nScol = ncol - nLcol, anyL = H->nL > 0;
  const int groups = H->img / 32;                     // 32 bytes -> one match word
  uint4 *dump = dump_all + (size_t)b * H->nslots * CW;
  uint16_t *out = out_all + (size_t)b * lev_stride(H->npairs);

  // 1. alphabet of this batch: characters of long texts get the lowest codes
  if (tid < 64) flagA[tid] = flagL[tid] = 0;
  xch[tid] = make_uint2(0, 0); tot[tid] = 0;
  if (tid == 0) xch[THREADS] = make_uint2(0, 0), tot[THREADS] = 0;
  __syncthreads();
  for (int g = tid; g < groups; g += THREADS) {
    uint4 q[2] = {img16[g * 2], img16[g * 2 + 1]};
    const int col = g / CW; const bool isL = anyL && (col < nLcol || col == ncol);
    uint32_t v[8] = {q[0].x, q[0].y, q[0].z, q[0].w, q[1].x, q[1].y, q[1].z, q[1].w};
    _Pragma("unroll") for (int i = 0; i < 8; i++) _Pragma("unroll") for (int k = 0; k < 32; k += 8) {
      uint32_t c = (v[i] >> k) & 255;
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
    if (tid == 0) a &= ~1u, l &= ~1u;                 // NUL is padding, not a character
    maskA[tid] = a; maskL[tid] = l;
  }
  __syncthreads();
  int nLc = 0, nAc = 0;
  _Pragma("unroll") for (int i = 0; i < 8; i++) nLc += __popc(maskL[i]), nAc += __popc(maskA[i]);
  // strides = 1 (mod 8): different characters land in different shared-memory banks
  const int sL = nLcol * CW + 1, sS = nScol * CW + 1, baseS = nLc * sL, used = baseS + nAc * sS;
  if (used > TABLE_WORDS) { *err = used; return; }
  for (int ch = tid; ch < 256; ch += THREADS) {
    int w = ch >> 5, rl = 0, ra = 0;
    _Pragma("unroll") for (int i = 0; i < 8; i++) {
      uint32_t lim = i < w ? ~0u : i == w ? (1u << (ch & 31)) - 1 : 0;
      rl += __popc(maskL[i] & lim); ra += __popc(maskA[i] & ~maskL[i] & lim);
    }
    lut[ch] = (maskL[w] >> (ch & 31) & 1) ? rl : nLc + ra;
  }
  for (int i = tid; i < used; i += THREADS) tab[i] = 0;
  __syncthreads();

  // 2. match table: each thread owns one word column of the table, so no atomics
  for (int g = tid; g < ncol * CW; g += THREADS) {
    uint4 q[2] = {img16[g * 2], img16[g * 2 + 1]};
    uint32_t v[8] = {q[0].x, q[0].y, q[0].z, q[0].w, q[1].x, q[1].y, q[1].z, q[1].w};
    const bool L = g < nLcol * CW;
    uint32_t *t = L ? tab + g : tab + baseS + (g - nLcol * CW);
    const int st = L ? sL : sS, lim = L ? nLc : 256;
    _Pragma("unroll") for (int i = 0; i < 8; i++) _Pragma("unroll") for (int k = 0; k < 32; k += 8) {
      uint32_t c = (v[i] >> k) & 255; int code = lut[c];
      if (c && code < lim) t[code * st] |= 1u << (i * 4 + k / 8);
    }
  }
  __syncthreads();

  // 3. the DP
  {
    const int lane = tid / SEG, seg = tid % SEG, prev = seg ? tid - 1 : THREADS;
    int it = H->lane_first[lane]; const int itend = H->lane_first[lane + 1];
    const int iters = H->warp_rows[tid >> 5] + SEG - 1;
    uint32_t vp[SW], vn[SW], top[SW], gd[SW];
    UNR { vp[i] = vn[i] = top[i] = gd[i] = 0; }
    int rem = seg, stride = 0, slot = 0; const uint32_t *tb = tab; const uint8_t *tx = img;
    bool live = false;
    uint32_t next = 0;
    auto load = [&]() {
      live = it < itend;
      if (!live) { rem = 1 << 30; stride = 0; tb = tab; return; }
      Item I = H->items[it++];
      tx = img + I.text_off; rem = I.text_len; slot = I.slot;
      if (I.col < nLcol) { stride = sL; tb = tab + I.col * CW; }
      else { stride = sS; tb = tab + baseS + (I.col - nLcol) * CW; }
      tb += seg * SW;
      UNR { top[i] = H->top[I.col][seg * SW + i]; gd[i] = H->guard[I.col][seg * SW + i];
            vp[i] = ~gd[i]; vn[i] = gd[i]; }
      next = lut[*tx];
    };
    if (seg == 0) load();
    for (int r = 0; r < iters; r++) {
      const uint32_t *e = tb + next * stride;
      rem--;
      if (live && rem > 0) next = lut[*++tx];
      const uint2 c = xch[prev]; const int ctot = tot[prev];
      __syncwarp();
      uint32_t a[SW], eq[SW], t[SW], hn[SW], nh[SW], d[SW];
      UNR eq[i] = e[i];
      eq[0] |= c.x >> 31;                                   // hin = -1 acts like a match
      UNR a[i] = L3(0xA8, eq[i], vn[i], vp[i]);             // (eq|vn)&vp
      add_chain(t, a, vp);
      UNR d[i] = L3(0xBE, t[i], vp[i], eq[i]);              // (t^vp)|eq
      UNR hn[i] = L3(0x80, vp[i], d[i], top[i]);            // vp&d0&top
      UNR nh[i] = L3(0x0E, vn[i], vp[i], d[i]);             // ~vn&(vp|d0)
      UNR d[i] = L3(0xFC, d[i], vn[i], vn[i]);
      UNR {
        uint32_t h2 = __funnelshift_l(i ? hn[i - 1] : c.x, hn[i], 1);
        uint32_t n2 = __funnelshift_l(i ? nh[i - 1] : c.y, nh[i], 1);
        vp[i] = L3(0xF2, h2, d[i], n2);                     // hn2|(~d0&nhp2)
        vn[i] = L3(0xBA, d[i], n2, gd[i]);                  // (d0&~nhp2)|guard
      }
      xch[tid] = make_uint2(hn[SW - 1], nh[SW - 1]);
      if (rem == 0) {
        if (live) {                                         // store deltas + running prefix sums
          uint4 *o = dump + slot * CW + seg * SW; int s = ctot;
          UNR { o[i] = make_uint4(vp[i], vn[i], s, 0); s += __popc(vp[i]) - __popc(vn[i]); }
          tot[tid] = seg == SEG - 1 ? 0 : s;
        }
        load();
      }
      __syncwarp();
    }
  }
  __syncthreads();

  // 4. distance = rows + sum of vertical deltas over the pattern's bits
  for (int p = tid; p < H->npairs; p += THREADS) {
    const uint2 u = *(const uint2 *)&H->pairs[p];
    const uint4 *o = dump + (u.x & 0xffff) * CW;
    const int s = u.x >> 16, e = s + (u.y & 0xffff) - 1;
    const uint4 E = o[e >> 5], S = o[s ? (s - 1) >> 5 : 0];
    const uint32_t me = ~0u >> (31 - (e & 31)), ms = s ? ~0u >> (31 - ((s - 1) & 31)) : 0;
    out[p] = (u.y >> 16) + (E.z + __popc(E.x & me) - __popc(E.y & me))
                         - (S.z + __popc(S.x & ms) - __popc(S.y & ms));
  }
}

// ------------------------------------------------------------------ host ----
static struct {
  Plan *hp, *dp; uint8_t *hi, *di; uint16_t *ho, *dho; uint4 *dd; int *he, *dhe; cudaStream_t st[SPLIT];
} g;
constexpr size_t IMG_CAP = (MAXCOL + 1) * CB;

void lev_gpu_init(int B) {
  CK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
  CK(cudaHostAlloc(&g.hp, sizeof(Plan), 0)); CK(cudaMalloc(&g.dp, sizeof(Plan)));
  CK(cudaHostAlloc(&g.hi, IMG_CAP * B, 0)); CK(cudaMalloc(&g.di, IMG_CAP * B)); memset(g.hi, 0, IMG_CAP * B);
  CK(cudaHostAlloc(&g.ho, (size_t)MAXP * 2 * B, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&g.dho, g.ho, 0));
  CK(cudaMalloc(&g.dd, (size_t)MAXITEM * CW * 16 * B));
  CK(cudaHostAlloc(&g.he, 4, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&g.dhe, g.he, 0));
  for (auto &s : g.st) CK(cudaStreamCreate(&s));
}

static void die(const char *m) { fprintf(stderr, "unsupported input: %s\n", m); exit(2); }

// Depends on word lengths only. pos[i] = byte offset of word i in a batch image.
static void make_plan(const int *len, int n, int *pos) {
  Plan &H = *g.hp; int ord[MAXW], rank[MAXW], col[MAXW], off[MAXW], room[MAXCOL], last[MAXCOL];
  if (n < 2 || n > MAXW) die("word count");
  {  // counting sort, longest first
    int cnt[CB + 2] = {0};
    for (int i = 0; i < n; i++) { if (len[i] < 1 || len[i] > CB) die("word length"); cnt[len[i]]++; }
    for (int l = CB, s = 0; l >= 0; l--) { int c = cnt[l]; cnt[l] = s; s += c; }
    for (int i = 0; i < n; i++) { rank[i] = cnt[len[i]]++; ord[rank[i]] = i; }
  }
  memset(H.top, 0xff, sizeof H.top); memset(H.guard, 0, sizeof H.guard); memset(H.warp_rows, 0, sizeof H.warp_rows);
  int nL = 0; while (nL < n && len[ord[nL]] > CB / 2) nL++;
  if (nL > MAXCOL) die("too many long words");
  int ncol = 0; col[0] = -1; off[0] = 0;
  for (int r = 1; r < nL; r++) last[ncol] = r, off[r] = 0, col[r] = ncol++;
  const int nLcol = ncol;
  for (int r = std::max(nL, 1); r < n; r++) {          // best-fit decreasing
    int L = len[ord[r]], best = -1;
    for (int c = nLcol; c < ncol; c++) if (room[c] >= L && (best < 0 || room[c] < room[best])) best = c;
    if (best < 0) { if (ncol == MAXCOL) die("too many columns"); best = ncol++; room[best] = CB; }
    col[r] = best; off[r] = CB - room[best]; room[best] -= L + 1; last[best] = r;
    int e = off[r] + L;                                // guard bit, and top cleared on the bit below it
    if (e < CB) { H.guard[best][e / 32] |= 1u << (e % 32); H.top[best][(e - 1) / 32] &= ~(1u << ((e - 1) % 32)); }
  }
  col[0] = ncol;                                       // longest word: text only, extra image column
  for (int r = 0; r < n; r++) pos[ord[r]] = col[r] * CB + off[r];
  H.nL = nL; H.nLcol = nLcol; H.ncol = ncol; H.img = (ncol + 1) * CB;

  // items, longest text first, greedily assigned to the least loaded lane
  static int16_t slot[MAXW][MAXCOL], lane_of[MAXITEM]; static Item its[MAXITEM];
  int load[LANES] = {0}, cnt[LANES + 1] = {0}, k = 0, full = 0;
  for (int r = 0; r < n; r++) for (int c = 0; c < ncol; c++) if (last[c] > r) {
    if (k == MAXITEM) die("too many items");
    int L = len[ord[r]], b = 0;
    if (full < LANES) b = full++; else for (int l = 1; l < LANES; l++) if (load[l] < load[b]) b = l;
    load[b] += L; cnt[b]++; lane_of[k] = b; slot[r][c] = k;
    its[k] = {(uint16_t)pos[ord[r]], (uint16_t)L, (uint16_t)c, (uint16_t)k}; k++;
  }
  H.nslots = k;
  for (int l = 0, s = 0; l <= LANES; l++) { int c = l < LANES ? cnt[l] : 0; H.lane_first[l] = cnt[l] = s; s += c; }
  for (int i = 0; i < k; i++) H.items[cnt[lane_of[i]]++] = its[i];
  for (int l = 0; l < LANES; l++) { int &w = H.warp_rows[l * SEG / 32]; w = std::max(w, load[l]); }
  Pair *pp = H.pairs;
  for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) {
    int a = std::min(rank[i], rank[j]), b = std::max(rank[i], rank[j]);
    *pp++ = {(uint16_t)slot[a][col[b]], (uint16_t)off[b], (uint16_t)len[ord[b]], (uint16_t)len[ord[a]]};
  }
  H.npairs = pp - H.pairs;
}

const uint16_t *lev_gpu_run(const char *const *words, int n, int B) {
  static int len[MAXW], pos[MAXW]; static int old_img = 0;
  if (n > MAXW) die("word count");
  for (int i = 0; i < n; i++) len[i] = strlen(words[i]);
  make_plan(len, n, pos);
  const Plan &H = *g.hp; *g.he = 0;
  if (H.img != old_img) { memset(g.hi, 0, IMG_CAP * B); old_img = H.img; }
  CK(cudaMemcpyAsync(g.dp, g.hp, offsetof(Plan, pairs) + H.npairs * sizeof(Pair), cudaMemcpyHostToDevice, g.st[0]));
  static cudaEvent_t ev = nullptr; if (!ev) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
  if (SPLIT > 1) CK(cudaEventRecord(ev, g.st[0]));
  for (int s = 0; s < SPLIT; s++) {
    const int b0 = B * s / SPLIT, b1 = B * (s + 1) / SPLIT; if (b0 == b1) continue;
    for (int b = b0; b < b1; b++) {
      uint8_t *d = g.hi + (size_t)b * H.img;
      for (int i = 0; i < n; i++) memcpy(d + pos[i], words[b * n + i], len[i]);
    }
    if (s) CK(cudaStreamWaitEvent(g.st[s], ev, 0));
    CK(cudaMemcpyAsync(g.di + (size_t)b0 * H.img, g.hi + (size_t)b0 * H.img, (size_t)H.img * (b1 - b0), cudaMemcpyHostToDevice, g.st[s]));
    lev_kernel<<<b1 - b0, THREADS, 0, g.st[s]>>>(g.di + (size_t)b0 * H.img, g.dp, g.dd + (size_t)b0 * H.nslots * CW,
        g.dho + (size_t)b0 * lev_stride(H.npairs), g.dhe, 2u);
  }
  for (auto &s : g.st) CK(cudaStreamSynchronize(s));
  if (*g.he) die("alphabet x words too large for the match table");
  return g.ho;
}
