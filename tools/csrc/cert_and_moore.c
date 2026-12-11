/* Native C11 implementations of:
 *   1. Exact 2D O(p) local cost C_L, full-cut T_pi, and exterior separator E_pi
 *      for Hilbert (HC) and Z-order (ZC) curves;
 *   2. End-to-end O(p^2) multi-scale R-tree node-read certificate U_pi(Q; H)
 *      (Theorem 2 + histogram counts + pyramid key-position caps), matching
 *      tools/eval_rankspace_bounds.py::certificate_levels bit-for-bit in <0.2 ms;
 *   3. Doug Moore [30] box-extremes (O(d*p) min_key / max_key global span) and
 *      successor-based run stepping across d in {2..6}.
 *
 * Build (POSIX): cc -O3 -std=c11 -shared -fPIC tools/csrc/cert_and_moore.c -o libcert_moore.so
 * Build (Win32): gcc -O3 -std=c11 -shared -static-libgcc tools/csrc/cert_and_moore.c -o cert_moore.dll
 */
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

/* =========================================================================
 * Part 1: 2D Exact O(p) Local Cost C_L and Full Cuts T_pi (HC & ZC)
 * ========================================================================= */

/* Dihedral orientations:
 * 0:I, 1:R90, 2:R180, 3:R270, 4:Mx, 5:My, 6:Md, 7:Ma
 * Template A = {I(0), R180(2), Mx(4), My(5)}
 * Template B = {R90(1), Md(6)} -> offset S/2
 * Template C = {R270(3), Ma(7)} -> offset S/2 - 1
 *
 * Canonical I visits quadrants q=0:(0,0)[Md], q=1:(0,1)[I], q=2:(1,1)[I], q=3:(1,0)[Ma].
 * Here delta_grid[o][qx][qy] gives child orientation at geometric subquadrant (qx, qy),
 * and child_seq[o][seq_idx] gives (qx, qy, child_orient) in curve traversal order!
 */

/* Populated once via init_d4_tables() from exact geometric action on {0,1}^2. */
static int d4_ready = 0;
static uint8_t hc_seq_qx[8][4];
static uint8_t hc_seq_qy[8][4];
static uint8_t hc_seq_child[8][4];
static uint8_t hc_grid_child[8][2][2];

static void apply_d4(unsigned o, int n, int x, int y, int *ox, int *oy) {
    const int m = n - 1;
    switch (o) {
    case 0: *ox = x;     *oy = y;     break; /* I: (x, y) */
    case 1: *ox = y;     *oy = m - x; break; /* R90 clockwise: (y, m-x) */
    case 2: *ox = m - x; *oy = m - y; break; /* R180: (m-x, m-y) */
    case 3: *ox = m - y; *oy = x;     break; /* R270 clockwise: (m-y, x) */
    case 4: *ox = m - x; *oy = y;     break; /* Mx (flip x): (m-x, y) */
    case 5: *ox = x;     *oy = m - y; break; /* My (flip y): (x, m-y) */
    case 6: *ox = y;     *oy = x;     break; /* Md (main diag swap): (y, x) */
    default:*ox = m - y; *oy = m - x; break; /* Ma (anti-diag): (m-y, m-x) */
    }
}

static unsigned compose_d4(unsigned o_outer, unsigned o_inner) {
    /* Identify composition by action on (x,y) in [0,3]^2 at (1,0) and (0,2). */
    int ix0, iy0, ox0, oy0, ix1, iy1, ox1, oy1;
    apply_d4(o_inner, 4, 1, 0, &ix0, &iy0);
    apply_d4(o_outer, 4, ix0, iy0, &ox0, &oy0);
    apply_d4(o_inner, 4, 0, 2, &ix1, &iy1);
    apply_d4(o_outer, 4, ix1, iy1, &ox1, &oy1);
    for (unsigned c = 0; c < 8; c++) {
        int tx0, ty0, tx1, ty1;
        apply_d4(c, 4, 1, 0, &tx0, &ty0);
        apply_d4(c, 4, 0, 2, &tx1, &ty1);
        if (tx0 == ox0 && ty0 == oy0 && tx1 == ox1 && ty1 == oy1)
            return c;
    }
    return 0;
}

static void ensure_d4_tables(void) {
    if (d4_ready) return;
    const int can_qx[4] = {0, 0, 1, 1};
    const int can_qy[4] = {0, 1, 1, 0};
    const unsigned can_co[4] = {6, 0, 0, 7}; /* Md, I, I, Ma */
    for (unsigned o = 0; o < 8; o++) {
        for (unsigned k = 0; k < 4; k++) {
            int qx, qy;
            apply_d4(o, 2, can_qx[k], can_qy[k], &qx, &qy);
            unsigned co = compose_d4(o, can_co[k]);
            hc_seq_qx[o][k] = (uint8_t)qx;
            hc_seq_qy[o][k] = (uint8_t)qy;
            hc_seq_child[o][k] = (uint8_t)co;
            hc_grid_child[o][qx][qy] = (uint8_t)co;
        }
    }
    d4_ready = 1;
}

static unsigned ctz_u64(uint64_t v) {
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned)__builtin_ctzll(v);
#else
    unsigned c = 0;
    while ((v & 1u) == 0) { v >>= 1; c++; }
    return c;
#endif
}

/* Algorithm 1: Prefix count F_o(b, a) of HC steps across y = b in columns [0, a). */
static uint64_t hc_prefix_count(unsigned p, uint64_t b, uint64_t a, unsigned root_o) {
    const uint64_t N = (uint64_t)1 << p;
    if (b == 0 || b >= N || a == 0) return 0;
    const unsigned nu = ctz_u64(b);
    const unsigned logS = nu + 1;
    if (logS > p) return 0;
    const uint64_t S = (uint64_t)1 << logS;
    const uint64_t r = b >> logS;
    const unsigned ell = p - logS;
    const uint64_t L = (a - 1) >> logS;
    const uint64_t rho = a - (L << logS);

    uint64_t gamma[8] = {0};
    unsigned o_L = root_o;
    for (int i = (int)ell - 1; i >= 0; i--) {
        const unsigned by = (unsigned)((r >> i) & 1u);
        const unsigned bx = (unsigned)((L >> i) & 1u);
        uint64_t next_g[8] = {0};
        for (unsigned o = 0; o < 8; o++) {
            const uint64_t cnt = gamma[o];
            if (!cnt) continue;
            next_g[hc_grid_child[o][0][by]] += cnt;
            next_g[hc_grid_child[o][1][by]] += cnt;
        }
        if (bx == 1u) {
            next_g[hc_grid_child[o_L][0][by]] += 1;
        }
        o_L = hc_grid_child[o_L][bx][by];
        memcpy(gamma, next_g, sizeof(gamma));
    }

    const uint64_t sumA = gamma[0] + gamma[2] + gamma[4] + gamma[5];
    uint64_t part = 0;
    if (o_L == 0 || o_L == 2 || o_L == 4 || o_L == 5) {
        /* Template A: offsets {0, S - 1} */
        part = (uint64_t)(0 < rho) + (uint64_t)(S - 1 < rho);
    } else if (o_L == 1 || o_L == 6) {
        /* Template B: offset {S / 2} */
        part = (uint64_t)((S >> 1) < rho);
    } else {
        /* Template C: offset {S / 2 - 1} */
        part = (uint64_t)(((S >> 1) - 1) < rho);
    }
    return L + sumA + part;
}

static uint64_t hc_local_cost_2d(unsigned p, uint64_t x1, uint64_t y1, uint64_t x2, uint64_t y2) {
    if (x1 >= x2 || y1 >= y2) return 0;
    if (p == 0) return 1;
    ensure_d4_tables();
    const uint64_t N = (uint64_t)1 << p;
    uint64_t X = 0;
    X += hc_prefix_count(p, y1, x2, 0) - hc_prefix_count(p, y1, x1, 0);
    X += hc_prefix_count(p, y2, x2, 0) - hc_prefix_count(p, y2, x1, 0);
    X += hc_prefix_count(p, N - x1, y2, 1) - hc_prefix_count(p, N - x1, y1, 1);
    X += hc_prefix_count(p, N - x2, y2, 1) - hc_prefix_count(p, N - x2, y1, 1);
    const uint64_t in_s = (x1 <= 0 && 0 < x2 && y1 <= 0 && 0 < y2) ? 1u : 0u;
    const uint64_t in_e = (x1 <= N - 1 && N - 1 < x2 && y1 <= 0 && 0 < y2) ? 1u : 0u;
    return (X + in_s + in_e) >> 1;
}

static uint64_t hc_full_cut_2d(unsigned p, uint64_t x1, uint64_t y1, uint64_t x2, uint64_t y2) {
    if (x1 >= x2 || y1 >= y2 || p == 0) return 0;
    ensure_d4_tables();
    const uint64_t N = (uint64_t)1 << p;
    uint64_t T = 0;
    if (x1 > 0 && x1 < N) T += hc_prefix_count(p, N - x1, N, 1);
    if (x2 > 0 && x2 < N) T += hc_prefix_count(p, N - x2, N, 1);
    if (y1 > 0 && y1 < N) T += hc_prefix_count(p, y1, N, 0);
    if (y2 > 0 && y2 < N) T += hc_prefix_count(p, y2, N, 0);
    return T;
}

/* Count values u in [lo, hi) with (u & mask) == pattern, where mask = (1<<k)-1. */
static uint64_t count_mod_pow2(uint64_t lo, uint64_t hi, unsigned k, uint64_t pattern) {
    if (lo >= hi) return 0;
    if (k == 0) return hi - lo;
    /* Number of integers m such that lo <= (m << k) + pattern < hi. */
    const uint64_t step = (uint64_t)1 << k;
    const uint64_t hi_adj = hi > pattern ? (hi - pattern + step - 1) >> k : 0;
    const uint64_t lo_adj = lo > pattern ? (lo - pattern + step - 1) >> k : 0;
    return hi_adj > lo_adj ? hi_adj - lo_adj : 0;
}

/* Count values u in [lo, hi) such that both u and u - drop lie in [lo, hi) and low k bits of u equal pattern.
 * Wait: for an x-rise at bit i: x has bit i = 0 and bits 0..i-1 = 1...1 (pattern = (1<<i)-1, mask bits 0..i),
 * so x -> x + 1 stays in [x1, x2) iff x in [x1, x2 - 1) with (x & ((1<<(i+1))-1)) == (1<<i)-1!
 * Simultaneously y flips bits 0..i-1 from 1...1 to 0...0 (drop = (1<<i)-1): both y and y - drop lie in [y1, y2)
 * iff y in [y1 + drop, y2) with (y & ((1<<i)-1)) == (1<<i)-1!
 */
static uint64_t zc_local_cost_2d(unsigned p, uint64_t x1, uint64_t y1, uint64_t x2, uint64_t y2) {
    if (x1 >= x2 || y1 >= y2) return 0;
    if (p == 0) return 1;
    const uint64_t wx = x2 - x1, wy = y2 - y1;
    uint64_t J = 0;
    for (unsigned i = 0; i < p; i++) {
        /* Kind 1: x rises at bit i (x flips 01..1 -> 10..0 over i+1 bits), y drops by (1<<i)-1 over i bits. */
        const uint64_t pat_x1 = ((uint64_t)1 << i) - 1;
        const uint64_t cx1 = (x2 - 1 > x1) ? count_mod_pow2(x1, x2 - 1, i + 1, pat_x1) : 0;
        const uint64_t drop_y = pat_x1;
        const uint64_t cy1 = (y2 > y1 + drop_y) ? count_mod_pow2(y1 + drop_y, y2, i, drop_y) : 0;
        J += cx1 * cy1;

        /* Kind 2: y rises at bit i (y flips 01..1 -> 10..0 over i+1 bits), x drops by (1<<(i+1))-1 over i+1 bits. */
        const uint64_t pat_y2 = ((uint64_t)1 << i) - 1;
        const uint64_t cy2 = (y2 - 1 > y1) ? count_mod_pow2(y1, y2 - 1, i + 1, pat_y2) : 0;
        const uint64_t drop_x = ((uint64_t)1 << (i + 1)) - 1;
        const uint64_t cx2 = (x2 > x1 + drop_x) ? count_mod_pow2(x1 + drop_x, x2, i + 1, drop_x) : 0;
        J += cx2 * cy2;
    }
    return wx * wy - J;
}

static uint64_t zc_full_cut_2d(unsigned p, uint64_t x1, uint64_t y1, uint64_t x2, uint64_t y2) {
    if (x1 >= x2 || y1 >= y2 || p == 0) return 0;
    const uint64_t N = (uint64_t)1 << p;
    uint64_t T = 0;
    if (x1 > 0 && x1 < N) {
        T += (2 * N) / ((uint64_t)1 << ctz_u64(x1)) - 1;
    }
    if (x2 > 0 && x2 < N) {
        T += (2 * N) / ((uint64_t)1 << ctz_u64(x2)) - 1;
    }
    if (y1 > 0 && y1 < N) {
        T += N / ((uint64_t)1 << ctz_u64(y1)) - 1;
    }
    if (y2 > 0 && y2 < N) {
        T += N / ((uint64_t)1 << ctz_u64(y2)) - 1;
    }
    return T;
}

/* =========================================================================
 * Part 2: Exact 2D O(p) Exterior Separator Transducer E_pi(R)
 * ========================================================================= */

/* 10 reachable mask states: {1, 2, 4, 8, 5, 9, 6, 10, 16, 31} */
static const uint8_t EXT_STATES[10] = {1, 2, 4, 8, 5, 9, 6, 10, 16, 31};
static uint8_t mask_to_idx[32];
static int ext_ready = 0;

static void ensure_ext_tables(void) {
    if (ext_ready) return;
    ensure_d4_tables();
    memset(mask_to_idx, 0, sizeof(mask_to_idx));
    for (unsigned i = 0; i < 10; i++) {
        mask_to_idx[EXT_STATES[i]] = (uint8_t)i;
    }
    ext_ready = 1;
}

typedef struct {
    uint8_t end_idx[10];
    uint32_t cuts[10];
} ext_summary;

/* Open-addressed memo table (16,384 slots = ~450 KB; max states per 2D query <= 200*(p+1) <= 6,600). */
enum { MEMO_BITS = 15, MEMO_SIZE = 1 << MEMO_BITS };

typedef struct {
    uint32_t gen;
    uint8_t depth;
    uint8_t state;
    uint64_t x1, y1, x2, y2;
    ext_summary val;
} ext_memo_slot;

typedef struct {
    uint32_t cur_gen;
    unsigned curve_is_hc;
    ext_memo_slot table[MEMO_SIZE];
} ext_memo;

static int uniform_exterior_mask(uint64_t x1, uint64_t y1, uint64_t x2, uint64_t y2, uint64_t side) {
    unsigned mask = 0;
    int partial = 0;
    if (x1 == side) mask |= 1u;
    else if (x2 == 0) mask |= 2u;
    else if (!(x1 == 0 && x2 == side)) partial = 1;

    if (y1 == side) mask |= 4u;
    else if (y2 == 0) mask |= 8u;
    else if (!(y1 == 0 && y2 == side)) partial = 1;

    if (!partial) {
        return mask ? (int)mask : 16; /* 16 = wholly inside R */
    }
    /* Exterior-only shortcut: if only one exterior half-plane is active in this tile, all exterior cells share it! */
    const unsigned active = (unsigned)(x1 > 0) | ((unsigned)(x2 < side) << 1)
                          | ((unsigned)(y1 > 0) << 2) | ((unsigned)(y2 < side) << 3);
    if (active && (active & (active - 1u)) == 0) {
        return (int)active;
    }
    return -1;
}

static ext_summary ext_visit(ext_memo *m, unsigned depth,
                             uint64_t x1, uint64_t y1, uint64_t x2, uint64_t y2,
                             unsigned state) {
    const uint64_t side = (uint64_t)1 << depth;
    const int um = uniform_exterior_mask(x1, y1, x2, y2, side);
    if (um == 16) {
        ext_summary id;
        for (unsigned i = 0; i < 10; i++) { id.end_idx[i] = (uint8_t)i; id.cuts[i] = 0; }
        return id;
    }
    if (um > 0) {
        ext_summary leaf;
        const unsigned um_u = (unsigned)um;
        for (unsigned i = 0; i < 10; i++) {
            const unsigned inter = (unsigned)EXT_STATES[i] & um_u;
            if (inter) {
                leaf.end_idx[i] = mask_to_idx[inter];
                leaf.cuts[i] = 0;
            } else {
                leaf.end_idx[i] = mask_to_idx[um_u];
                leaf.cuts[i] = 1;
            }
        }
        return leaf;
    }

    uint64_t h = ((uint64_t)depth * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)state << 56)
               ^ (x1 * 0xbf58476d1ce4e5b9ULL) ^ (y1 * 0x94d049bb133111ebULL)
               ^ (x2 * 0x2545f4914f6cdd1dULL) ^ ((y2 << 17) | (y2 >> 47));
    unsigned idx = (unsigned)((h ^ (h >> 32)) & (MEMO_SIZE - 1));
    for (;;) {
        ext_memo_slot *s = &m->table[idx];
        if (s->gen != m->cur_gen) break;
        if (s->depth == depth && s->state == state
                && s->x1 == x1 && s->y1 == y1 && s->x2 == x2 && s->y2 == y2) {
            return s->val;
        }
        idx = (idx + 1) & (MEMO_SIZE - 1);
    }

    const uint64_t half = side >> 1;
    ext_summary acc;
    for (unsigned i = 0; i < 10; i++) { acc.end_idx[i] = (uint8_t)i; acc.cuts[i] = 0; }

    static const uint8_t zc_qx[4] = {0, 1, 0, 1};
    static const uint8_t zc_qy[4] = {0, 0, 1, 1};

    for (unsigned k = 0; k < 4; k++) {
        const uint64_t qx = m->curve_is_hc ? hc_seq_qx[state][k] : zc_qx[k];
        const uint64_t qy = m->curve_is_hc ? hc_seq_qy[state][k] : zc_qy[k];
        const unsigned co = m->curve_is_hc ? hc_seq_child[state][k] : 0;
        const uint64_t ox = qx * half, oy = qy * half;
        const uint64_t cx1 = x1 <= ox ? 0 : (x1 - ox > half ? half : x1 - ox);
        const uint64_t cy1 = y1 <= oy ? 0 : (y1 - oy > half ? half : y1 - oy);
        const uint64_t cx2 = x2 <= ox ? 0 : (x2 - ox > half ? half : x2 - ox);
        const uint64_t cy2 = y2 <= oy ? 0 : (y2 - oy > half ? half : y2 - oy);
        ext_summary ch = ext_visit(m, depth - 1, cx1, cy1, cx2, cy2, co);
        ext_summary next_acc;
        for (unsigned i = 0; i < 10; i++) {
            const uint8_t mid_idx = acc.end_idx[i];
            next_acc.end_idx[i] = ch.end_idx[mid_idx];
            next_acc.cuts[i] = acc.cuts[i] + ch.cuts[mid_idx];
        }
        acc = next_acc;
    }

    ext_memo_slot *s = &m->table[idx];
    s->gen = m->cur_gen;
    s->depth = (uint8_t)depth;
    s->state = (uint8_t)state;
    s->x1 = x1; s->y1 = y1; s->x2 = x2; s->y2 = y2;
    s->val = acc;
    return acc;
}

static uint64_t exterior_cuts_2d(ext_memo *m, unsigned p, unsigned is_hc,
                                 uint64_t x1, uint64_t y1, uint64_t x2, uint64_t y2) {
    if (p == 0 || x1 >= x2 || y1 >= y2) return 0;
    ensure_ext_tables();
    m->cur_gen++;
    if (m->cur_gen == 0) {
        memset(m->table, 0, sizeof(m->table));
        m->cur_gen = 1;
    }
    m->curve_is_hc = is_hc;
    ext_summary res = ext_visit(m, p, x1, y1, x2, y2, 0);
    return (uint64_t)res.cuts[9]; /* STATE_INDEX[31] == 9 */
}

EXPORT int sfc_2d_rect_costs_batch(unsigned p, unsigned is_hc,
                                   const int64_t *rects, size_t n,
                                   int64_t *out_cl, int64_t *out_ext, int64_t *out_cut) {
    if (p > 60) return -1;
    ext_memo *memo = (ext_memo *)calloc(1, sizeof(ext_memo));
    if (!memo) return -1;
    for (size_t i = 0; i < n; i++) {
        const uint64_t x1 = (uint64_t)rects[4 * i + 0];
        const uint64_t y1 = (uint64_t)rects[4 * i + 1];
        const uint64_t x2 = (uint64_t)rects[4 * i + 2];
        const uint64_t y2 = (uint64_t)rects[4 * i + 3];
        out_cl[i] = (int64_t)(is_hc ? hc_local_cost_2d(p, x1, y1, x2, y2)
                                    : zc_local_cost_2d(p, x1, y1, x2, y2));
        out_ext[i] = (int64_t)exterior_cuts_2d(memo, p, is_hc, x1, y1, x2, y2);
        out_cut[i] = (int64_t)(is_hc ? hc_full_cut_2d(p, x1, y1, x2, y2)
                                     : zc_full_cut_2d(p, x1, y1, x2, y2));
    }
    free(memo);
    return 0;
}

/* =========================================================================
 * Part 3: Full End-to-End C Certificate U_pi(Q; H) (<0.2 ms per query!)
 * ========================================================================= */

static int cmp_i64(const void *a, const void *b) {
    const int64_t va = *(const int64_t *)a;
    const int64_t vb = *(const int64_t *)b;
    return (va > vb) - (va < vb);
}

static int64_t sat_query_2d(const int64_t *sat, unsigned h_bits, unsigned shift,
                            int64_t x1, int64_t y1, int64_t x2, int64_t y2) {
    const int64_t stride = ((int64_t)1 << h_bits) + 1;
    const int64_t a = x1 >> shift;
    const int64_t b = y1 >> shift;
    const int64_t c = (x2 + ((int64_t)1 << shift) - 1) >> shift;
    const int64_t d = (y2 + ((int64_t)1 << shift) - 1) >> shift;
    return sat[c * stride + d] - sat[a * stride + d] - sat[c * stride + b] + sat[a * stride + b];
}

/* Computes exact U_pi(Q; H) (with histogram SAT counts AND pyramid key-position caps!)
 * for a batch of queries rects[n_queries * 4], writing total U_pi(Q; H) into out_u[n_queries].
 *
 * Parameters:
 *   p          : grid bits (N = 2^p)
 *   is_hc      : 1 for HC, 0 for ZC
 *   records    : total records n
 *   h_bits     : histogram depth ell (side = 2^h_bits)
 *   sat        : (side + 1) * (side + 1) row-major prefix sum table
 *   pyr_starts : concatenated pyramid start arrays for level = 0..h_bits
 *   pyr_counts : concatenated pyramid count arrays for level = 0..h_bits
 *   pyr_offsets: offset of level g in pyr_starts / pyr_counts (length h_bits + 1)
 *   n_levels   : H - 1 (number of non-root tree levels)
 *   capacities : level capacities B^1 .. B^{H-1}
 *   level_nodes: level node counts ceil(n / B^t)
 */
typedef struct {
    ext_memo memo;
    size_t max_cells;
    int64_t *buf_first;
    int64_t *buf_last;
} cert_workspace;

EXPORT void *cert_workspace_create(unsigned h_bits) {
    cert_workspace *ws = (cert_workspace *)calloc(1, sizeof(cert_workspace));
    if (!ws) return NULL;
    ws->max_cells = (size_t)1 << (2 * h_bits);
    ws->buf_first = (int64_t *)malloc(ws->max_cells * sizeof(int64_t));
    ws->buf_last = (int64_t *)malloc(ws->max_cells * sizeof(int64_t));
    if (!ws->buf_first || !ws->buf_last) {
        free(ws->buf_first);
        free(ws->buf_last);
        free(ws);
        return NULL;
    }
    return ws;
}

EXPORT void cert_workspace_destroy(void *ptr) {
    if (!ptr) return;
    cert_workspace *ws = (cert_workspace *)ptr;
    free(ws->buf_first);
    free(ws->buf_last);
    free(ws);
}

EXPORT int cert_u_hist_batch_ws(void *ws_ptr,
                                unsigned p, unsigned is_hc, int64_t records,
                                unsigned h_bits, const int64_t *sat,
                                const int64_t *pyr_starts, const int64_t *pyr_counts,
                                const int64_t *pyr_offsets,
                                unsigned n_levels, const int64_t *capacities, const int64_t *level_nodes,
                                const int64_t *rects, size_t n_queries, int64_t *out_u) {
    if (!ws_ptr || p > 60 || h_bits > p || n_levels > 32) return -1;
    cert_workspace *ws = (cert_workspace *)ws_ptr;
    if (((size_t)1 << (2 * h_bits)) > ws->max_cells) return -1;
    ext_memo *memo = &ws->memo;
    int64_t *buf_first = ws->buf_first;
    int64_t *buf_last = ws->buf_last;
    const unsigned h_shift = p - h_bits;

    for (size_t qi = 0; qi < n_queries; qi++) {
        const int64_t x1 = rects[4 * qi + 0];
        const int64_t y1 = rects[4 * qi + 1];
        const int64_t x2 = rects[4 * qi + 2];
        const int64_t y2 = rects[4 * qi + 3];
        const int64_t wx = x2 - x1, wy = y2 - y1;
        const int is_sq = (wx == wy);
        const int64_t K_ans = sat_query_2d(sat, h_bits, h_shift, x1, y1, x2, y2);

        int64_t upper[32];
        for (unsigned t = 0; t < n_levels; t++) upper[t] = level_nodes[t];

        /* Storage for slots to run position-cap check after base pass */
        int64_t s_rx1[128], s_ry1[128], s_rx2[128], s_ry2[128];
        int64_t s_kr[128], s_held[128], s_cl[128], s_ext[128];
        unsigned s_shift[128];
        unsigned n_slots = 0;

        for (unsigned j = 0; j <= p; j++) {
            const int64_t m = (int64_t)1 << j;
            const int64_t top = (int64_t)1 << (p - j);
            const int64_t cx1 = x1 >> j;
            const int64_t cy1 = y1 >> j;
            const int64_t cx2 = (x2 + m - 1) >> j;
            const int64_t cy2 = (y2 + m - 1) >> j;

            for (int kind = 0; kind < (is_sq ? 2 : 1); kind++) {
                int64_t bx1 = cx1, by1 = cy1, bx2 = cx2, by2 = cy2;
                if (kind == 1) {
                    const int64_t side = (cx2 - cx1) > (cy2 - cy1) ? (cx2 - cx1) : (cy2 - cy1);
                    const int64_t hx = (cx1 + side < top) ? (cx1 + side) : top;
                    const int64_t hy = (cy1 + side < top) ? (cy1 + side) : top;
                    bx1 = hx - side; by1 = hy - side; bx2 = hx; by2 = hy;
                }
                const unsigned q_bits = p - j;
                uint64_t cl, ext, cut;
                if (q_bits == 0) {
                    cl = 1; ext = 0; cut = 0;
                } else {
                    cl = is_hc ? hc_local_cost_2d(q_bits, (uint64_t)bx1, (uint64_t)by1, (uint64_t)bx2, (uint64_t)by2)
                               : zc_local_cost_2d(q_bits, (uint64_t)bx1, (uint64_t)by1, (uint64_t)bx2, (uint64_t)by2);
                    ext = exterior_cuts_2d(memo, q_bits, is_hc, (uint64_t)bx1, (uint64_t)by1, (uint64_t)bx2, (uint64_t)by2);
                    cut = is_hc ? hc_full_cut_2d(q_bits, (uint64_t)bx1, (uint64_t)by1, (uint64_t)bx2, (uint64_t)by2)
                                : zc_full_cut_2d(q_bits, (uint64_t)bx1, (uint64_t)by1, (uint64_t)bx2, (uint64_t)by2);
                }
                const int64_t rx1 = bx1 << j, ry1 = by1 << j, rx2 = bx2 << j, ry2 = by2 << j;
                const int64_t rx = rx2 - rx1, ry = ry2 - ry1;
                int64_t kr = records;
                if (rx < kr) kr = rx;
                if (ry < kr) kr = ry;
                const int64_t shell_k = K_ans + (rx - wx) + (ry - wy);
                if (shell_k < kr) kr = shell_k;
                const int64_t held = sat_query_2d(sat, h_bits, h_shift, rx1, ry1, rx2, ry2);
                if (held < kr) kr = held;

                for (unsigned t = 0; t < n_levels; t++) {
                    const int64_t cap = capacities[t];
                    const int64_t full = (kr + cap - 1) / cap + (int64_t)cut;
                    const int64_t ans_b = (kr / cap + 2 * (int64_t)cl) < kr ? (kr / cap + 2 * (int64_t)cl) : kr;
                    const int64_t bridge = ans_b + (int64_t)ext;
                    if (full < upper[t]) upper[t] = full;
                    if (bridge < upper[t]) upper[t] = bridge;
                }

                s_rx1[n_slots] = rx1; s_ry1[n_slots] = ry1;
                s_rx2[n_slots] = rx2; s_ry2[n_slots] = ry2;
                s_kr[n_slots] = kr; s_held[n_slots] = held;
                s_cl[n_slots] = (int64_t)cl; s_ext[n_slots] = (int64_t)ext;
                s_shift[n_slots] = j;
                n_slots++;
            }
        }

        /* Position-cap refinement (matching Histogram.held_nodes in eval_rankspace_bounds.py) */
        for (unsigned si = 0; si < n_slots; si++) {
            int any_useful = 0;
            for (unsigned t = 0; t < n_levels; t++) {
                const int64_t cap = capacities[t];
                const int64_t fl = (s_held[si] + cap - 1) / cap + s_ext[si];
                if (fl < upper[t]) { any_useful = 1; break; }
            }
            if (!any_useful) continue;

            const unsigned sh = s_shift[si] > h_shift ? s_shift[si] : h_shift;
            const unsigned pyr_lvl = sh - h_shift;
            const int64_t p_side = (int64_t)1 << (h_bits - pyr_lvl);
            const int64_t a = s_rx1[si] >> sh;
            const int64_t b = s_ry1[si] >> sh;
            const int64_t c = (s_rx2[si] + ((int64_t)1 << sh) - 1) >> sh;
            const int64_t d = (s_ry2[si] + ((int64_t)1 << sh) - 1) >> sh;

            const int64_t *st_grid = pyr_starts + pyr_offsets[pyr_lvl];
            const int64_t *ct_grid = pyr_counts + pyr_offsets[pyr_lvl];
            size_t m_keep = 0;
            for (int64_t r = a; r < c; r++) {
                const int64_t row_off = r * p_side;
                for (int64_t col = b; col < d; col++) {
                    const int64_t cnt = ct_grid[row_off + col];
                    if (cnt > 0) {
                        const int64_t st = st_grid[row_off + col];
                        buf_first[m_keep] = st;
                        buf_last[m_keep] = st + cnt - 1;
                        m_keep++;
                    }
                }
            }
            if (m_keep > 1) {
                qsort(buf_first, m_keep, sizeof(int64_t), cmp_i64);
                qsort(buf_last, m_keep, sizeof(int64_t), cmp_i64);
            }
            for (unsigned t = 0; t < n_levels; t++) {
                const int64_t cap = capacities[t];
                const int64_t fl = (s_held[si] + cap - 1) / cap + s_ext[si];
                if (fl >= upper[t]) continue;
                int64_t nodes_held = 0;
                if (m_keep > 0) {
                    int64_t prev_high = -1;
                    for (size_t z = 0; z < m_keep; z++) {
                        const int64_t lo_n = buf_first[z] / cap;
                        const int64_t hi_n = buf_last[z] / cap;
                        nodes_held += (hi_n - lo_n + 1);
                        if (z > 0 && lo_n == prev_high) nodes_held -= 1;
                        prev_high = hi_n;
                    }
                }
                int64_t ans = s_kr[si];
                const int64_t b2 = s_kr[si] / cap + 2 * s_cl[si];
                if (b2 < ans) ans = b2;
                if (nodes_held < ans) ans = nodes_held;
                if (ans + s_ext[si] < upper[t]) upper[t] = ans + s_ext[si];
            }
        }

        int64_t total = 1;
        for (unsigned t = 0; t < n_levels; t++) total += upper[t];
        out_u[qi] = total;
    }

    return 0;
}

EXPORT int cert_u_hist_batch(unsigned p, unsigned is_hc, int64_t records,
                             unsigned h_bits, const int64_t *sat,
                             const int64_t *pyr_starts, const int64_t *pyr_counts,
                             const int64_t *pyr_offsets,
                             unsigned n_levels, const int64_t *capacities, const int64_t *level_nodes,
                             const int64_t *rects, size_t n_queries, int64_t *out_u) {
    void *ws = cert_workspace_create(h_bits);
    if (!ws) return -1;
    int rc = cert_u_hist_batch_ws(
        ws, p, is_hc, records, h_bits, sat, pyr_starts, pyr_counts, pyr_offsets,
        n_levels, capacities, level_nodes, rects, n_queries, out_u
    );
    cert_workspace_destroy(ws);
    return rc;
}

/* Theorem 4: Exact Parquet retention certificate U_t(Q; H) over general multi-row-per-cell tables.
 * Unlike R-tree cert_u_hist_batch (which applies rank-space 1-point-per-row/col caps |R_x|, |R_y| <= N),
 * Parquet cells hold arbitrarily many rows; K_R is bounded directly by the 64-bit 2D histogram prefix sum
 * sat_query_2d(sat, h_bits, p - h_bits, rx1, ry1, rx2, ry2), and U_t minimizes Theorem 4 over all dyadic
 * outward roundings R in {Q^(0)..Q^(p)} (plus aligned square completions when Q is square).
 */
EXPORT int cert_ut_parquet_batch_ws(void *ws_ptr,
                                    unsigned p, unsigned is_hc,
                                    unsigned h_bits, const int64_t *sat,
                                    int64_t rg_rows, int64_t n_units,
                                    const int64_t *rects, size_t n_queries, int64_t *out_ut) {
    if (!ws_ptr || p > 60 || h_bits > p || rg_rows <= 0 || n_units < 0) return -1;
    cert_workspace *ws = (cert_workspace *)ws_ptr;
    ext_memo *memo = &ws->memo;
    const unsigned h_shift = p - h_bits;

    for (size_t qi = 0; qi < n_queries; qi++) {
        const int64_t x1 = rects[4 * qi + 0];
        const int64_t y1 = rects[4 * qi + 1];
        const int64_t x2 = rects[4 * qi + 2];
        const int64_t y2 = rects[4 * qi + 3];
        if (x1 >= x2 || y1 >= y2) {
            out_ut[qi] = 0;
            continue;
        }
        const int is_sq = ((x2 - x1) == (y2 - y1));
        int64_t best_u = n_units;

        for (unsigned j = 0; j <= p; j++) {
            const int64_t m = (int64_t)1 << j;
            const int64_t top = (int64_t)1 << (p - j);
            const int64_t cx1 = x1 >> j;
            const int64_t cy1 = y1 >> j;
            const int64_t cx2 = (x2 + m - 1) >> j;
            const int64_t cy2 = (y2 + m - 1) >> j;

            for (int kind = 0; kind < (is_sq ? 2 : 1); kind++) {
                int64_t bx1 = cx1, by1 = cy1, bx2 = cx2, by2 = cy2;
                if (kind == 1) {
                    const int64_t side = (cx2 - cx1) > (cy2 - cy1) ? (cx2 - cx1) : (cy2 - cy1);
                    const int64_t hx = (cx1 + side < top) ? (cx1 + side) : top;
                    const int64_t hy = (cy1 + side < top) ? (cy1 + side) : top;
                    bx1 = hx - side; by1 = hy - side; bx2 = hx; by2 = hy;
                }
                const unsigned q_bits = p - j;
                uint64_t cl, ext, cut;
                if (q_bits == 0) {
                    cl = 1; ext = 0; cut = 0;
                } else {
                    cl = is_hc ? hc_local_cost_2d(q_bits, (uint64_t)bx1, (uint64_t)by1, (uint64_t)bx2, (uint64_t)by2)
                               : zc_local_cost_2d(q_bits, (uint64_t)bx1, (uint64_t)by1, (uint64_t)bx2, (uint64_t)by2);
                    ext = exterior_cuts_2d(memo, q_bits, is_hc, (uint64_t)bx1, (uint64_t)by1, (uint64_t)bx2, (uint64_t)by2);
                    cut = is_hc ? hc_full_cut_2d(q_bits, (uint64_t)bx1, (uint64_t)by1, (uint64_t)bx2, (uint64_t)by2)
                                : zc_full_cut_2d(q_bits, (uint64_t)bx1, (uint64_t)by1, (uint64_t)bx2, (uint64_t)by2);
                }
                const int64_t rx1 = bx1 << j, ry1 = by1 << j, rx2 = bx2 << j, ry2 = by2 << j;
                const int64_t kr = sat_query_2d(sat, h_bits, h_shift, rx1, ry1, rx2, ry2);
                const int64_t full = (kr + rg_rows - 1) / rg_rows + (int64_t)cut;
                const int64_t ans_b = (kr / rg_rows + 2 * (int64_t)cl) < kr ? (kr / rg_rows + 2 * (int64_t)cl) : kr;
                const int64_t bridge = ans_b + (int64_t)ext;
                if (full < best_u) best_u = full;
                if (bridge < best_u) best_u = bridge;
            }
        }
        out_ut[qi] = best_u;
    }
    return 0;
}

EXPORT int cert_ut_parquet_batch(unsigned p, unsigned is_hc,
                                 unsigned h_bits, const int64_t *sat,
                                 int64_t rg_rows, int64_t n_units,
                                 const int64_t *rects, size_t n_queries, int64_t *out_ut) {
    void *ws = cert_workspace_create(h_bits);
    if (!ws) return -1;
    int rc = cert_ut_parquet_batch_ws(ws, p, is_hc, h_bits, sat, rg_rows, n_units, rects, n_queries, out_ut);
    cert_workspace_destroy(ws);
    return rc;
}

/* =========================================================================
 * Part 4: Doug Moore [30] Box-Extremes (O(d*p) Span & Successor Run Stepping)
 * ========================================================================= */

enum { MOORE_MAX_D = 6 };

typedef struct { uint64_t hi, lo; } u128;

static inline u128 u128_shl_or(u128 x, unsigned d, unsigned q) {
    if (d == 0) return x;
    u128 r;
    r.hi = (x.hi << d) | (x.lo >> (64 - d));
    r.lo = (x.lo << d) | (uint64_t)q;
    return r;
}

static inline void u128_inc(u128 *x) {
    x->lo++;
    if (x->lo == 0) x->hi++;
}

typedef struct {
    unsigned d;
    uint64_t lo[MOORE_MAX_D], hi[MOORE_MAX_D];
    const uint8_t *orthant;
    const uint16_t *next;
} moore_ctx;

/* O(d * p) exact first/last key in box (Doug Moore [30] hilbert_box_pt).
 * Because every orthant splits each coordinate independently at its midpoint,
 * any sub-cube that meets the half-open box [lo, hi) has AT LEAST ONE child
 * orthant that also meets [lo, hi) — so greedy choice of the first (for min)
 * or last (for max) intersecting child orthant NEVER backtracks and runs in
 * strictly p steps! */
static int moore_extreme_key(const moore_ctx *c, unsigned p, int find_max, u128 *out_key) {
    uint64_t corner[MOORE_MAX_D] = {0};
    unsigned state = 0;
    u128 key = {0, 0};
    const unsigned children = 1u << c->d;
    const unsigned all = children - 1u;

    for (unsigned lvl = p; lvl > 0; lvl--) {
        const uint64_t half = (uint64_t)1 << (lvl - 1);
        unsigned out_lower = 0, out_upper = 0;
        for (unsigned a = 0; a < c->d; a++) {
            const uint64_t mid = corner[a] + half;
            out_lower |= (unsigned)(mid <= c->lo[a]) << a;
            out_upper |= (unsigned)(mid >= c->hi[a]) << a;
        }
        const uint8_t *orth = c->orthant + ((size_t)state << c->d);
        const uint16_t *nxt = c->next + ((size_t)state << c->d);
        int chosen = -1;
        for (unsigned step = 0; step < children; step++) {
            const unsigned q = find_max ? (children - 1u - step) : step;
            const unsigned upper = orth[q];
            const unsigned lower = ~upper & all;
            if (!((upper & out_upper) | (lower & out_lower))) {
                chosen = (int)q;
                for (unsigned a = 0; a < c->d; a++) {
                    if ((upper >> a) & 1u) corner[a] += half;
                }
                key = u128_shl_or(key, c->d, q);
                state = nxt[q];
                break;
            }
        }
        if (chosen < 0) return 0;
    }
    *out_key = key;
    return 1;
}

/* Moore next_match: smallest key >= target that lies inside box [lo, hi).
 * If tight == 0, every key in this subtree is already > target, so take the
 * greedy first intersecting orthant in O(level) steps without branching! */
static int moore_next_in_box(const moore_ctx *c, const uint64_t *corner,
                             unsigned lvl, unsigned state, int tight,
                             u128 target, u128 prefix, u128 *out_key) {
    if (lvl == 0) {
        *out_key = prefix;
        return 1;
    }
    const unsigned children = 1u << c->d;
    const unsigned all = children - 1u;
    const uint64_t half = (uint64_t)1 << (lvl - 1);
    unsigned out_lower = 0, out_upper = 0;
    for (unsigned a = 0; a < c->d; a++) {
        const uint64_t mid = corner[a] + half;
        out_lower |= (unsigned)(mid <= c->lo[a]) << a;
        out_upper |= (unsigned)(mid >= c->hi[a]) << a;
    }
    const unsigned shift = c->d * (lvl - 1);
    const unsigned q_min = tight
        ? (unsigned)((shift >= 64 ? (target.hi >> (shift - 64)) : (target.lo >> shift)) & all)
        : 0u;

    const uint8_t *orth = c->orthant + ((size_t)state << c->d);
    const uint16_t *nxt = c->next + ((size_t)state << c->d);
    for (unsigned q = q_min; q < children; q++) {
        const unsigned upper = orth[q];
        const unsigned lower = ~upper & all;
        if ((upper & out_upper) | (lower & out_lower)) continue;
        uint64_t ch_corner[MOORE_MAX_D];
        for (unsigned a = 0; a < c->d; a++) {
            ch_corner[a] = corner[a] + (((upper >> a) & 1u) ? half : 0);
        }
        if (moore_next_in_box(c, ch_corner, lvl - 1, nxt[q],
                              tight && (q == q_min), target,
                              u128_shl_or(prefix, c->d, q), out_key)) {
            return 1;
        }
    }
    return 0;
}

/* Smallest key >= target that lies OUTSIDE box [lo, hi) (marks the end of the current run!). */
static int moore_next_out_box(const moore_ctx *c, const uint64_t *corner,
                              unsigned lvl, unsigned state, int tight,
                              u128 target, u128 prefix, u128 *out_key) {
    if (lvl == 0) {
        *out_key = prefix;
        return 1;
    }
    const unsigned children = 1u << c->d;
    const unsigned all = children - 1u;
    const uint64_t half = (uint64_t)1 << (lvl - 1);
    unsigned out_lower = 0, out_upper = 0, in_lower = 0, in_upper = 0;
    for (unsigned a = 0; a < c->d; a++) {
        const uint64_t lo = c->lo[a], hi = c->hi[a], co = corner[a];
        const uint64_t mid = co + half;
        out_lower |= (unsigned)(mid <= lo) << a;
        out_upper |= (unsigned)(mid >= hi) << a;
        in_lower |= (unsigned)(co >= lo && mid <= hi) << a;
        in_upper |= (unsigned)(mid >= lo && mid + half <= hi) << a;
    }
    const unsigned shift = c->d * (lvl - 1);
    const unsigned q_min = tight
        ? (unsigned)((shift >= 64 ? (target.hi >> (shift - 64)) : (target.lo >> shift)) & all)
        : 0u;

    const uint8_t *orth = c->orthant + ((size_t)state << c->d);
    const uint16_t *nxt = c->next + ((size_t)state << c->d);
    for (unsigned q = q_min; q < children; q++) {
        const unsigned upper = orth[q];
        const unsigned lower = ~upper & all;
        /* Wholly inside Q -> contains NO outside keys; skip in O(1)! */
        if (((upper & in_upper) | (lower & in_lower)) == all) continue;
        /* Wholly outside Q AND not tight -> first cell of this orthant (q followed by 0s) is the exact answer! */
        if (!tight && ((upper & out_upper) | (lower & out_lower))) {
            u128 ans = u128_shl_or(prefix, c->d, q);
            for (unsigned r = lvl - 1; r > 0; r--) ans = u128_shl_or(ans, c->d, 0);
            *out_key = ans;
            return 1;
        }
        uint64_t ch_corner[MOORE_MAX_D];
        for (unsigned a = 0; a < c->d; a++) {
            ch_corner[a] = corner[a] + (((upper >> a) & 1u) ? half : 0);
        }
        if (moore_next_out_box(c, ch_corner, lvl - 1, nxt[q],
                               tight && (q == q_min), target,
                               u128_shl_or(prefix, c->d, q), out_key)) {
            return 1;
        }
    }
    return 0;
}

/* Batch O(d*p) box-extremes (global span min_key..max_key, writing span_len low 64 bits). */
EXPORT int moore_box_extremes_batch(unsigned d, unsigned p, unsigned states,
                                    const uint8_t *orthant, const uint16_t *next,
                                    const int64_t *boxes, size_t n, uint64_t *span_lo) {
    if (d < 2 || d > MOORE_MAX_D || p > 21 * 6 / d || states == 0) {
        if (d < 2 || d > MOORE_MAX_D || d * p > 126 || states == 0) return -1;
    }
    const int64_t side = (int64_t)1 << p;
    for (size_t i = 0; i < n; i++) {
        const int64_t *box = boxes + 2 * d * i;
        moore_ctx ctx = {.d = d, .orthant = orthant, .next = next};
        int empty = 0;
        for (unsigned a = 0; a < d; a++) {
            if (box[a] < 0 || box[a] > box[d + a] || box[d + a] > side) return -1;
            ctx.lo[a] = (uint64_t)box[a];
            ctx.hi[a] = (uint64_t)box[d + a];
            empty |= (box[a] == box[d + a]);
        }
        if (empty) { span_lo[i] = 0; continue; }
        u128 kmin, kmax;
        moore_extreme_key(&ctx, p, 0, &kmin);
        moore_extreme_key(&ctx, p, 1, &kmax);
        span_lo[i] = (kmax.lo - kmin.lo) + 1ULL;
    }
    return 0;
}

/* Batch Moore successor-based exact C_L counter (next_in_box <-> next_out_box stepping). */
EXPORT int moore_box_runs_batch(unsigned d, unsigned p, unsigned states,
                                const uint8_t *orthant, const uint16_t *next,
                                const int64_t *boxes, size_t n, uint64_t *runs) {
    if (d < 2 || d > MOORE_MAX_D || d * p > 126 || states == 0) return -1;
    const int64_t side = (int64_t)1 << p;
    const uint64_t origin[MOORE_MAX_D] = {0};
    for (size_t i = 0; i < n; i++) {
        const int64_t *box = boxes + 2 * d * i;
        moore_ctx ctx = {.d = d, .orthant = orthant, .next = next};
        int empty = 0, full = 1;
        for (unsigned a = 0; a < d; a++) {
            if (box[a] < 0 || box[a] > box[d + a] || box[d + a] > side) return -1;
            ctx.lo[a] = (uint64_t)box[a];
            ctx.hi[a] = (uint64_t)box[d + a];
            empty |= (box[a] == box[d + a]);
            full &= (box[a] == 0 && box[d + a] == side);
        }
        if (empty) { runs[i] = 0; continue; }
        if (full) { runs[i] = 1; continue; }
        u128 cur = {0, 0}, zero_p = {0, 0}, hit, gap;
        uint64_t cnt = 0;
        while (moore_next_in_box(&ctx, origin, p, 0, 1, cur, zero_p, &hit)) {
            cnt++;
            cur = hit;
            u128_inc(&cur);
            /* Check overflow past 2^{d*p} - 1 */
            if (d * p < 64 && (cur.lo >> (d * p)) != 0) break;
            if (d * p >= 64 && (cur.hi >> (d * p - 64)) != 0) break;
            if (!moore_next_out_box(&ctx, origin, p, 0, 1, cur, zero_p, &gap)) break;
            cur = gap;
            u128_inc(&cur);
            if (d * p < 64 && (cur.lo >> (d * p)) != 0) break;
            if (d * p >= 64 && (cur.hi >> (d * p - 64)) != 0) break;
        }
        runs[i] = cnt;
    }
    return 0;
}
