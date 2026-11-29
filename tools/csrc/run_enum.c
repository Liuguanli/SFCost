/* Run enumeration: the traditional exact local cost of a d-dimensional query.
 *
 * Range decomposition descends the 2^d-ary tree of the grid (the quadtree in
 * 2D) in curve order. A node inside the query is one key interval; a node
 * outside it leaves a gap in the key order; other nodes are split. Counting
 * the maximal sequences of inside nodes gives the runs C_L without storing
 * intervals. The nodes visited meet the query boundary, so the time grows
 * with C_L.
 *
 * The curve is a table of node states, which tools/eval_cost_speed.py reads
 * from the sfc_crossings decoder: orthant[s][q] is the child that a node in
 * state s visits q-th (bit a set: upper half of axis a), and next[s][q] is
 * the state of that child. The root has state 0. Queries are half-open
 * boxes: lo[0..d) followed by hi[0..d). Build: cc -O3 -std=c11 -shared -fPIC
 */
#include <stddef.h>
#include <stdint.h>

enum { MAX_D = 6, MAX_P = 62 };

typedef struct {
    uint64_t lo[MAX_D], hi[MAX_D];
    const uint8_t *orthant;
    const uint16_t *next;
    uint64_t runs;
    int gap;
} walk;

/* One walker per dimension, so that the axis loops unroll as in a
 * hand-written quadtree or octree decomposition. The node at corner with
 * side 2^level meets the box without lying inside it. Each axis splits it
 * into a lower and an upper half; the bit masks record on which axes each
 * half lies outside or inside the box. A child is outside if it is outside
 * on one axis and inside if it is inside on all, so only children that
 * straddle the boundary are visited. A unit cell never straddles it. */
#define WALKER(D)                                                             \
    static void walk##D(walk *w, const uint64_t *corner, unsigned level,      \
                        unsigned state) {                                     \
        const unsigned all = (1u << D) - 1;                                   \
        const uint64_t half = (uint64_t)1 << (level - 1);                     \
        uint64_t middle[D];                                                   \
        unsigned out_lower = 0, out_upper = 0, in_lower = 0, in_upper = 0;    \
        for (unsigned a = 0; a < D; a++) {                                    \
            const uint64_t lo = w->lo[a], hi = w->hi[a], c = corner[a];       \
            const uint64_t m = c + half;                                      \
            middle[a] = m;                                                    \
            out_lower |= (unsigned)(m <= lo) << a;                            \
            out_upper |= (unsigned)(m >= hi) << a;                            \
            in_lower |= (unsigned)(c >= lo && m <= hi) << a;                  \
            in_upper |= (unsigned)(m >= lo && m + half <= hi) << a;           \
        }                                                                     \
        const uint8_t *orthant = w->orthant + ((size_t)state << D);           \
        const uint16_t *next = w->next + ((size_t)state << D);                \
        for (unsigned q = 0; q <= all; q++) {                                 \
            const unsigned upper = orthant[q], lower = ~upper & all;          \
            if ((upper & out_upper) | (lower & out_lower)) {                  \
                w->gap = 1;                                                   \
            } else if (((upper & in_upper) | (lower & in_lower)) == all) {    \
                w->runs += (uint64_t)w->gap;                                  \
                w->gap = 0;                                                   \
            } else {                                                          \
                uint64_t child[D];                                            \
                for (unsigned a = 0; a < D; a++)                              \
                    child[a] = (upper >> a) & 1u ? middle[a] : corner[a];     \
                walk##D(w, child, level - 1, next[q]);                        \
            }                                                                 \
        }                                                                     \
    }

WALKER(2)
WALKER(3)
WALKER(4)
WALKER(5)
WALKER(6)

/* Every state must visit each of its 2^d children exactly once. */
static int valid_tables(unsigned d, unsigned states, const uint8_t *orthant,
                        const uint16_t *next) {
    const unsigned children = 1u << d;
    for (unsigned s = 0; s < states; s++) {
        uint64_t seen = 0;
        for (unsigned q = 0; q < children; q++) {
            const unsigned o = orthant[s * children + q];
            if (o >= children || (seen >> o) & 1u || next[s * children + q] >= states)
                return 0;
            seen |= (uint64_t)1 << o;
        }
    }
    return 1;
}

/* boxes holds n rows of lo[0..d), hi[0..d). Returns 0, or -1 for invalid
 * input. */
#ifdef _WIN32
__declspec(dllexport)
#endif
int run_enum_count(unsigned d, unsigned p, unsigned states,
                   const uint8_t *orthant, const uint16_t *next,
                   const int64_t *boxes, size_t n, uint64_t *runs) {
    if (d < 2 || d > MAX_D || p > MAX_P || states == 0
            || !valid_tables(d, states, orthant, next)) return -1;
    const int64_t side = (int64_t)1 << p;
    const uint64_t origin[MAX_D] = {0};
    for (size_t i = 0; i < n; i++) {
        const int64_t *box = boxes + 2 * d * i;
        walk w = {.orthant = orthant, .next = next, .runs = 0, .gap = 1};
        int empty = 0, full = 1;
        for (unsigned a = 0; a < d; a++) {
            if (box[a] < 0 || box[a] > box[d + a] || box[d + a] > side) return -1;
            w.lo[a] = (uint64_t)box[a];
            w.hi[a] = (uint64_t)box[d + a];
            empty |= box[a] == box[d + a];
            full &= box[a] == 0 && box[d + a] == side;
        }
        runs[i] = !empty && full;
        if (empty || full) continue;
        switch (d) {
        case 2: walk2(&w, origin, p, 0); break;
        case 3: walk3(&w, origin, p, 0); break;
        case 4: walk4(&w, origin, p, 0); break;
        case 5: walk5(&w, origin, p, 0); break;
        default: walk6(&w, origin, p, 0); break;
        }
        runs[i] = w.runs;
    }
    return 0;
}
