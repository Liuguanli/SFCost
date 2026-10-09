#include "internal.h"

#include <string.h>

static const unsigned char CHILDREN[8][4] = {
    {6, 7, 0, 0}, {4, 1, 5, 1}, {2, 2, 6, 7}, {3, 4, 3, 5},
    {1, 3, 4, 4}, {5, 5, 1, 3}, {0, 6, 2, 6}, {7, 0, 7, 2}
};
static const unsigned char LENGTHS[8] = {2, 1, 2, 1, 2, 2, 1, 1};

static sfc_coord prefix(
    unsigned bits, sfc_coord boundary, sfc_coord length,
    unsigned orientation, sfc_stats *stats
) {
    if (!length) return 0;
    unsigned shift = 1;
    sfc_coord value = boundary;
    while (!(value & 1)) {
        ++shift;
        value >>= 1;
    }
    sfc_coord size = (sfc_coord)1 << shift;
    unsigned depth = bits - shift;
    sfc_coord row = boundary >> shift, limit = length / size, partial = length % size;
    sfc_coord smaller[8] = {0};
    int tight = (int)orientation;
    if (limit == (sfc_coord)1 << depth) {
        smaller[orientation] = 1;
        tight = -1;
    }
    for (unsigned bit = depth; bit-- > 0;) {
        unsigned row_bit = (unsigned)((row >> bit) & 1) << 1;
        sfc_coord following[8] = {0};
        for (unsigned state = 0; state < 8; ++state) {
            if (smaller[state]) {
                following[CHILDREN[state][row_bit]] += smaller[state];
                following[CHILDREN[state][row_bit + 1]] += smaller[state];
                ++stats->states;
                stats->child_transitions += 2;
            }
        }
        if (tight >= 0) {
            unsigned bound_bit = (unsigned)((limit >> bit) & 1);
            if (bound_bit) ++following[CHILDREN[tight][row_bit]];
            tight = CHILDREN[tight][row_bit + bound_bit];
            ++stats->states;
            ++stats->child_transitions;
        }
        memcpy(smaller, following, sizeof(smaller));
    }
    sfc_coord total = 0;
    for (unsigned state = 0; state < 8; ++state)
        total += smaller[state] * LENGTHS[state];
    if (partial) {
        if (LENGTHS[tight] == 2)
            total += 1 + (size - 1 < partial);
        else
            total += size / 2 - (tight == 3 || tight == 7) < partial;
    }
    return total;
}

static sfc_coord horizontal(
    unsigned bits, sfc_coord boundary, sfc_coord low, sfc_coord high,
    unsigned orientation, sfc_stats *stats
) {
    if (!boundary || boundary == (sfc_coord)1 << bits || low == high) return 0;
    return prefix(bits, boundary, high, orientation, stats)
        - prefix(bits, boundary, low, orientation, stats);
}

sfc_status sfc_hilbert_2d(
    unsigned bits, const sfc_query *query, sfc_big *out,
    sfc_stats *stats, sfc_error *error
) {
    (void)error;
    sfc_coord n = (sfc_coord)1 << bits;
    sfc_coord total = horizontal(bits, query->low[1], query->low[0], query->high[0], 0, stats)
        + horizontal(bits, query->high[1], query->low[0], query->high[0], 0, stats)
        + horizontal(bits, n - query->low[0], query->low[1], query->high[1], 1, stats)
        + horizontal(bits, n - query->high[0], query->low[1], query->high[1], 1, stats);
    sfc_big_coord(out, total);
    return SFC_OK;
}
