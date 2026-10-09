#include "internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CATALOGUE_SIZE (6 * SFC_MAX_DIMENSIONS + 1)
#define FIELD_BITS 6
#define FIELD_MASK 63u

typedef struct {
    unsigned length;
    sfc_coord low[CATALOGUE_SIZE], high[CATALOGUE_SIZE];
    unsigned char flags[CATALOGUE_SIZE], reflected[CATALOGUE_SIZE];
} catalogue;

typedef struct {
    uint64_t key;
    sfc_big weight;
    unsigned char occupied;
} entry;

typedef struct { entry *entries; size_t length, capacity; } frontier;

void sfc_hilbert_rules(sfc_context *context) {
    unsigned d = context->config.dimensions;
    for (unsigned quadrant = 0; quadrant < (1u << d); ++quadrant) {
        unsigned flips = 0;
        for (unsigned axis = 0; axis < d; ++axis) {
            context->child_permutation[quadrant][axis] = axis;
            flips ^= (quadrant >> axis) & 1;
        }
        for (unsigned axis = d; axis-- > 0;) {
            if ((quadrant >> axis) & 1) {
                flips ^= 1;
            } else {
                unsigned saved = context->child_permutation[quadrant][0];
                context->child_permutation[quadrant][0] = context->child_permutation[quadrant][axis];
                context->child_permutation[quadrant][axis] = saved;
                unsigned difference = (flips ^ (flips >> axis)) & 1;
                flips ^= difference | (difference << axis);
            }
        }
        context->child_flips[quadrant] = flips;
    }
}

static int find_interval(const catalogue *cat, sfc_coord low, sfc_coord high) {
    for (unsigned i = 0; i < cat->length; ++i)
        if (cat->low[i] == low && cat->high[i] == high) return (int)i;
    return -1;
}

static int add_interval(catalogue *cat, sfc_coord low, sfc_coord high) {
    if (low >= high || find_interval(cat, low, high) >= 0) return 1;
    if (cat->length == CATALOGUE_SIZE) return 0;
    cat->low[cat->length] = low;
    cat->high[cat->length++] = high;
    return 1;
}

static int make_catalogue(const sfc_query *query, sfc_coord side, unsigned d, catalogue *cat) {
    memset(cat, 0, sizeof(*cat));
    if (!add_interval(cat, 0, side)) return 0;
    for (unsigned axis = 0; axis < d; ++axis) {
        sfc_coord a = query->low[axis] & (side - 1);
        sfc_coord b = query->high[axis] & (side - 1);
        sfc_coord lows[3] = {a, 0, a}, highs[3] = {side, b, b};
        for (unsigned i = 0; i < 3; ++i) {
            if (lows[i] >= highs[i]) continue;
            if (!add_interval(cat, lows[i], highs[i])
                    || !add_interval(cat, side - highs[i], side - lows[i])) return 0;
        }
    }
    sfc_coord markers[4] = {0, side / 2 - 1, side / 2, side - 1};
    for (unsigned i = 0; i < cat->length; ++i) {
        int reflected = find_interval(cat, side - cat->high[i], side - cat->low[i]);
        if (reflected < 0) return 0;
        cat->reflected[i] = (unsigned char)reflected;
        for (unsigned j = 0; j < 4; ++j)
            if (cat->low[i] <= markers[j] && markers[j] < cat->high[i])
                cat->flags[i] |= 1u << j;
    }
    return 1;
}

static unsigned connector_count(const unsigned char *masks, unsigned d) {
    unsigned flags[SFC_MAX_DIMENSIONS][4];
    unsigned prefix[SFC_MAX_DIMENSIONS + 1], suffix[SFC_MAX_DIMENSIONS + 1];
    for (unsigned axis = 0; axis < d; ++axis)
        for (unsigned i = 0; i < 4; ++i) flags[axis][i] = (masks[axis] >> i) & 1;
    prefix[0] = 1;
    prefix[1] = flags[0][0] + flags[0][3];
    for (unsigned i = 2; i <= d; ++i)
        prefix[i] = prefix[i - 1] * flags[i - 1][0]
            + prefix[i - 2] * (flags[i - 2][1] + flags[i - 2][2]) * flags[i - 1][2];
    suffix[d] = 1;
    for (unsigned i = d; i-- > 0;) suffix[i] = flags[i][0] * suffix[i + 1];
    unsigned result = 0;
    for (unsigned axis = 0; axis < d; ++axis) {
        unsigned tangent = prefix[axis];
        if (axis + 1 < d) tangent *= flags[axis + 1][2] * suffix[axis + 2];
        unsigned b = flags[axis][1], c = flags[axis][2];
        result += (b + c - 2 * b * c) * tangent;
    }
    return result;
}

static uint64_t hash_key(uint64_t value) {
    value ^= value >> 30;
    value *= UINT64_C(0xbf58476d1ce4e5b9);
    value ^= value >> 27;
    value *= UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31);
}

static size_t locate(const frontier *map, uint64_t key) {
    size_t index = (size_t)hash_key(key) & (map->capacity - 1);
    while (map->entries[index].occupied && map->entries[index].key != key)
        index = (index + 1) & (map->capacity - 1);
    return index;
}

static int grow(frontier *map) {
    size_t capacity = map->capacity ? map->capacity * 2 : 16;
    if (capacity < map->capacity || capacity > SIZE_MAX / sizeof(entry)) return 0;
    frontier next = {calloc(capacity, sizeof(entry)), map->length, capacity};
    if (!next.entries) return 0;
    for (size_t i = 0; i < map->capacity; ++i)
        if (map->entries[i].occupied) next.entries[locate(&next, map->entries[i].key)] = map->entries[i];
    free(map->entries);
    *map = next;
    return 1;
}

static sfc_status insert(
    frontier *map, uint64_t key, const sfc_big *weight, size_t max_states,
    unsigned remaining, sfc_stats *stats, sfc_error *error
) {
    if (!map->capacity && !grow(map))
        return sfc_fail(error, SFC_MEMORY, "cannot allocate Hilbert state frontier");
    size_t index = locate(map, key);
    if (map->entries[index].occupied) {
        if (!sfc_big_add(&map->entries[index].weight, &map->entries[index].weight, weight))
            return sfc_fail(error, SFC_OVERFLOW, "Hilbert state weight exceeds native capacity");
        ++stats->merged_children;
        return SFC_OK;
    }
    if (max_states && map->length >= max_states) {
        char message[160];
        snprintf(message, sizeof(message), "Hilbert state limit %zu exceeded at remaining bits=%u",
                 max_states, remaining);
        return sfc_fail(error, SFC_STATE_LIMIT, message);
    }
    if (map->length >= map->capacity / 2) {
        if (!grow(map)) return sfc_fail(error, SFC_MEMORY, "cannot grow Hilbert state frontier");
        index = locate(map, key);
    }
    map->entries[index] = (entry){key, *weight, 1};
    ++map->length;
    if (map->length > stats->peak_states) stats->peak_states = map->length;
    return SFC_OK;
}

static unsigned first_bit(uint64_t value) {
    unsigned result = 0;
    while (!(value & 1)) { ++result; value >>= 1; }
    return result;
}

sfc_status sfc_hilbert_nd(
    const sfc_context *context, const sfc_query *query, size_t max_states,
    sfc_big *out, sfc_stats *stats, sfc_error *error
) {
    unsigned d = context->config.dimensions, p = context->config.bits[0];
    sfc_coord n = (sfc_coord)1 << p;
    sfc_big_zero(out);
    int full = 1;
    for (unsigned axis = 0; axis < d; ++axis)
        if (query->low[axis] || query->high[axis] != n) full = 0;
    if (!p || full) return SFC_OK;
    catalogue current, next;
    if (!make_catalogue(query, n, d, &current))
        return sfc_fail(error, SFC_INVALID, "Hilbert interval catalogue invariant failed");
    uint64_t initial = 0;
    for (unsigned axis = 0; axis < d; ++axis) {
        int identifier = find_interval(&current, query->low[axis], query->high[axis]);
        if (identifier < 0)
            return sfc_fail(error, SFC_INVALID, "initial Hilbert interval is missing");
        initial |= (uint64_t)identifier << (FIELD_BITS * axis);
    }
    unsigned first = initial & FIELD_MASK;
    if (current.reflected[first] < first)
        initial = (initial & ~(uint64_t)FIELD_MASK) | current.reflected[first];
    frontier active = {0}, following = {0};
    sfc_big one;
    sfc_big_u64(&one, 1);
    sfc_status status = insert(&active, initial, &one, max_states, p, stats, error);
    if (status != SFC_OK) goto done;
    uint64_t quadrant_masks[SFC_MAX_DIMENSIONS][2] = {{0}};
    unsigned children = 1u << d;
    uint64_t all = children == 64 ? UINT64_MAX : (UINT64_C(1) << children) - 1;
    for (unsigned axis = 0; axis < d; ++axis)
        for (unsigned quadrant = 0; quadrant < children; ++quadrant)
            quadrant_masks[axis][(quadrant >> axis) & 1] |= UINT64_C(1) << quadrant;
    for (unsigned level = p; level && active.length; --level) {
        sfc_coord side = (sfc_coord)1 << level, half = side / 2;
        uint64_t allowed[SFC_MAX_DIMENSIONS][CATALOGUE_SIZE];
        int split[2][2][CATALOGUE_SIZE];
        if (level > 1) {
            if (!make_catalogue(query, half, d, &next)) {
                status = sfc_fail(error, SFC_INVALID, "Hilbert child catalogue invariant failed");
                goto done;
            }
            for (unsigned i = 0; i < current.length; ++i) {
                for (unsigned axis = 0; axis < d; ++axis)
                    allowed[axis][i] = current.high[i] <= half ? quadrant_masks[axis][0]
                        : current.low[i] >= half ? quadrant_masks[axis][1] : all;
                for (unsigned q = 0; q < 2; ++q) {
                    sfc_coord origin = q * half;
                    sfc_coord a = current.low[i] > origin ? current.low[i] - origin : 0;
                    sfc_coord b = current.high[i] > origin ? current.high[i] - origin : 0;
                    if (b > half) b = half;
                    for (unsigned flip = 0; flip < 2; ++flip) {
                        split[q][flip][i] = -1;
                        if (a >= b) continue;
                        int id = flip ? find_interval(&next, half - b, half - a)
                            : find_interval(&next, a, b);
                        if (id < 0) {
                            status = sfc_fail(error, SFC_INVALID, "Hilbert clipped interval is missing");
                            goto done;
                        }
                        split[q][flip][i] = id;
                    }
                }
            }
        }
        stats->level_states[stats->levels++] = active.length;
        stats->states += active.length;
        for (size_t slot = 0; slot < active.capacity; ++slot) {
            if (!active.entries[slot].occupied) continue;
            const entry *item = &active.entries[slot];
            unsigned identifiers[SFC_MAX_DIMENSIONS];
            unsigned char flags[SFC_MAX_DIMENSIONS];
            for (unsigned axis = 0; axis < d; ++axis) {
                identifiers[axis] = (unsigned)(item->key >> (FIELD_BITS * axis)) & FIELD_MASK;
                flags[axis] = current.flags[identifiers[axis]];
            }
            sfc_big contribution;
            if (!sfc_big_mul_coord(&contribution, &item->weight, connector_count(flags, d))
                    || !sfc_big_add(out, out, &contribution)) {
                status = sfc_fail(error, SFC_OVERFLOW, "Hilbert count exceeds native capacity");
                goto done;
            }
            if (level == 1) continue;
            uint64_t permitted = all;
            for (unsigned axis = 0; axis < d; ++axis)
                permitted &= allowed[axis][identifiers[axis]];
            while (permitted) {
                unsigned quadrant = first_bit(permitted);
                permitted &= permitted - 1;
                uint64_t child = 0;
                for (unsigned axis = 0; axis < d; ++axis) {
                    int id = split[(quadrant >> axis) & 1]
                        [(context->child_flips[quadrant] >> axis) & 1][identifiers[axis]];
                    if (id < 0) {
                        status = sfc_fail(error, SFC_INVALID, "empty permitted Hilbert child");
                        goto done;
                    }
                    child |= (uint64_t)id << (FIELD_BITS * context->child_permutation[quadrant][axis]);
                }
                ++stats->child_transitions;
                if (!child) continue;
                unsigned first_id = child & FIELD_MASK;
                if (next.reflected[first_id] < first_id)
                    child = (child & ~(uint64_t)FIELD_MASK) | next.reflected[first_id];
                status = insert(&following, child, &item->weight, max_states, level - 1, stats, error);
                if (status != SFC_OK) goto done;
            }
        }
        free(active.entries);
        active = following;
        following = (frontier){0};
        if (level > 1) current = next;
    }
done:
    free(active.entries);
    free(following.entries);
    return status;
}
