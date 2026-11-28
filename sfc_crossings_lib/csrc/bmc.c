#include "internal.h"

typedef struct { sfc_coord numerator, denominator; } ratio;
typedef struct { ratio enter, leave; sfc_coord weight; } interval;
typedef struct { interval items[3]; unsigned length; sfc_coord full; } classes;

static const ratio ZERO = {0, 1}, ONE = {1, 1}, HALF = {1, 2};

/* Continued fractions avoid overflowing cross products of 65-bit factors. */
static int compare_ratio(ratio a, ratio b) {
    int direction = 1;
    for (;;) {
        sfc_coord qa = a.numerator / a.denominator;
        sfc_coord qb = b.numerator / b.denominator;
        if (qa != qb) return direction * (qa > qb ? 1 : -1);
        sfc_coord ra = a.numerator % a.denominator;
        sfc_coord rb = b.numerator % b.denominator;
        if (!ra || !rb) return direction * ((ra > rb) - (ra < rb));
        a = (ratio){a.denominator, ra};
        b = (ratio){b.denominator, rb};
        direction = -direction;
    }
}

static void append(classes *out, ratio enter, ratio leave, sfc_coord weight) {
    if (weight) out->items[out->length++] = (interval){enter, leave, weight};
}

static sfc_coord rise_prefix(sfc_coord limit, sfc_coord step) {
    sfc_coord half = step / 2;
    return limit < half ? 0 : (limit - half) / step + 1;
}

static classes rising(sfc_coord low, sfc_coord high, sfc_coord step) {
    classes result = {0};
    result.full = rise_prefix(high - 1, step) - rise_prefix(low, step);
    append(&result, ZERO, ONE, result.full);
    if (low % step == step / 2) append(&result, HALF, ONE, 1);
    if (high % step == step / 2) append(&result, ZERO, HALF, 1);
    return result;
}

static classes resetting(sfc_coord low, sfc_coord high, sfc_coord length) {
    classes result = {0};
    sfc_coord first = (low + length - 1) / length;
    sfc_coord last = high / length;
    result.full = last > first ? last - first : 0;
    append(&result, ZERO, ONE, result.full);
    sfc_coord partial[2];
    unsigned count = 0;
    if (low % length) partial[count++] = low / length;
    if (high % length && (!count || partial[0] != high / length))
        partial[count++] = high / length;
    for (unsigned i = 0; i < count; ++i) {
        sfc_coord start = partial[i] * length, end = start + length;
        ratio enter = ZERO, leave = ONE;
        if (high < end)
            enter = (ratio){2 * (end - high) - 1, 2 * (length - 1)};
        if (low > start)
            leave = (ratio){2 * (end - low) - 1, 2 * (length - 1)};
        append(&result, enter, leave, 1);
    }
    return result;
}

static int family_hits(const classes *axes, unsigned d, sfc_big *out) {
    ratio candidates[3 * SFC_MAX_DIMENSIONS];
    unsigned count = 0;
    sfc_big_zero(out);
    for (unsigned axis = 0; axis < d; ++axis) {
        if (!axes[axis].length) return 1;
        for (unsigned i = 0; i < axes[axis].length; ++i) {
            ratio entry = axes[axis].items[i].enter;
            unsigned j = 0;
            while (j < count && compare_ratio(entry, candidates[j])) ++j;
            if (j == count) candidates[count++] = entry;
        }
    }
    for (unsigned c = 0; c < count; ++c) {
        sfc_big inclusive, strict, difference;
        sfc_big_u64(&inclusive, 1);
        sfc_big_u64(&strict, 1);
        for (unsigned axis = 0; axis < d; ++axis) {
            sfc_coord at_most = 0, before = 0;
            for (unsigned i = 0; i < axes[axis].length; ++i) {
                interval item = axes[axis].items[i];
                if (compare_ratio(item.leave, candidates[c]) <= 0) continue;
                int order = compare_ratio(item.enter, candidates[c]);
                if (order <= 0) at_most += item.weight;
                if (order < 0) before += item.weight;
            }
            if (!sfc_big_mul_coord(&inclusive, &inclusive, at_most)
                    || !sfc_big_mul_coord(&strict, &strict, before)) return 0;
        }
        /* Assign each combination to its unique latest entry parameter. */
        if (!sfc_big_sub(&difference, &inclusive, &strict)
                || !sfc_big_add(out, out, &difference)) return 0;
    }
    return 1;
}

static sfc_status finish(
    const sfc_context *context, const sfc_query *query, sfc_metric metric,
    const sfc_big *edges, sfc_big *out, sfc_error *error
) {
    sfc_big volume, endpoints, twice_volume, twice_edges, result;
    sfc_coord first[SFC_MAX_DIMENSIONS] = {0}, last[SFC_MAX_DIMENSIONS];
    unsigned d = context->config.dimensions;
    sfc_big_u64(&volume, 1);
    for (unsigned i = 0; i < d; ++i) {
        last[i] = ((sfc_coord)1 << context->config.bits[i]) - 1;
        if (!sfc_big_mul_coord(&volume, &volume, query->high[i] - query->low[i]))
            return sfc_fail(error, SFC_OVERFLOW, "query volume exceeds native capacity");
    }
    sfc_big_u64(&endpoints, sfc_inside(query, first, d) + sfc_inside(query, last, d));
    if (!sfc_big_add(&twice_volume, &volume, &volume)
            || !sfc_big_add(&twice_edges, edges, edges))
        return sfc_fail(error, SFC_OVERFLOW, "crossing intermediate exceeds native capacity");
    if (metric == SFC_BOUNDARY_INTERSECTIONS) {
        if (!sfc_big_add(&result, &twice_edges, &endpoints)
                || !sfc_big_sub(&result, &result, &twice_volume))
            return sfc_fail(error, SFC_OVERFLOW, "inconsistent boundary-intersection intermediate");
    } else {
        if (!sfc_big_sub(&result, &twice_volume, &twice_edges)
                || !sfc_big_sub(&result, &result, &endpoints))
            return sfc_fail(error, SFC_OVERFLOW, "inconsistent endpoint crossing intermediate");
    }
    *out = result;
    return SFC_OK;
}

sfc_status sfc_bmc_count(
    const sfc_context *context, const sfc_query *query, sfc_metric metric,
    sfc_big *out, sfc_stats *stats, sfc_error *error
) {
    unsigned suffix[SFC_MAX_DIMENSIONS] = {0};
    unsigned d = context->config.dimensions;
    sfc_big edges;
    sfc_big_zero(&edges);
    for (unsigned bit = context->config.sequence_length; bit-- > 0;) {
        unsigned rise_axis = context->config.sequence[bit];
        classes axes[SFC_MAX_DIMENSIONS];
        for (unsigned axis = 0; axis < d; ++axis) {
            sfc_coord length = (sfc_coord)1 << suffix[axis];
            axes[axis] = axis == rise_axis
                ? rising(query->low[axis], query->high[axis], 2 * length)
                : resetting(query->low[axis], query->high[axis], length);
        }
        sfc_big contribution;
        if (metric == SFC_BOUNDARY_INTERSECTIONS) {
            if (!family_hits(axes, d, &contribution))
                return sfc_fail(error, SFC_OVERFLOW, "geometric family exceeds native capacity");
        } else {
            sfc_big_u64(&contribution, 1);
            for (unsigned axis = 0; axis < d; ++axis)
                if (!sfc_big_mul_coord(&contribution, &contribution, axes[axis].full))
                    return sfc_fail(error, SFC_OVERFLOW, "internal pairs exceed native capacity");
        }
        if (!sfc_big_add(&edges, &edges, &contribution))
            return sfc_fail(error, SFC_OVERFLOW, "family sum exceeds native capacity");
        ++suffix[rise_axis];
        ++stats->families;
    }
    return finish(context, query, metric, &edges, out, error);
}

sfc_status sfc_linear_2d(
    const sfc_context *context, const sfc_query *query, sfc_metric metric,
    sfc_big *out, sfc_error *error
) {
    unsigned slow = context->config.permutation[0], fast = context->config.permutation[1];
    sfc_coord nx = (sfc_coord)1 << context->config.bits[slow];
    sfc_coord ny = (sfc_coord)1 << context->config.bits[fast];
    sfc_coord x1 = query->low[slow], x2 = query->high[slow];
    sfc_coord y1 = query->low[fast], y2 = query->high[fast];
    sfc_coord width = x2 - x1, height = y2 - y1;
    sfc_big result, extra;
    if (metric == SFC_CROSSINGS) {
        sfc_big_coord(&result, 2 * (height == ny ? 1 : width));
        sfc_big_u64(&extra, (x1 == 0 && y1 == 0) + (x2 == nx && y2 == ny));
        if (!sfc_big_sub(out, &result, &extra))
            return sfc_fail(error, SFC_OVERFLOW, "inconsistent Linear endpoint count");
        return SFC_OK;
    }
    sfc_big_coord(&result, width);
    if (!sfc_big_mul_coord(&result, &result, height - 1 + (y1 > 0) + (y2 < ny)))
        return sfc_fail(error, SFC_OVERFLOW, "Linear hit product exceeds native capacity");
    sfc_big_coord(&extra, width - 1
        + (x1 > 0 && 2 * y1 < ny) + (x2 < nx && 2 * y2 > ny));
    if (!sfc_big_add(&result, &result, &extra))
        return sfc_fail(error, SFC_OVERFLOW, "Linear hit sum exceeds native capacity");
    return finish(context, query, metric, &result, out, error);
}
