#include "internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

sfc_status sfc_fail(sfc_error *error, sfc_status code, const char *message) {
    if (error) {
        error->code = code;
        snprintf(error->message, sizeof(error->message), "%s", message);
    }
    return code;
}

void sfc_big_coord(sfc_big *out, sfc_coord value) {
    sfc_big_zero(out);
    for (unsigned i = 0; i < 4; ++i) {
        out->limb[i] = (uint32_t)value;
        value >>= 32;
    }
}

int sfc_big_mul_coord(sfc_big *out, const sfc_big *value, sfc_coord factor) {
    sfc_big right;
    sfc_big_coord(&right, factor);
    return sfc_big_mul(out, value, &right);
}

int sfc_inside(const sfc_query *query, const sfc_coord *point, unsigned d) {
    for (unsigned i = 0; i < d; ++i)
        if (point[i] < query->low[i] || point[i] >= query->high[i]) return 0;
    return 1;
}

sfc_status sfc_create(const sfc_config *config, sfc_context **out, sfc_error *error) {
    if (!out) return sfc_fail(error, SFC_INVALID, "output context pointer is required");
    *out = NULL;
    if (!config || config->dimensions < 2 || config->dimensions > SFC_MAX_DIMENSIONS)
        return sfc_fail(error, SFC_INVALID, "dimensions must be in [2, 6]");
    if (config->kind < SFC_BMC || config->kind > SFC_HILBERT)
        return sfc_fail(error, SFC_INVALID, "unknown curve kind");
    unsigned total = 0, seen = 0, counts[SFC_MAX_DIMENSIONS] = {0};
    for (unsigned i = 0; i < config->dimensions; ++i) {
        if (config->bits[i] > SFC_MAX_PRECISION)
            return sfc_fail(error, SFC_INVALID, "axis precision must be in [0, 64]");
        total += config->bits[i];
        unsigned source = config->permutation[i];
        if (source >= config->dimensions || (seen & (1u << source)))
            return sfc_fail(error, SFC_INVALID, "axis order must be a permutation");
        seen |= 1u << source;
    }
    if (config->flips >= (1u << config->dimensions))
        return sfc_fail(error, SFC_INVALID, "flips must be a d-bit mask");
    if (config->kind == SFC_HILBERT) {
        for (unsigned i = 1; i < config->dimensions; ++i)
            if (config->bits[i] != config->bits[0])
                return sfc_fail(error, SFC_INVALID, "Hilbert requires equal bits per axis");
        if (config->sequence_length)
            return sfc_fail(error, SFC_INVALID, "Hilbert does not use a BMC sequence");
    } else {
        if (config->flips)
            return sfc_fail(error, SFC_INVALID, "flips are supported only for Hilbert");
        if (config->sequence_length != total)
            return sfc_fail(error, SFC_INVALID, "sequence length must equal total axis bits");
        for (unsigned i = 0; i < total; ++i) {
            if (config->sequence[i] >= config->dimensions)
                return sfc_fail(error, SFC_INVALID, "sequence contains an invalid axis");
            ++counts[config->sequence[i]];
        }
        for (unsigned i = 0; i < config->dimensions; ++i)
            if (counts[i] != config->bits[i])
                return sfc_fail(error, SFC_INVALID, "sequence axis multiplicity differs from bits");
        if (config->kind == SFC_LINEAR) {
            unsigned offset = 0;
            for (unsigned i = 0; i < config->dimensions; ++i) {
                unsigned axis = config->permutation[i];
                for (unsigned bit = 0; bit < config->bits[axis]; ++bit)
                    if (config->sequence[offset++] != axis)
                        return sfc_fail(error, SFC_INVALID, "Linear sequence must group axes in order");
            }
        } else if (config->kind == SFC_Z_ORDER) {
            unsigned offset = 0;
            for (unsigned bit = SFC_MAX_PRECISION; bit-- > 0;)
                for (unsigned i = 0; i < config->dimensions; ++i) {
                    unsigned axis = config->permutation[i];
                    if (bit < config->bits[axis] && config->sequence[offset++] != axis)
                        return sfc_fail(error, SFC_INVALID, "Z-order sequence must follow bit planes");
                }
        }
    }
    sfc_context *context = calloc(1, sizeof(*context));
    if (!context) return sfc_fail(error, SFC_MEMORY, "cannot allocate curve context");
    context->config = *config;
    if (config->kind == SFC_HILBERT) sfc_hilbert_rules(context);
    *out = context;
    return sfc_fail(error, SFC_OK, "");
}

void sfc_destroy(sfc_context *context) {
    free(context);
}

sfc_status sfc_validate_box(
    const sfc_context *context, const sfc_box *box, sfc_query *out, sfc_error *error
) {
    if (!context || !box || !out)
        return sfc_fail(error, SFC_INVALID, "context and query pointers are required");
    for (unsigned i = 0; i < context->config.dimensions; ++i) {
        sfc_bound a = box->lower[i], b = box->upper[i];
        if (a.top > 1 || b.top > 1 || (a.top && a.value) || (b.top && b.value))
            return sfc_fail(error, SFC_INVALID, "invalid extended coordinate");
        sfc_coord low = a.top ? (sfc_coord)1 << 64 : a.value;
        sfc_coord high = b.top ? (sfc_coord)1 << 64 : b.value;
        sfc_coord side = (sfc_coord)1 << context->config.bits[i];
        if (low > high || high > side)
            return sfc_fail(error, SFC_INVALID, "expected 0 <= lower <= upper <= axis size");
        out->low[i] = low;
        out->high[i] = high;
    }
    return SFC_OK;
}

sfc_status sfc_count(
    const sfc_context *context, const sfc_box *box, sfc_metric metric,
    size_t max_states, sfc_big *out, sfc_stats *stats, sfc_error *error
) {
    if (!out) return sfc_fail(error, SFC_INVALID, "count output pointer is required");
    if (metric != SFC_BOUNDARY_INTERSECTIONS && metric != SFC_CROSSINGS)
        return sfc_fail(error, SFC_INVALID, "unknown crossing metric");
    sfc_query query;
    sfc_status status = sfc_validate_box(context, box, &query, error);
    if (status != SFC_OK) return status;
    sfc_stats scratch;
    if (!stats) stats = &scratch;
    memset(stats, 0, sizeof(*stats));
    sfc_big result;
    sfc_big_zero(&result);
    unsigned d = context->config.dimensions;
    for (unsigned i = 0; i < d; ++i) {
        if (query.low[i] == query.high[i]) {
            *out = result;
            return sfc_fail(error, SFC_OK, "");
        }
    }
    if (context->config.kind == SFC_HILBERT) {
        sfc_query canonical;
        sfc_coord side = (sfc_coord)1 << context->config.bits[0];
        for (unsigned target = 0; target < d; ++target) {
            unsigned source = context->config.permutation[target];
            if (context->config.flips & (1u << target)) {
                canonical.low[source] = side - query.high[target];
                canonical.high[source] = side - query.low[target];
            } else {
                canonical.low[source] = query.low[target];
                canonical.high[source] = query.high[target];
            }
        }
        if (d == 2)
            status = sfc_hilbert_2d(context->config.bits[0], &canonical, &result, stats, error);
        else
            status = sfc_hilbert_nd(context, &canonical, max_states, &result, stats, error);
    } else if (d == 2 && context->config.kind == SFC_LINEAR) {
        status = sfc_linear_2d(context, &query, metric, &result, error);
    } else {
        status = sfc_bmc_count(context, &query, metric, &result, stats, error);
    }
    if (status == SFC_OK) {
        *out = result;
        sfc_fail(error, SFC_OK, "");
    }
    return status;
}

sfc_status sfc_count_many(
    const sfc_context *context, const sfc_box *boxes, size_t length,
    sfc_metric metric, size_t max_states, sfc_big *out,
    size_t *failed_index, sfc_error *error
) {
    if (!context || (length && (!boxes || !out)))
        return sfc_fail(error, SFC_INVALID, "batch input/output pointers are required");
    if (metric != SFC_BOUNDARY_INTERSECTIONS && metric != SFC_CROSSINGS)
        return sfc_fail(error, SFC_INVALID, "unknown crossing metric");
    for (size_t i = 0; i < length; ++i) {
        sfc_status status = sfc_count(context, &boxes[i], metric, max_states, &out[i], NULL, error);
        if (status != SFC_OK) {
            if (failed_index) *failed_index = i;
            return status;
        }
    }
    return sfc_fail(error, SFC_OK, "");
}
