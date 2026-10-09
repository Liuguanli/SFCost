#ifndef SFC_INTERNAL_H
#define SFC_INTERNAL_H

#include "sfc_crossings.h"

#ifndef __SIZEOF_INT128__
#error "sfc-crossings requires a compiler with 128-bit integer support"
#endif

typedef unsigned __int128 sfc_coord;

typedef struct {
    sfc_coord low[SFC_MAX_DIMENSIONS], high[SFC_MAX_DIMENSIONS];
} sfc_query;

struct sfc_context {
    sfc_config config;
    unsigned child_permutation[64][SFC_MAX_DIMENSIONS];
    unsigned child_flips[64];
};

sfc_status sfc_fail(sfc_error *error, sfc_status code, const char *message);
void sfc_big_coord(sfc_big *out, sfc_coord value);
int sfc_big_mul_coord(sfc_big *out, const sfc_big *value, sfc_coord factor);
int sfc_inside(const sfc_query *query, const sfc_coord *point, unsigned d);
sfc_status sfc_validate_box(
    const sfc_context *context, const sfc_box *box, sfc_query *out, sfc_error *error
);
sfc_status sfc_bmc_count(
    const sfc_context *context, const sfc_query *query, sfc_metric metric,
    sfc_big *out, sfc_stats *stats, sfc_error *error
);
sfc_status sfc_linear_2d(
    const sfc_context *context, const sfc_query *query, sfc_metric metric,
    sfc_big *out, sfc_error *error
);
sfc_status sfc_hilbert_2d(
    unsigned bits, const sfc_query *query, sfc_big *out,
    sfc_stats *stats, sfc_error *error
);
sfc_status sfc_hilbert_nd(
    const sfc_context *context, const sfc_query *query, size_t max_states,
    sfc_big *out, sfc_stats *stats, sfc_error *error
);
void sfc_hilbert_rules(sfc_context *context);

#endif
