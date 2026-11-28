#ifndef SFC_CROSSINGS_H
#define SFC_CROSSINGS_H

#include "wideint.h"

#define SFC_MAX_DIMENSIONS 6
#define SFC_MAX_PRECISION 64
#define SFC_MAX_SEQUENCE 384
#define SFC_API_VERSION 2
#define SFC_CROSSING_SEMANTICS "endpoint-membership-v1"

typedef enum {
    SFC_OK = 0,
    SFC_INVALID,
    SFC_OVERFLOW,
    SFC_MEMORY,
    SFC_STATE_LIMIT
} sfc_status;

typedef enum { SFC_BMC, SFC_Z_ORDER, SFC_LINEAR, SFC_HILBERT } sfc_kind;
typedef enum {
    SFC_BOUNDARY_INTERSECTIONS = 0,
    SFC_CROSSINGS = 1,
    SFC_GEOMETRIC = SFC_BOUNDARY_INTERSECTIONS,
    SFC_ENDPOINT = SFC_CROSSINGS
} sfc_metric;

/* top=1, value=0 represents the literal boundary 2**64. */
typedef struct {
    uint64_t value;
    unsigned top;
} sfc_bound;

typedef struct {
    unsigned dimensions;
    unsigned bits[SFC_MAX_DIMENSIONS];
    sfc_kind kind;
    unsigned sequence_length;
    unsigned sequence[SFC_MAX_SEQUENCE];
    unsigned permutation[SFC_MAX_DIMENSIONS];
    unsigned flips;
} sfc_config;

typedef struct {
    sfc_bound lower[SFC_MAX_DIMENSIONS];
    sfc_bound upper[SFC_MAX_DIMENSIONS];
} sfc_box;

typedef struct {
    sfc_status code;
    char message[256];
} sfc_error;

typedef struct {
    uint64_t levels, states, child_transitions, merged_children, peak_states;
    uint64_t families;
    uint64_t level_states[SFC_MAX_PRECISION];
} sfc_stats;

typedef struct sfc_context sfc_context;

sfc_status sfc_create(const sfc_config *config, sfc_context **out, sfc_error *error);
void sfc_destroy(sfc_context *context);

/* SFC_CROSSINGS counts endpoint membership changes; outside-through-outside is 0.
 * SFC_BOUNDARY_INTERSECTIONS is a separate geometric diagnostic.
 * max_states=0 means no caller-imposed state cap. Contexts are immutable. */
sfc_status sfc_count(
    const sfc_context *context, const sfc_box *box, sfc_metric metric,
    size_t max_states, sfc_big *out, sfc_stats *stats, sfc_error *error
);
sfc_status sfc_count_many(
    const sfc_context *context, const sfc_box *boxes, size_t length,
    sfc_metric metric, size_t max_states, sfc_big *out,
    size_t *failed_index, sfc_error *error
);

#endif
