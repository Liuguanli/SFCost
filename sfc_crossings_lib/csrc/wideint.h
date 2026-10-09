#ifndef SFC_WIDEINT_H
#define SFC_WIDEINT_H

#include <stdint.h>
#include <stddef.h>

#define SFC_LIMBS 13

typedef struct {
    uint32_t limb[SFC_LIMBS];
} sfc_big;

void sfc_big_zero(sfc_big *value);
void sfc_big_u64(sfc_big *value, uint64_t input);
int sfc_big_compare(const sfc_big *left, const sfc_big *right);
int sfc_big_add(sfc_big *out, const sfc_big *left, const sfc_big *right);
int sfc_big_sub(sfc_big *out, const sfc_big *left, const sfc_big *right);
int sfc_big_mul(sfc_big *out, const sfc_big *left, const sfc_big *right);
int sfc_big_is_zero(const sfc_big *value);

#endif
