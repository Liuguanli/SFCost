#include "wideint.h"

#include <string.h>

void sfc_big_zero(sfc_big *value) {
    memset(value, 0, sizeof(*value));
}

void sfc_big_u64(sfc_big *value, uint64_t input) {
    sfc_big_zero(value);
    value->limb[0] = (uint32_t)input;
    value->limb[1] = (uint32_t)(input >> 32);
}

int sfc_big_compare(const sfc_big *left, const sfc_big *right) {
    for (size_t i = SFC_LIMBS; i-- > 0;) {
        if (left->limb[i] != right->limb[i])
            return left->limb[i] > right->limb[i] ? 1 : -1;
    }
    return 0;
}

int sfc_big_add(sfc_big *out, const sfc_big *left, const sfc_big *right) {
    sfc_big result;
    uint64_t carry = 0;
    for (size_t i = 0; i < SFC_LIMBS; ++i) {
        uint64_t sum = (uint64_t)left->limb[i] + right->limb[i] + carry;
        result.limb[i] = (uint32_t)sum;
        carry = sum >> 32;
    }
    if (carry) return 0;
    *out = result;
    return 1;
}

int sfc_big_sub(sfc_big *out, const sfc_big *left, const sfc_big *right) {
    sfc_big result;
    uint64_t borrow = 0;
    if (sfc_big_compare(left, right) < 0) return 0;
    for (size_t i = 0; i < SFC_LIMBS; ++i) {
        uint64_t sub = (uint64_t)right->limb[i] + borrow;
        result.limb[i] = (uint32_t)((uint64_t)left->limb[i] - sub);
        borrow = (uint64_t)left->limb[i] < sub;
    }
    *out = result;
    return 1;
}

int sfc_big_mul(sfc_big *out, const sfc_big *left, const sfc_big *right) {
    sfc_big result;
    sfc_big_zero(&result);
    for (size_t i = 0; i < SFC_LIMBS; ++i) {
        uint64_t carry = 0;
        for (size_t j = 0; j < SFC_LIMBS; ++j) {
            if (i + j >= SFC_LIMBS) {
                if (carry || (left->limb[i] && right->limb[j])) return 0;
                continue;
            }
            uint64_t product = (uint64_t)left->limb[i] * right->limb[j]
                + result.limb[i + j] + carry;
            result.limb[i + j] = (uint32_t)product;
            carry = product >> 32;
        }
        if (carry) return 0;
    }
    *out = result;
    return 1;
}

int sfc_big_is_zero(const sfc_big *value) {
    for (size_t i = 0; i < SFC_LIMBS; ++i)
        if (value->limb[i]) return 0;
    return 1;
}
