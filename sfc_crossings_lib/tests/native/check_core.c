#include "sfc_crossings.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static void contracts(void) {
    for (unsigned kind = SFC_BMC; kind <= SFC_LINEAR; ++kind) {
        sfc_config small = {0};
        small.kind = (sfc_kind)kind;
        small.dimensions = 2;
        small.bits[0] = small.bits[1] = 3;
        small.sequence_length = 6;
        small.permutation[0] = kind == SFC_LINEAR ? 0 : 1;
        small.permutation[1] = 1 - small.permutation[0];
        for (unsigned i = 0; i < 6; ++i)
            small.sequence[i] = kind == SFC_LINEAR ? i / 3 : 1 - i % 2;
        sfc_context *curve = NULL;
        sfc_error issue;
        sfc_big crossings, intersections, expected;
        sfc_box query = {0};
        query.lower[0].value = query.lower[1].value = 2;
        query.upper[0].value = 4;
        query.upper[1].value = 5;
        assert(sfc_create(&small, &curve, &issue) == SFC_OK);
        assert(sfc_count(curve, &query, SFC_CROSSINGS, 0, &crossings, NULL, &issue) == SFC_OK);
        assert(sfc_count(curve, &query, SFC_BOUNDARY_INTERSECTIONS, 0,
                         &intersections, NULL, &issue) == SFC_OK);
        sfc_big_u64(&expected, 4);
        assert(sfc_big_compare(&crossings, &expected) == 0);
        sfc_big_u64(&expected, kind == SFC_LINEAR ? 10 : 6);
        assert(sfc_big_compare(&intersections, &expected) == 0);
        assert(sfc_count_many(curve, &query, 1, SFC_CROSSINGS, 0,
                             &crossings, NULL, &issue) == SFC_OK);
        sfc_big_u64(&expected, 4);
        assert(sfc_big_compare(&crossings, &expected) == 0);
        sfc_destroy(curve);
    }
    sfc_config config = {0};
    config.kind = SFC_HILBERT;
    config.dimensions = 6;
    for (unsigned i = 0; i < 6; ++i) {
        config.bits[i] = 64;
        config.permutation[i] = i;
    }
    sfc_context *context = NULL;
    sfc_error error;
    assert(sfc_create(&config, &context, &error) == SFC_OK);
    sfc_box box = {0};
    for (unsigned i = 0; i < 6; ++i) box.upper[i] = (sfc_bound){0, 1};
    sfc_big value, saved;
    sfc_stats stats;
    assert(sfc_count(context, &box, SFC_CROSSINGS, 0, &value, &stats, &error) == SFC_OK);
    assert(sfc_big_is_zero(&value));
    box.lower[5].value = 1;
    box.upper[5] = (sfc_bound){2, 0};
    assert(sfc_count(context, &box, SFC_CROSSINGS, 0, &value, &stats, &error) == SFC_OK);
    assert(value.limb[9] >= (1u << 30) && value.limb[9] < (1u << 31));
    for (unsigned i = 10; i < SFC_LIMBS; ++i) assert(value.limb[i] == 0);
    saved = value;
    box.lower[0] = (sfc_bound){1, 1};
    assert(sfc_count(context, &box, SFC_CROSSINGS, 0, &value, NULL, &error) == SFC_INVALID);
    assert(sfc_big_compare(&saved, &value) == 0);
    sfc_destroy(context);
    config.bits[0] = 65;
    assert(sfc_create(&config, &context, &error) == SFC_INVALID && context == NULL);
    assert(sfc_count_many(NULL, NULL, 0, SFC_CROSSINGS, 0, NULL, NULL, &error) == SFC_INVALID);

    sfc_big max, one, out;
    for (unsigned i = 0; i < SFC_LIMBS; ++i) max.limb[i] = UINT32_MAX;
    sfc_big_u64(&one, 1);
    out = one;
    assert(!sfc_big_add(&out, &max, &one) && sfc_big_compare(&out, &one) == 0);
    assert(!sfc_big_sub(&out, &one, &max) && sfc_big_compare(&out, &one) == 0);
    assert(!sfc_big_mul(&out, &max, &max) && sfc_big_compare(&out, &one) == 0);
    for (unsigned bit = 0; bit < SFC_LIMBS * 32; ++bit) {
        sfc_big power, reduced;
        sfc_big_zero(&power);
        power.limb[bit / 32] = 1u << (bit % 32);
        assert(sfc_big_sub(&reduced, &power, &one));
        assert(sfc_big_add(&reduced, &reduced, &one));
        assert(sfc_big_compare(&power, &reduced) == 0);
    }
}

static sfc_big hexadecimal(const char *text) {
    sfc_big result;
    sfc_big_zero(&result);
    size_t length = strlen(text);
    assert(length <= SFC_LIMBS * 8);
    for (size_t i = 0; i < length; ++i) {
        char value = text[length - 1 - i];
        unsigned digit = value >= '0' && value <= '9' ? (unsigned)(value - '0')
            : value >= 'a' && value <= 'f' ? (unsigned)(value - 'a' + 10) : 16;
        assert(digit < 16);
        result.limb[i / 8] |= digit << (4 * (i % 8));
    }
    return result;
}

int main(void) {
    contracts();
    char operation, left[105], right[105];
    while (scanf(" %c %104s %104s", &operation, left, right) == 3) {
        sfc_big a = hexadecimal(left), b = hexadecimal(right), out;
        int ok = 0;
        if (operation == '+') ok = sfc_big_add(&out, &a, &b);
        else if (operation == '-') ok = sfc_big_sub(&out, &a, &b);
        else if (operation == '*') ok = sfc_big_mul(&out, &a, &b);
        else assert(!"unknown operation");
        if (!ok) puts("overflow");
        else {
            for (unsigned i = SFC_LIMBS; i-- > 0;) printf("%08x", (unsigned)out.limb[i]);
            putchar('\n');
        }
    }
    return 0;
}
