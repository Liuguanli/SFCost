#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "internal.h"

#include <string.h>

#define CAPSULE_NAME "sfc_crossings.Context"
#ifndef SFC_SOURCE_SHA256
#define SFC_SOURCE_SHA256 "unrecorded"
#endif

typedef struct {
    PyObject *state_limit;
    PyObject *full_boundary;
} module_state;

static module_state *state_of(PyObject *module) {
    return (module_state *)PyModule_GetState(module);
}

static PyObject *raise_native(PyObject *module, const sfc_error *error) {
    PyObject *type = PyExc_RuntimeError;
    switch (error->code) {
        case SFC_INVALID: type = PyExc_ValueError; break;
        case SFC_OVERFLOW: type = PyExc_OverflowError; break;
        case SFC_MEMORY: type = PyExc_MemoryError; break;
        case SFC_STATE_LIMIT: type = state_of(module)->state_limit; break;
        default: break;
    }
    PyErr_SetString(type, error->message);
    return NULL;
}

static PyObject *batch_error(Py_ssize_t index) {
    PyObject *type = NULL, *value = NULL, *traceback = NULL;
    PyErr_Fetch(&type, &value, &traceback);
    PyErr_NormalizeException(&type, &value, &traceback);
    PyObject *message = value ? PyObject_Str(value) : NULL;
    if (message) PyErr_Format(type, "query[%zd]: %U", index, message);
    else if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "batch query failed");
    Py_XDECREF(message);
    Py_XDECREF(type);
    Py_XDECREF(value);
    Py_XDECREF(traceback);
    return NULL;
}

static int unsigned_value(PyObject *object, unsigned limit, unsigned *out, const char *name) {
    if (!PyLong_CheckExact(object)) {
        PyErr_Format(PyExc_ValueError, "%s must be an integer", name);
        return 0;
    }
    unsigned long value = PyLong_AsUnsignedLong(object);
    if (PyErr_Occurred()) return 0;
    if (value > limit) {
        PyErr_Format(PyExc_ValueError, "%s is out of range", name);
        return 0;
    }
    *out = (unsigned)value;
    return 1;
}

static int parse_boundary(PyObject *module, PyObject *object, sfc_bound *out) {
    if (!PyLong_CheckExact(object)) {
        PyErr_SetString(PyExc_ValueError, "boundary coordinates must be integers (not bool or float)");
        return 0;
    }
    unsigned long long value = PyLong_AsUnsignedLongLong(object);
    if (!PyErr_Occurred()) {
        *out = (sfc_bound){(uint64_t)value, 0};
        return 1;
    }
    if (!PyErr_ExceptionMatches(PyExc_OverflowError)) return 0;
    PyErr_Clear();
    int equal = PyObject_RichCompareBool(object, state_of(module)->full_boundary, Py_EQ);
    if (equal < 0) return 0;
    if (!equal) {
        PyErr_SetString(PyExc_ValueError, "boundary coordinates must lie in [0, 2**64]");
        return 0;
    }
    *out = (sfc_bound){0, 1};
    return 1;
}

static int parse_bound(PyObject *module, PyObject *object, unsigned d, sfc_bound *out) {
    PyObject *sequence = PySequence_Fast(object, "a boundary must be a coordinate sequence");
    if (!sequence) return 0;
    if (PySequence_Fast_GET_SIZE(sequence) != (Py_ssize_t)d) {
        Py_DECREF(sequence);
        PyErr_Format(PyExc_ValueError, "boundary must have %u coordinates", d);
        return 0;
    }
    for (unsigned i = 0; i < d; ++i) {
        if (!parse_boundary(module, PySequence_Fast_GET_ITEM(sequence, i), &out[i])) {
            Py_DECREF(sequence);
            return 0;
        }
    }
    Py_DECREF(sequence);
    return 1;
}

static int parse_box(PyObject *module, const sfc_context *context,
                     PyObject *lower, PyObject *upper, sfc_box *box) {
    return parse_bound(module, lower, context->config.dimensions, box->lower)
        && parse_bound(module, upper, context->config.dimensions, box->upper);
}

static int parse_limit(PyObject *object, size_t *out) {
    *out = 0;
    if (object == Py_None) return 1;
    if (!PyLong_CheckExact(object)) {
        PyErr_SetString(PyExc_ValueError, "max_states must be a positive integer or None");
        return 0;
    }
    size_t value = PyLong_AsSize_t(object);
    if (PyErr_Occurred()) return 0;
    if (!value) {
        PyErr_SetString(PyExc_ValueError, "max_states must be a positive integer or None");
        return 0;
    }
    *out = value;
    return 1;
}

static int parse_metric(const char *name, sfc_metric *out) {
    if (!strcmp(name, "boundary_intersections") || !strcmp(name, "geometric"))
        *out = SFC_BOUNDARY_INTERSECTIONS;
    else if (!strcmp(name, "crossings") || !strcmp(name, "endpoint"))
        *out = SFC_CROSSINGS;
    else {
        PyErr_SetString(PyExc_ValueError, "metric must be crossings or boundary_intersections");
        return 0;
    }
    return 1;
}

static void capsule_destroy(PyObject *capsule) {
    sfc_context *context = PyCapsule_GetPointer(capsule, CAPSULE_NAME);
    if (context) sfc_destroy(context);
    else PyErr_WriteUnraisable(capsule);
}

static PyObject *create(PyObject *module, PyObject *args) {
    const char *kind;
    PyObject *bits_object, *sequence_object, *order_object, *flips_object;
    if (!PyArg_ParseTuple(args, "sOOOO:create", &kind, &bits_object, &sequence_object,
                          &order_object, &flips_object)) return NULL;
    sfc_config config = {0};
    if (!strcmp(kind, "bmc")) config.kind = SFC_BMC;
    else if (!strcmp(kind, "zc")) config.kind = SFC_Z_ORDER;
    else if (!strcmp(kind, "linear")) config.kind = SFC_LINEAR;
    else if (!strcmp(kind, "hilbert")) config.kind = SFC_HILBERT;
    else {
        PyErr_SetString(PyExc_ValueError, "unknown curve kind");
        return NULL;
    }
    PyObject *bits = PySequence_Fast(bits_object, "bits must be a sequence");
    if (!bits) return NULL;
    PyObject *sequence = PySequence_Fast(sequence_object, "sequence must contain dimension IDs");
    PyObject *order = NULL;
    if (!sequence) goto failure;
    order = PySequence_Fast(order_object, "axis order must be a sequence");
    if (!order) goto failure;
    Py_ssize_t d = PySequence_Fast_GET_SIZE(bits), length = PySequence_Fast_GET_SIZE(sequence);
    if (d < 2 || d > SFC_MAX_DIMENSIONS || length > SFC_MAX_SEQUENCE
            || PySequence_Fast_GET_SIZE(order) != d) {
        PyErr_SetString(PyExc_ValueError, "invalid dimensions, sequence length, or axis order");
        goto failure;
    }
    config.dimensions = (unsigned)d;
    config.sequence_length = (unsigned)length;
    for (unsigned i = 0; i < (unsigned)d; ++i) {
        if (!unsigned_value(PySequence_Fast_GET_ITEM(bits, i), 64, &config.bits[i], "bits")
                || !unsigned_value(PySequence_Fast_GET_ITEM(order, i), (unsigned)d - 1,
                                   &config.permutation[i], "axis")) goto failure;
    }
    for (unsigned i = 0; i < (unsigned)length; ++i)
        if (!unsigned_value(PySequence_Fast_GET_ITEM(sequence, i), (unsigned)d - 1,
                            &config.sequence[i], "sequence axis")) goto failure;
    if (!unsigned_value(flips_object, (1u << d) - 1, &config.flips, "flips")) goto failure;
    sfc_context *context;
    sfc_error error;
    sfc_status status = sfc_create(&config, &context, &error);
    Py_DECREF(bits);
    Py_DECREF(sequence);
    Py_DECREF(order);
    if (status != SFC_OK) return raise_native(module, &error);
    PyObject *capsule = PyCapsule_New(context, CAPSULE_NAME, capsule_destroy);
    if (!capsule) sfc_destroy(context);
    return capsule;
failure:
    Py_DECREF(bits);
    Py_XDECREF(sequence);
    Py_XDECREF(order);
    return NULL;
}

static PyObject *integer_result(const sfc_big *value) {
    unsigned char bytes[SFC_LIMBS * 4];
    for (unsigned i = 0; i < SFC_LIMBS; ++i)
        for (unsigned j = 0; j < 4; ++j) bytes[4 * i + j] = (unsigned char)(value->limb[i] >> (8 * j));
    return PyObject_CallMethod((PyObject *)&PyLong_Type, "from_bytes", "y#s",
                               bytes, (Py_ssize_t)sizeof(bytes), "little");
}

static PyObject *stats_result(const sfc_stats *stats) {
    PyObject *levels = PyList_New((Py_ssize_t)stats->levels);
    if (!levels) return NULL;
    for (uint64_t i = 0; i < stats->levels; ++i) {
        PyObject *value = PyLong_FromUnsignedLongLong(stats->level_states[i]);
        if (!value) { Py_DECREF(levels); return NULL; }
        PyList_SET_ITEM(levels, (Py_ssize_t)i, value);
    }
    return Py_BuildValue("{sK,sK,sK,sK,sK,sK,sN}",
        "levels", (unsigned long long)stats->levels,
        "states", (unsigned long long)stats->states,
        "child_transitions", (unsigned long long)stats->child_transitions,
        "merged_children", (unsigned long long)stats->merged_children,
        "peak_states", (unsigned long long)stats->peak_states,
        "families", (unsigned long long)stats->families, "level_states", levels);
}

static PyObject *count(PyObject *module, PyObject *args) {
    PyObject *capsule, *lower, *upper, *limit_object;
    const char *metric_name;
    if (!PyArg_ParseTuple(args, "OOOsO:count", &capsule, &lower, &upper, &metric_name,
                          &limit_object)) return NULL;
    sfc_context *context = PyCapsule_GetPointer(capsule, CAPSULE_NAME);
    if (!context) return NULL;
    sfc_box box;
    size_t limit;
    sfc_metric metric;
    if (!parse_box(module, context, lower, upper, &box)
            || !parse_limit(limit_object, &limit) || !parse_metric(metric_name, &metric)) return NULL;
    sfc_big result;
    sfc_error error;
    sfc_stats stats;
    sfc_status status;
    Py_BEGIN_ALLOW_THREADS
    status = sfc_count(context, &box, metric, limit, &result, &stats, &error);
    Py_END_ALLOW_THREADS
    if (PyErr_CheckSignals() < 0) return NULL;
    if (status != SFC_OK) return raise_native(module, &error);
    PyObject *value = integer_result(&result);
    if (!value) return NULL;
    PyObject *measured = stats_result(&stats);
    if (!measured) { Py_DECREF(value); return NULL; }
    return Py_BuildValue("(NN)", value, measured);
}

static PyObject *count_many(PyObject *module, PyObject *args) {
    PyObject *capsule, *queries_object, *limit_object;
    const char *metric_name;
    if (!PyArg_ParseTuple(args, "OOsO:count_many", &capsule, &queries_object,
                          &metric_name, &limit_object)) return NULL;
    sfc_context *context = PyCapsule_GetPointer(capsule, CAPSULE_NAME);
    if (!context) return NULL;
    size_t limit;
    sfc_metric metric;
    if (!parse_limit(limit_object, &limit) || !parse_metric(metric_name, &metric)) return NULL;
    PyObject *queries = PySequence_Fast(queries_object, "queries must be a sequence of (lower, upper)");
    if (!queries) return NULL;
    Py_ssize_t length = PySequence_Fast_GET_SIZE(queries);
    sfc_box *boxes = NULL;
    sfc_big *results = NULL;
    PyObject *output = NULL;
    if ((size_t)length > SIZE_MAX / sizeof(sfc_box) || (size_t)length > SIZE_MAX / sizeof(sfc_big)) {
        PyErr_NoMemory();
        goto done;
    }
    if (length) {
        boxes = PyMem_Malloc((size_t)length * sizeof(sfc_box));
        results = PyMem_Malloc((size_t)length * sizeof(sfc_big));
        if (!boxes || !results) { PyErr_NoMemory(); goto done; }
    }
    for (Py_ssize_t i = 0; i < length; ++i) {
        PyObject *query = PySequence_Fast(PySequence_Fast_GET_ITEM(queries, i), "expected (lower, upper)");
        if (!query) { batch_error(i); goto done; }
        int valid = PySequence_Fast_GET_SIZE(query) == 2;
        if (!valid) PyErr_SetString(PyExc_ValueError, "expected exactly (lower, upper)");
        else valid = parse_box(module, context, PySequence_Fast_GET_ITEM(query, 0),
                               PySequence_Fast_GET_ITEM(query, 1), &boxes[i]);
        Py_DECREF(query);
        if (!valid) { batch_error(i); goto done; }
    }
    sfc_error error;
    sfc_status status;
    size_t failed = 0;
    Py_BEGIN_ALLOW_THREADS
    status = sfc_count_many(context, boxes, (size_t)length, metric, limit, results, &failed, &error);
    Py_END_ALLOW_THREADS
    if (PyErr_CheckSignals() < 0) goto done;
    if (status != SFC_OK) {
        raise_native(module, &error);
        batch_error((Py_ssize_t)failed);
        goto done;
    }
    output = PyList_New(length);
    if (!output) goto done;
    for (Py_ssize_t i = 0; i < length; ++i) {
        PyObject *value = integer_result(&results[i]);
        if (!value) { Py_CLEAR(output); goto done; }
        PyList_SET_ITEM(output, i, value);
    }
done:
    PyMem_Free(boxes);
    PyMem_Free(results);
    Py_DECREF(queries);
    return output;
}

static PyObject *build_info(PyObject *module, PyObject *unused) {
    (void)module;
    (void)unused;
    return Py_BuildValue("{ss,ss,si,si,ss,ss}", "source_sha256", SFC_SOURCE_SHA256,
                         "compiler", __VERSION__, "api_version", SFC_API_VERSION,
                         "count_capacity_bits", SFC_LIMBS * 32, "core", "C11",
                         "crossing_semantics", SFC_CROSSING_SEMANTICS);
}

static PyMethodDef methods[] = {
    {"create", create, METH_VARARGS, "Create an immutable native curve context."},
    {"count", count, METH_VARARGS, "Count a box in C, returning an exact int and work statistics."},
    {"count_many", count_many, METH_VARARGS, "Count a batch in C; failures identify the query."},
    {"build_info", build_info, METH_NOARGS, "Identify the compiled native sources and compiler."},
    {NULL, NULL, 0, NULL}
};

static int module_traverse(PyObject *module, visitproc visit, void *arg) {
    module_state *state = state_of(module);
    Py_VISIT(state->state_limit);
    Py_VISIT(state->full_boundary);
    return 0;
}

static int module_clear(PyObject *module) {
    module_state *state = state_of(module);
    Py_CLEAR(state->state_limit);
    Py_CLEAR(state->full_boundary);
    return 0;
}

static void module_free(void *module) {
    module_clear((PyObject *)module);
}

static struct PyModuleDef definition = {
    PyModuleDef_HEAD_INIT, "_native", "Standalone C SFC counting kernels.",
    sizeof(module_state), methods, NULL, module_traverse, module_clear, module_free
};

PyMODINIT_FUNC PyInit__native(void) {
    PyObject *module = PyModule_Create(&definition);
    if (!module) return NULL;
    module_state *state = state_of(module);
    state->state_limit = PyErr_NewException("sfc_crossings.StateLimitExceeded", PyExc_RuntimeError, NULL);
    state->full_boundary = PyLong_FromString("18446744073709551616", NULL, 10);
    if (!state->state_limit || !state->full_boundary) { Py_DECREF(module); return NULL; }
    Py_INCREF(state->state_limit);
    if (PyModule_AddObject(module, "StateLimitExceeded", state->state_limit) < 0) {
        Py_DECREF(state->state_limit);
        Py_DECREF(module);
        return NULL;
    }
    return module;
}
