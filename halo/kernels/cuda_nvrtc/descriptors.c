// Walk the optimizer state with the GIL held. No libtorch ABI or CUDA runtime linkage.
#include <Python.h>
#include <stdint.h>

typedef struct {
    void *p, *g, *m, *v;
    uint64_t n, start, hash;
    int group, flags;
} TensorDesc;
_Static_assert(sizeof(TensorDesc) == 64, "descriptor layout");

static int read_tensor(PyObject *tensor, PyObject *device, PyObject *bf, PyObject *fp,
                       void **ptr, uint64_t *size) {
    if (!tensor) return -1;
    PyObject *local = PyObject_GetAttrString(tensor, "_local_tensor");
    if (!local) {
        if (!PyErr_ExceptionMatches(PyExc_AttributeError)) return -1;
        PyErr_Clear();
        local = Py_NewRef(tensor);
    }
    PyObject *dev = PyObject_GetAttrString(local, "device");
    PyObject *dtype = PyObject_GetAttrString(local, "dtype");
    PyObject *contig = PyObject_CallMethod(local, "is_contiguous", NULL);
    PyObject *n = PyObject_CallMethod(local, "numel", NULL);
    PyObject *p = PyObject_CallMethod(local, "data_ptr", NULL);
    int kind = -1;
    if (dev && dtype && contig == Py_True && n && p && PyObject_RichCompareBool(dev, device, Py_EQ) == 1) {
        *ptr = PyLong_AsVoidPtr(p);
        *size = PyLong_AsUnsignedLongLong(n);
        if (*size <= (1ULL << 34) && !((uintptr_t)*ptr % 16) && (*ptr || !*size))
            kind = dtype == fp ? 1 : dtype == bf ? 0 : -1;
    }
    Py_XDECREF(dev);
    Py_XDECREF(dtype);
    Py_XDECREF(contig);
    Py_XDECREF(n);
    Py_XDECREF(p);
    Py_DECREF(local);
    return kind;
}

// A missing or nonuniform state goes through the existing initialization or resume path.
// Validate the entire table before advancing any step counter.
PyObject *describe(TensorDesc *table, int capacity, PyObject *groups, PyObject *device,
                  PyObject *bf, PyObject *fp, PyObject *state, PyObject *hashes, PyObject *expert_ids) {
    int adam = state != Py_None, count = 0;
    uint64_t tile = 0, step = 0;
    PyObject *params = PyList_New(0), *states = PyList_New(0), *grad = NULL, *next = NULL;
    if (!params || !states || !PyList_Check(groups)) goto fail;
    for (int j = 0; j < PyList_GET_SIZE(groups); j++) {
        PyObject *group = PyList_GET_ITEM(groups, j);
        if (adam && !PyDict_Check(group)) goto fail;
        PyObject *items = adam ? PyDict_GetItemString(group, "params") : group;
        PyObject *names = adam ? PyDict_GetItemString(group, "param_names") : NULL;
        if (!items || !PyList_Check(items) || (adam && (!names || PySequence_Size(names) != PyList_GET_SIZE(items))))
            goto fail;
        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(items); ++i) {
            PyObject *p = PyList_GET_ITEM(items, i);
            PyObject *s = NULL;
            if (adam) {
                s = PyDict_GetItemWithError(state, p);
                if (!s || !PyDict_Check(s)) goto fail;
                PyObject *previous = PyDict_GetItemString(s, "step");
                if (!previous || !PyLong_CheckExact(previous)) goto fail;
                uint64_t current = PyLong_AsUnsignedLongLong(previous) + 1;
                if (!current || (step && current != step) || PyList_Append(states, s)) goto fail;
                step = current;
                grad = PyObject_GetAttrString(p, "grad");
                if (!grad) goto fail;
                if (grad == Py_None) { Py_CLEAR(grad); continue; }
            } else grad = Py_NewRef(p);
            TensorDesc d = {.group = j, .start = tile};
            d.flags = read_tensor(grad, device, bf, fp, &d.g, &d.n);
            Py_CLEAR(grad);
            if (d.flags < 0 || count >= capacity) goto fail;
            if (!d.n) continue;
            if (adam) {
                uint64_t size = 0;
                int full = read_tensor(p, device, bf, fp, &d.p, &size);
                if (full < 0 || size != d.n ||
                    read_tensor(PyDict_GetItemString(s,"exp_avg"),device,bf,fp,&d.m,&size) != full || size != d.n ||
                    read_tensor(PyDict_GetItemString(s,"exp_avg_sq"),device,bf,fp,&d.v,&size) != full || size != d.n)
                    goto fail;
                PyObject *name = PySequence_GetItem(names, i);
                if (!name) goto fail;
                PyObject *hash = PyDict_GetItemWithError(hashes, name);
                Py_DECREF(name);
                if (!hash) goto fail;
                d.hash = PyLong_AsUnsignedLongLong(hash);
                PyObject *id = PyLong_FromVoidPtr(p);
                if (!id) goto fail;
                int expert = PySet_Contains(expert_ids, id);
                Py_DECREF(id);
                if (expert < 0 || PyList_Append(params, p)) goto fail;
                d.flags |= (full << 1) | (expert << 2);
            }
            table[count++] = d;
            tile += (d.n + 1023) / 1024;
        }
    }
    if (!count || PyErr_Occurred()) goto fail;
    table[count] = (TensorDesc){0};
    if (adam) {
        next = PyLong_FromUnsignedLongLong(step);
        if (!next) goto fail;
        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(states); ++i)
            if (PyDict_SetItemString(PyList_GET_ITEM(states,i), "step", next)) goto fail;
        Py_DECREF(next);
    }
    Py_DECREF(states);
    return Py_BuildValue("(iKKN)", count, (unsigned long long)tile, (unsigned long long)step, params);
fail:
    Py_XDECREF(params);
    Py_XDECREF(grad);
    Py_XDECREF(states);
    Py_XDECREF(next);
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}
