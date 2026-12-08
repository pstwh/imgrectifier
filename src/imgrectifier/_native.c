#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__GLIBC__)
#define HOT __attribute__((target_clones("arch=x86-64-v3", "default")))
#else
#define HOT
#endif

static inline Py_ssize_t reflect101(Py_ssize_t index, Py_ssize_t length) {
    if (length == 1) {
        return 0;
    }
    Py_ssize_t period = 2 * (length - 1);
    index %= period;
    if (index < 0) {
        index += period;
    }
    return index >= length ? period - index : index;
}

static int read_coefficients(PyObject *sequence, double *values, Py_ssize_t count) {
    PyObject *fast = PySequence_Fast(sequence, "coefficients must be a sequence");
    if (fast == NULL) {
        return -1;
    }
    if (PySequence_Fast_GET_SIZE(fast) != count) {
        Py_DECREF(fast);
        PyErr_SetString(PyExc_ValueError, "wrong number of coefficients");
        return -1;
    }
    for (Py_ssize_t i = 0; i < count; i++) {
        values[i] = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(fast, i));
    }
    Py_DECREF(fast);
    return PyErr_Occurred() ? -1 : 0;
}

#define COLUMN_BLOCK 64

typedef struct {
    double b[4], c[4], a[4];
    double scale;
} IirCoefficients;

HOT static void iir_block(const float *source, Py_ssize_t source_stride, const Py_ssize_t *lookup, Py_ssize_t length,
                          Py_ssize_t pad, Py_ssize_t width, const IirCoefficients *coefficients, double *causal_lines,
                          float *target, Py_ssize_t target_stride) {
    const double *b = coefficients->b, *c = coefficients->c, *a = coefficients->a;
    double scale = coefficients->scale;
    Py_ssize_t total = length + 2 * pad;
    double x[4][COLUMN_BLOCK], y[4][COLUMN_BLOCK];
    memset(x, 0, sizeof(x));
    memset(y, 0, sizeof(y));
    for (Py_ssize_t i = 0; i < total; i++) {
        const float *line = source + lookup[i] * source_stride;
        int keep = i >= pad && i < pad + length;
        double *store = causal_lines + (i - pad) * COLUMN_BLOCK;
        for (Py_ssize_t k = 0; k < width; k++) {
            x[3][k] = x[2][k];
            x[2][k] = x[1][k];
            x[1][k] = x[0][k];
            x[0][k] = line[k];
            double value = b[0] * x[0][k] + b[1] * x[1][k] + b[2] * x[2][k] + b[3] * x[3][k]
                         - a[0] * y[0][k] - a[1] * y[1][k] - a[2] * y[2][k] - a[3] * y[3][k];
            y[3][k] = y[2][k];
            y[2][k] = y[1][k];
            y[1][k] = y[0][k];
            y[0][k] = value;
            if (keep) {
                store[k] = value;
            }
        }
    }
    memset(x, 0, sizeof(x));
    memset(y, 0, sizeof(y));
    for (Py_ssize_t i = total - 1; i >= 0; i--) {
        const float *line = source + lookup[i] * source_stride;
        int keep = i >= pad && i < pad + length;
        float *destination = target + (i - pad) * target_stride;
        const double *stored = causal_lines + (i - pad) * COLUMN_BLOCK;
        for (Py_ssize_t k = 0; k < width; k++) {
            double value = c[0] * x[0][k] + c[1] * x[1][k] + c[2] * x[2][k] + c[3] * x[3][k]
                         - a[0] * y[0][k] - a[1] * y[1][k] - a[2] * y[2][k] - a[3] * y[3][k];
            y[3][k] = y[2][k];
            y[2][k] = y[1][k];
            y[1][k] = y[0][k];
            y[0][k] = value;
            x[3][k] = x[2][k];
            x[2][k] = x[1][k];
            x[1][k] = x[0][k];
            x[0][k] = line[k];
            if (keep) {
                destination[k] = (float)(scale * (stored[k] + value));
            }
        }
    }
}

static int read_iir_arguments(PyObject *args, Py_buffer *source, Py_buffer *target, IirCoefficients *coefficients,
                              Py_ssize_t *pad, int *threads) {
    PyObject *source_object, *target_object, *causal_object, *anticausal_object, *denominator_object;
    if (!PyArg_ParseTuple(args, "OOOOOndi", &source_object, &target_object, &causal_object, &anticausal_object,
                          &denominator_object, pad, &coefficients->scale, threads)) {
        return -1;
    }
    if (read_coefficients(causal_object, coefficients->b, 4) || read_coefficients(anticausal_object, coefficients->c, 4) ||
        read_coefficients(denominator_object, coefficients->a, 4)) {
        return -1;
    }
    if (PyObject_GetBuffer(source_object, source, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
        return -1;
    }
    if (PyObject_GetBuffer(target_object, target, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(source);
        return -1;
    }
    if (source->ndim != 2 || target->ndim != 2 || source->itemsize != 4 || target->itemsize != 4 ||
        source->shape[0] != target->shape[0] || source->shape[1] != target->shape[1]) {
        PyBuffer_Release(source);
        PyBuffer_Release(target);
        PyErr_SetString(PyExc_ValueError, "expected two float32 C-contiguous arrays of the same 2D shape");
        return -1;
    }
    return 0;
}

static Py_ssize_t *reflect_lookup(Py_ssize_t length, Py_ssize_t pad) {
    Py_ssize_t *lookup = (Py_ssize_t *)malloc(sizeof(Py_ssize_t) * (length + 2 * pad));
    if (lookup != NULL) {
        for (Py_ssize_t i = 0; i < length + 2 * pad; i++) {
            lookup[i] = reflect101(i - pad, length);
        }
    }
    return lookup;
}

static PyObject *iir_rows(PyObject *self, PyObject *args) {
    Py_buffer source, target;
    IirCoefficients coefficients;
    Py_ssize_t pad;
    int threads;
    if (read_iir_arguments(args, &source, &target, &coefficients, &pad, &threads) < 0) {
        return NULL;
    }
    Py_ssize_t rows = source.shape[0], columns = source.shape[1];
    const float *input = (const float *)source.buf;
    float *output = (float *)target.buf;
    Py_ssize_t blocks = (rows + COLUMN_BLOCK - 1) / COLUMN_BLOCK;
    Py_ssize_t *lookup = reflect_lookup(columns, pad);
    int failed = lookup == NULL;
    Py_BEGIN_ALLOW_THREADS
    if (!failed) {
#ifdef _OPENMP
        if (threads > 0) {
            omp_set_num_threads(threads);
        }
#pragma omp parallel
#endif
        {
            double *causal_lines = (double *)malloc(sizeof(double) * columns * COLUMN_BLOCK);
            float *transposed = (float *)malloc(sizeof(float) * columns * COLUMN_BLOCK);
            float *filtered = (float *)malloc(sizeof(float) * columns * COLUMN_BLOCK);
            if (causal_lines == NULL || transposed == NULL || filtered == NULL) {
                failed = 1;
            } else {
#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
                for (Py_ssize_t block = 0; block < blocks; block++) {
                    Py_ssize_t first = block * COLUMN_BLOCK;
                    Py_ssize_t height = rows - first < COLUMN_BLOCK ? rows - first : COLUMN_BLOCK;
                    for (Py_ssize_t r = 0; r < height; r++) {
                        const float *row = input + (first + r) * columns;
                        for (Py_ssize_t j = 0; j < columns; j++) {
                            transposed[j * COLUMN_BLOCK + r] = row[j];
                        }
                    }
                    iir_block(transposed, COLUMN_BLOCK, lookup, columns, pad, height, &coefficients, causal_lines, filtered,
                              COLUMN_BLOCK);
                    for (Py_ssize_t r = 0; r < height; r++) {
                        float *row = output + (first + r) * columns;
                        for (Py_ssize_t j = 0; j < columns; j++) {
                            row[j] = filtered[j * COLUMN_BLOCK + r];
                        }
                    }
                }
            }
            free(causal_lines);
            free(transposed);
            free(filtered);
        }
    }
    Py_END_ALLOW_THREADS
    free(lookup);
    PyBuffer_Release(&source);
    PyBuffer_Release(&target);
    if (failed) {
        return PyErr_NoMemory();
    }
    Py_RETURN_NONE;
}

static PyObject *iir_columns(PyObject *self, PyObject *args) {
    Py_buffer source, target;
    IirCoefficients coefficients;
    Py_ssize_t pad;
    int threads;
    if (read_iir_arguments(args, &source, &target, &coefficients, &pad, &threads) < 0) {
        return NULL;
    }
    Py_ssize_t rows = source.shape[0], columns = source.shape[1];
    const float *input = (const float *)source.buf;
    float *output = (float *)target.buf;
    Py_ssize_t blocks = (columns + COLUMN_BLOCK - 1) / COLUMN_BLOCK;
    Py_ssize_t *lookup = reflect_lookup(rows, pad);
    int failed = lookup == NULL;
    Py_BEGIN_ALLOW_THREADS
    if (!failed) {
#ifdef _OPENMP
        if (threads > 0) {
            omp_set_num_threads(threads);
        }
#pragma omp parallel
#endif
        {
            double *causal_lines = (double *)malloc(sizeof(double) * rows * COLUMN_BLOCK);
            if (causal_lines == NULL) {
                failed = 1;
            } else {
#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
                for (Py_ssize_t block = 0; block < blocks; block++) {
                    Py_ssize_t first = block * COLUMN_BLOCK;
                    Py_ssize_t width = columns - first < COLUMN_BLOCK ? columns - first : COLUMN_BLOCK;
                    iir_block(input + first, columns, lookup, rows, pad, width, &coefficients, causal_lines, output + first,
                              columns);
                }
            }
            free(causal_lines);
        }
    }
    Py_END_ALLOW_THREADS
    free(lookup);
    PyBuffer_Release(&source);
    PyBuffer_Release(&target);
    if (failed) {
        return PyErr_NoMemory();
    }
    Py_RETURN_NONE;
}

#define SLOPE_CHUNK 4096

HOT static void slope_chunk(const float *jxx, const float *jyy, const float *jxy, const float *density, float *slope, float *weight,
                            Py_ssize_t start, Py_ssize_t stop, float min_coherence, float max_slope, float min_density) {
    for (Py_ssize_t i = start; i < stop; i++) {
        float xx = jxx[i], yy = jyy[i], xy = jxy[i];
        float trace = xx + yy;
        float difference = yy - xx;
        float denominator = trace * trace;
        if (denominator < 1e-12f) {
            denominator = 1e-12f;
        }
        float twice = 2.0f * xy;
        float coherence = (difference * difference + 4.0f * xy * xy) / denominator;
        double radius = sqrt((double)difference * (double)difference + (double)twice * (double)twice);
        float value;
        if (difference > 0.0f) {
            value = (float)(-(double)twice / ((double)difference + radius));
        } else if (twice != 0.0f) {
            value = (float)(((double)difference - radius) / (double)twice);
        } else {
            value = -tanf(0.5f * atan2f(twice, difference));
        }
        slope[i] = value;
        int confident = coherence > min_coherence && fabsf(value) < max_slope && density[i] > min_density && yy > xx;
        weight[i] = confident ? coherence : 0.0f;
    }
}

static PyObject *structure_slope(PyObject *self, PyObject *args) {
    PyObject *objects[6];
    double min_coherence, max_slope, min_density;
    int threads;
    if (!PyArg_ParseTuple(args, "OOOOOOdddi", &objects[0], &objects[1], &objects[2], &objects[3], &objects[4], &objects[5],
                          &min_coherence, &max_slope, &min_density, &threads)) {
        return NULL;
    }
    Py_buffer views[6];
    for (int index = 0; index < 6; index++) {
        int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (index >= 4 ? PyBUF_WRITABLE : 0);
        if (PyObject_GetBuffer(objects[index], &views[index], flags) < 0 || views[index].itemsize != 4 ||
            views[index].len != views[0].len) {
            if (!PyErr_Occurred()) {
                PyErr_SetString(PyExc_ValueError, "expected float32 arrays of equal size");
                PyBuffer_Release(&views[index]);
            }
            for (int release = 0; release < index; release++) {
                PyBuffer_Release(&views[release]);
            }
            return NULL;
        }
    }
    const float *jxx = views[0].buf, *jyy = views[1].buf, *jxy = views[2].buf, *density = views[3].buf;
    float *slope = views[4].buf, *weight = views[5].buf;
    Py_ssize_t count = views[0].len / 4;
    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
    if (threads > 0) {
        omp_set_num_threads(threads);
    }
#pragma omp parallel for schedule(static)
#endif
    for (Py_ssize_t start = 0; start < count; start += SLOPE_CHUNK) {
        Py_ssize_t stop = start + SLOPE_CHUNK < count ? start + SLOPE_CHUNK : count;
        slope_chunk(jxx, jyy, jxy, density, slope, weight, start, stop, (float)min_coherence, (float)max_slope, (float)min_density);
    }
    Py_END_ALLOW_THREADS
    for (int index = 0; index < 6; index++) {
        PyBuffer_Release(&views[index]);
    }
    Py_RETURN_NONE;
}

static int get_buffer(PyObject *object, Py_buffer *view, int writable, int ndim, Py_ssize_t itemsize) {
    int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0);
    if (PyObject_GetBuffer(object, view, flags) < 0) {
        return -1;
    }
    if (view->ndim != ndim || view->itemsize != itemsize) {
        PyBuffer_Release(view);
        PyErr_Format(PyExc_ValueError, "expected a C-contiguous array with %d dimensions and %zd-byte items", ndim, itemsize);
        return -1;
    }
    return 0;
}

static inline void align_tap(double position, Py_ssize_t size, Py_ssize_t *lower, Py_ssize_t *upper, double *fraction) {
    Py_ssize_t index = (Py_ssize_t)position;
    if (index < 0) {
        index = 0;
    }
    if (index > size - 1) {
        index = size - 1;
    }
    *lower = index;
    *upper = index < size - 1 ? index + 1 : index;
    *fraction = position - (double)index;
}

static inline float fetch(const void *image, int is_byte, Py_ssize_t offset) {
    return is_byte ? ((const unsigned char *)image)[offset] * (1.0f / 255.0f) : ((const float *)image)[offset];
}

typedef struct {
    Py_ssize_t *lower, *upper;
    double *fraction;
} Taps;

static int align_taps(Taps *taps, Py_ssize_t count, double scale, Py_ssize_t size, int round_scale_product) {
    taps->lower = (Py_ssize_t *)malloc(sizeof(Py_ssize_t) * (count > 0 ? count : 1));
    taps->upper = (Py_ssize_t *)malloc(sizeof(Py_ssize_t) * (count > 0 ? count : 1));
    taps->fraction = (double *)malloc(sizeof(double) * (count > 0 ? count : 1));
    if (taps->lower == NULL || taps->upper == NULL || taps->fraction == NULL) {
        return -1;
    }
    for (Py_ssize_t j = 0; j < count; j++) {
        double position = round_scale_product ? (double)(float)(scale * (double)j) : (double)((float)scale * (float)j);
        align_tap(position, size, &taps->lower[j], &taps->upper[j], &taps->fraction[j]);
    }
    return 0;
}

static void free_taps(Taps *taps) {
    free(taps->lower);
    free(taps->upper);
    free(taps->fraction);
}

typedef struct {
    const void *pixels;
    Py_ssize_t width, height, flow_w, out_w;
    const float *field_x, *field_y;
    Taps columns;
    float *rgb;
    unsigned char *luma, *mask;
} WarpJob;

static inline __attribute__((always_inline)) void warp_row_impl(const WarpJob *job, Py_ssize_t i, Py_ssize_t fy0, Py_ssize_t fy1,
                                                                double wy, const int is_byte, const int gray) {
    const Py_ssize_t width = job->width, height = job->height, flow_w = job->flow_w, out_w = job->out_w;
    const float *field_x = job->field_x, *field_y = job->field_y;
    const void *pixels = job->pixels;
    for (Py_ssize_t j = 0; j < out_w; j++) {
        Py_ssize_t fx0 = job->columns.lower[j], fx1 = job->columns.upper[j];
        double wx = job->columns.fraction[j];
        Py_ssize_t a = fy0 * flow_w + fx0, b = fy0 * flow_w + fx1, c = fy1 * flow_w + fx0, d = fy1 * flow_w + fx1;
        double u = (1 - wy) * ((1 - wx) * field_x[a] + wx * field_x[b]) + wy * ((1 - wx) * field_x[c] + wx * field_x[d]);
        double v = (1 - wy) * ((1 - wx) * field_y[a] + wx * field_y[b]) + wy * ((1 - wx) * field_y[c] + wx * field_y[d]);
        job->mask[i * out_w + j] = (u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0) ? 1 : 0;
        u = u < 0.0 ? 0.0 : (u > 1.0 ? 1.0 : u);
        v = v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
        double px = u * (double)(width - 1), py = v * (double)(height - 1);
        Py_ssize_t x0 = (Py_ssize_t)px, y0 = (Py_ssize_t)py;
        if (x0 > width - 1) x0 = width - 1;
        if (y0 > height - 1) y0 = height - 1;
        Py_ssize_t x1 = x0 < width - 1 ? x0 + 1 : x0, y1 = y0 < height - 1 ? y0 + 1 : y0;
        double tx = px - (double)x0, ty = py - (double)y0;
        float values[3];
        for (int k = 0; k < 3; k++) {
            double top = (1 - tx) * fetch(pixels, is_byte, (y0 * width + x0) * 3 + k) + tx * fetch(pixels, is_byte, (y0 * width + x1) * 3 + k);
            double bottom = (1 - tx) * fetch(pixels, is_byte, (y1 * width + x0) * 3 + k) + tx * fetch(pixels, is_byte, (y1 * width + x1) * 3 + k);
            values[k] = (float)((1 - ty) * top + ty * bottom);
        }
        if (gray) {
            int channel[3];
            for (int k = 0; k < 3; k++) {
                float value = values[k] < 0.0f ? 0.0f : (values[k] > 1.0f ? 1.0f : values[k]);
                channel[k] = (int)(value * 255.0f);
            }
            job->luma[i * out_w + j] = (unsigned char)((channel[0] * 9798 + channel[1] * 19235 + channel[2] * 3735 + 16384) >> 15);
        } else {
            float *target = job->rgb + (i * out_w + j) * 3;
            target[0] = values[0];
            target[1] = values[1];
            target[2] = values[2];
        }
    }
}

HOT static void warp_row(const WarpJob *job, Py_ssize_t i, Py_ssize_t fy0, Py_ssize_t fy1, double wy, int is_byte, int gray) {
    if (is_byte) {
        if (gray) {
            warp_row_impl(job, i, fy0, fy1, wy, 1, 1);
        } else {
            warp_row_impl(job, i, fy0, fy1, wy, 1, 0);
        }
    } else if (gray) {
        warp_row_impl(job, i, fy0, fy1, wy, 0, 1);
    } else {
        warp_row_impl(job, i, fy0, fy1, wy, 0, 0);
    }
}

static PyObject *warp(PyObject *self, PyObject *args) {
    PyObject *image_object, *flow_object, *output_object, *inside_object;
    int gray, threads;
    if (!PyArg_ParseTuple(args, "OOOOii", &image_object, &flow_object, &output_object, &inside_object, &gray, &threads)) {
        return NULL;
    }
    Py_buffer image, flow, output, inside;
    if (PyObject_GetBuffer(image_object, &image, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
        return NULL;
    }
    if (image.ndim != 3 || image.shape[2] != 3 || (image.itemsize != 1 && image.itemsize != 4)) {
        PyBuffer_Release(&image);
        PyErr_SetString(PyExc_ValueError, "image must be HxWx3 uint8 or float32");
        return NULL;
    }
    if (get_buffer(flow_object, &flow, 0, 3, 4) < 0) {
        PyBuffer_Release(&image);
        return NULL;
    }
    if (get_buffer(output_object, &output, 1, gray ? 2 : 3, gray ? 1 : 4) < 0) {
        PyBuffer_Release(&image);
        PyBuffer_Release(&flow);
        return NULL;
    }
    if (get_buffer(inside_object, &inside, 1, 2, 1) < 0) {
        PyBuffer_Release(&image);
        PyBuffer_Release(&flow);
        PyBuffer_Release(&output);
        return NULL;
    }
    Py_ssize_t flow_h = flow.shape[1], flow_w = flow.shape[2];
    Py_ssize_t out_h = output.shape[0], out_w = output.shape[1];
    const int is_byte = image.itemsize == 1;
    WarpJob job;
    job.pixels = image.buf;
    job.height = image.shape[0];
    job.width = image.shape[1];
    job.flow_w = flow_w;
    job.out_w = out_w;
    job.field_x = (const float *)flow.buf;
    job.field_y = job.field_x + flow_h * flow_w;
    job.rgb = (float *)output.buf;
    job.luma = (unsigned char *)output.buf;
    job.mask = (unsigned char *)inside.buf;
    double scale_y = out_h > 1 ? (double)(float)((double)(flow_h - 1) / (double)(out_h - 1)) : 0.0;
    double scale_x = out_w > 1 ? (double)(float)((double)(flow_w - 1) / (double)(out_w - 1)) : 0.0;
    int failed = align_taps(&job.columns, out_w, scale_x, flow_w, 1);
    if (!failed) {
        Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
        if (threads > 0) {
            omp_set_num_threads(threads);
        }
#pragma omp parallel for schedule(static)
#endif
        for (Py_ssize_t i = 0; i < out_h; i++) {
            Py_ssize_t fy0, fy1;
            double wy;
            align_tap((double)(float)(scale_y * (double)i), flow_h, &fy0, &fy1, &wy);
            warp_row(&job, i, fy0, fy1, wy, is_byte, gray);
        }
        Py_END_ALLOW_THREADS
    }
    free_taps(&job.columns);
    PyBuffer_Release(&image);
    PyBuffer_Release(&flow);
    PyBuffer_Release(&output);
    PyBuffer_Release(&inside);
    if (failed) {
        return PyErr_NoMemory();
    }
    Py_RETURN_NONE;
}

typedef struct {
    const void *pixels;
    Py_ssize_t width, out_h, out_w;
    Py_ssize_t *left, *right;
    double *wx;
    double mean[3], std[3];
    float *target;
} CropJob;

static inline __attribute__((always_inline)) void crop_row_impl(const CropJob *job, Py_ssize_t i, Py_ssize_t top, Py_ssize_t bottom,
                                                                double wy, const int is_byte) {
    const void *pixels = job->pixels;
    const Py_ssize_t width = job->width, out_h = job->out_h, out_w = job->out_w;
    for (Py_ssize_t j = 0; j < out_w; j++) {
        Py_ssize_t left = job->left[j], right = job->right[j];
        double wx = job->wx[j];
        for (int k = 0; k < 3; k++) {
            float upper = (float)((1 - wx) * fetch(pixels, is_byte, (top * width + left) * 3 + k) + wx * fetch(pixels, is_byte, (top * width + right) * 3 + k));
            float lower = (float)((1 - wx) * fetch(pixels, is_byte, (bottom * width + left) * 3 + k) + wx * fetch(pixels, is_byte, (bottom * width + right) * 3 + k));
            float value = (float)((1 - wy) * upper + wy * lower);
            job->target[(k * out_h + i) * out_w + j] = (float)((value - job->mean[k]) / job->std[k]);
        }
    }
}

HOT static void crop_row(const CropJob *job, Py_ssize_t i, Py_ssize_t top, Py_ssize_t bottom, double wy, int is_byte) {
    if (is_byte) {
        crop_row_impl(job, i, top, bottom, wy, 1);
    } else {
        crop_row_impl(job, i, top, bottom, wy, 0);
    }
}

static PyObject *crop_normalize(PyObject *self, PyObject *args) {
    PyObject *image_object, *output_object;
    Py_ssize_t x0, y0, x1, y1;
    double mean[3], std[3];
    int threads;
    if (!PyArg_ParseTuple(args, "OOnnnn(ddd)(ddd)i", &image_object, &output_object, &x0, &y0, &x1, &y1, &mean[0], &mean[1], &mean[2],
                          &std[0], &std[1], &std[2], &threads)) {
        return NULL;
    }
    Py_buffer image, output;
    if (PyObject_GetBuffer(image_object, &image, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
        return NULL;
    }
    if (image.ndim != 3 || image.shape[2] != 3 || (image.itemsize != 1 && image.itemsize != 4)) {
        PyBuffer_Release(&image);
        PyErr_SetString(PyExc_ValueError, "image must be HxWx3 uint8 or float32");
        return NULL;
    }
    if (get_buffer(output_object, &output, 1, 3, 4) < 0) {
        PyBuffer_Release(&image);
        return NULL;
    }
    Py_ssize_t height = image.shape[0], width = image.shape[1];
    Py_ssize_t out_h = output.shape[1], out_w = output.shape[2];
    Py_ssize_t region_h = y1 - y0 + 1, region_w = x1 - x0 + 1;
    const int is_byte = image.itemsize == 1;
    const void *pixels = image.buf;
    float *target = (float *)output.buf;
    float scale_y = out_h > 1 ? (float)((double)(region_h - 1) / (double)(out_h - 1)) : 0.0f;
    float scale_x = out_w > 1 ? (float)((double)(region_w - 1) / (double)(out_w - 1)) : 0.0f;
    CropJob job;
    job.pixels = pixels;
    job.width = width;
    job.out_h = out_h;
    job.out_w = out_w;
    job.target = target;
    for (int k = 0; k < 3; k++) {
        job.mean[k] = mean[k];
        job.std[k] = std[k];
    }
    job.left = (Py_ssize_t *)malloc(sizeof(Py_ssize_t) * (out_w > 0 ? out_w : 1));
    job.right = (Py_ssize_t *)malloc(sizeof(Py_ssize_t) * (out_w > 0 ? out_w : 1));
    job.wx = (double *)malloc(sizeof(double) * (out_w > 0 ? out_w : 1));
    if (job.left == NULL || job.right == NULL || job.wx == NULL) {
        free(job.left);
        free(job.right);
        free(job.wx);
        PyBuffer_Release(&image);
        PyBuffer_Release(&output);
        return PyErr_NoMemory();
    }
    for (Py_ssize_t j = 0; j < out_w; j++) {
        Py_ssize_t rx0, rx1;
        align_tap((double)(scale_x * (float)j), region_w, &rx0, &rx1, &job.wx[j]);
        Py_ssize_t left = x0 + rx0, right = x0 + rx1;
        job.left[j] = left < 0 ? 0 : (left > width - 1 ? width - 1 : left);
        job.right[j] = right < 0 ? 0 : (right > width - 1 ? width - 1 : right);
    }
    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
    if (threads > 0) {
        omp_set_num_threads(threads);
    }
#pragma omp parallel for schedule(static)
#endif
    for (Py_ssize_t i = 0; i < out_h; i++) {
        Py_ssize_t ry0, ry1;
        double wy;
        align_tap((double)(scale_y * (float)i), region_h, &ry0, &ry1, &wy);
        Py_ssize_t top = y0 + ry0, bottom = y0 + ry1;
        top = top < 0 ? 0 : (top > height - 1 ? height - 1 : top);
        bottom = bottom < 0 ? 0 : (bottom > height - 1 ? height - 1 : bottom);
        crop_row(&job, i, top, bottom, wy, is_byte);
    }
    Py_END_ALLOW_THREADS
    free(job.left);
    free(job.right);
    free(job.wx);
    PyBuffer_Release(&image);
    PyBuffer_Release(&output);
    Py_RETURN_NONE;
}

HOT static void align_row(const float *plane, Py_ssize_t in_w, Py_ssize_t y0, Py_ssize_t y1, double wy, Py_ssize_t out_w,
                          const Taps *columns, float *vertical, float *target) {
    for (Py_ssize_t x = 0; x < in_w; x++) {
        vertical[x] = (float)((1 - wy) * plane[y0 * in_w + x] + wy * plane[y1 * in_w + x]);
    }
    for (Py_ssize_t j = 0; j < out_w; j++) {
        double wx = columns->fraction[j];
        target[j] = (float)((1 - wx) * vertical[columns->lower[j]] + wx * vertical[columns->upper[j]]);
    }
}

static PyObject *resize_align(PyObject *self, PyObject *args) {
    PyObject *source_object, *target_object;
    int threads;
    if (!PyArg_ParseTuple(args, "OOi", &source_object, &target_object, &threads)) {
        return NULL;
    }
    Py_buffer source, target;
    if (get_buffer(source_object, &source, 0, 3, 4) < 0) {
        return NULL;
    }
    if (get_buffer(target_object, &target, 1, 3, 4) < 0) {
        PyBuffer_Release(&source);
        return NULL;
    }
    Py_ssize_t channels = source.shape[0], in_h = source.shape[1], in_w = source.shape[2];
    Py_ssize_t out_h = target.shape[1], out_w = target.shape[2];
    const float *input = (const float *)source.buf;
    float *output = (float *)target.buf;
    float scale_y = out_h > 1 ? (float)((double)(in_h - 1) / (double)(out_h - 1)) : 0.0f;
    float scale_x = out_w > 1 ? (float)((double)(in_w - 1) / (double)(out_w - 1)) : 0.0f;
    Taps columns;
    int failed = align_taps(&columns, out_w, scale_x, in_w, 0);
    if (!failed) {
        Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
        if (threads > 0) {
            omp_set_num_threads(threads);
        }
#pragma omp parallel
#endif
        {
            float *vertical = (float *)malloc(sizeof(float) * (in_w > 0 ? in_w : 1));
            if (vertical == NULL) {
                failed = 1;
            } else {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (Py_ssize_t i = 0; i < out_h; i++) {
                    Py_ssize_t y0, y1;
                    double wy;
                    align_tap((double)(scale_y * (float)i), in_h, &y0, &y1, &wy);
                    for (Py_ssize_t k = 0; k < channels; k++) {
                        align_row(input + k * in_h * in_w, in_w, y0, y1, wy, out_w, &columns, vertical,
                                  output + (k * out_h + i) * out_w);
                    }
                }
            }
            free(vertical);
        }
        Py_END_ALLOW_THREADS
    }
    free_taps(&columns);
    PyBuffer_Release(&source);
    PyBuffer_Release(&target);
    if (failed) {
        return PyErr_NoMemory();
    }
    Py_RETURN_NONE;
}

static inline void cubic_coefficients(double t, double *w) {
    const double a = -0.75;
    double x = t + 1.0;
    w[0] = ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
    w[1] = ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0;
    x = 1.0 - t;
    w[2] = ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    x = 2.0 - t;
    w[3] = ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
}

HOT static void cubic_horizontal(const float *plane, Py_ssize_t in_w, Py_ssize_t out_w, const Py_ssize_t *cols,
                                 const double *wx, double *row_values) {
    for (Py_ssize_t j = 0; j < out_w; j++) {
        const Py_ssize_t *c = cols + 4 * j;
        const double *w = wx + 4 * j;
        double row_value = 0.0;
        for (int n = 0; n < 4; n++) {
            row_value += w[n] * plane[c[n]];
        }
        row_values[j] = row_value;
    }
}

HOT static void cubic_vertical(const double *rows[4], const double *wy, Py_ssize_t out_w, float *target) {
    for (Py_ssize_t j = 0; j < out_w; j++) {
        double value = 0.0;
        for (int m = 0; m < 4; m++) {
            value += wy[m] * rows[m][j];
        }
        target[j] = (float)value;
    }
}

static PyObject *resize_cubic(PyObject *self, PyObject *args) {
    PyObject *source_object, *target_object;
    int threads;
    if (!PyArg_ParseTuple(args, "OOi", &source_object, &target_object, &threads)) {
        return NULL;
    }
    Py_buffer source, target;
    if (get_buffer(source_object, &source, 0, 3, 4) < 0) {
        return NULL;
    }
    if (get_buffer(target_object, &target, 1, 3, 4) < 0) {
        PyBuffer_Release(&source);
        return NULL;
    }
    Py_ssize_t channels = source.shape[0], in_h = source.shape[1], in_w = source.shape[2];
    Py_ssize_t out_h = target.shape[1], out_w = target.shape[2];
    const float *input = (const float *)source.buf;
    float *output = (float *)target.buf;
    float scale_y = out_h > 1 ? (float)((double)(in_h - 1) / (double)(out_h - 1)) : 0.0f;
    float scale_x = out_w > 1 ? (float)((double)(in_w - 1) / (double)(out_w - 1)) : 0.0f;
    Py_ssize_t *cols = (Py_ssize_t *)malloc(sizeof(Py_ssize_t) * 4 * (out_w > 0 ? out_w : 1));
    double *wx = (double *)malloc(sizeof(double) * 4 * (out_w > 0 ? out_w : 1));
    double *horizontal = (double *)malloc(sizeof(double) * channels * in_h * (out_w > 0 ? out_w : 1));
    if (cols == NULL || wx == NULL || horizontal == NULL) {
        free(cols);
        free(wx);
        free(horizontal);
        PyBuffer_Release(&source);
        PyBuffer_Release(&target);
        return PyErr_NoMemory();
    }
    for (Py_ssize_t j = 0; j < out_w; j++) {
        double position_x = (double)(scale_x * (float)j);
        Py_ssize_t base_x = (Py_ssize_t)floor(position_x);
        cubic_coefficients(position_x - (double)base_x, wx + 4 * j);
        for (int k = 0; k < 4; k++) {
            Py_ssize_t index = base_x - 1 + k;
            cols[4 * j + k] = index < 0 ? 0 : (index > in_w - 1 ? in_w - 1 : index);
        }
    }
    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
    if (threads > 0) {
        omp_set_num_threads(threads);
    }
#pragma omp parallel
#endif
    {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (Py_ssize_t line = 0; line < channels * in_h; line++) {
            cubic_horizontal(input + line * in_w, in_w, out_w, cols, wx, horizontal + line * out_w);
        }
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (Py_ssize_t i = 0; i < out_h; i++) {
            double position_y = (double)(scale_y * (float)i);
            Py_ssize_t base_y = (Py_ssize_t)floor(position_y);
            double wy[4];
            cubic_coefficients(position_y - (double)base_y, wy);
            Py_ssize_t rows[4];
            for (int k = 0; k < 4; k++) {
                Py_ssize_t index = base_y - 1 + k;
                rows[k] = index < 0 ? 0 : (index > in_h - 1 ? in_h - 1 : index);
            }
            for (Py_ssize_t c = 0; c < channels; c++) {
                const double *lines[4];
                for (int k = 0; k < 4; k++) {
                    lines[k] = horizontal + (c * in_h + rows[k]) * out_w;
                }
                cubic_vertical(lines, wy, out_w, output + (c * out_h + i) * out_w);
            }
        }
    }
    Py_END_ALLOW_THREADS
    free(cols);
    free(wx);
    free(horizontal);
    PyBuffer_Release(&source);
    PyBuffer_Release(&target);
    Py_RETURN_NONE;
}

static inline unsigned int float_key(float value) {
    unsigned int bits;
    memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

static inline float key_float(unsigned int key) {
    unsigned int bits = (key & 0x80000000u) ? (key & 0x7FFFFFFFu) : ~key;
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

#define RADIX_BUCKETS 65536
#define RADIX_VALUES_PER_WORKER 262144

static int select_ranks(const float *values, Py_ssize_t count, const Py_ssize_t *ranks, Py_ssize_t items, int threads,
                        float *selected) {
    int workers = 1;
#ifdef _OPENMP
    workers = threads > 0 ? threads : omp_get_max_threads();
#endif
    Py_ssize_t useful = count / RADIX_VALUES_PER_WORKER;
    if (useful < workers) {
        workers = useful > 1 ? (int)useful : 1;
    }
    Py_ssize_t *buckets = (Py_ssize_t *)malloc(sizeof(Py_ssize_t) * (items > 0 ? items : 1));
    Py_ssize_t *below = (Py_ssize_t *)malloc(sizeof(Py_ssize_t) * (items > 0 ? items : 1));
    Py_ssize_t *distinct = (Py_ssize_t *)malloc(sizeof(Py_ssize_t) * (items > 0 ? items : 1));
    Py_ssize_t *high = (Py_ssize_t *)calloc(RADIX_BUCKETS, sizeof(Py_ssize_t));
    Py_ssize_t *local = (Py_ssize_t *)calloc((size_t)workers * RADIX_BUCKETS, sizeof(Py_ssize_t));
    if (buckets == NULL || below == NULL || distinct == NULL || high == NULL || local == NULL) {
        free(buckets);
        free(below);
        free(distinct);
        free(high);
        free(local);
        return -1;
    }
#ifdef _OPENMP
#pragma omp parallel num_threads(workers)
#endif
    {
        int worker = 0;
#ifdef _OPENMP
        worker = omp_get_thread_num();
#endif
        Py_ssize_t *mine = local + (size_t)worker * RADIX_BUCKETS;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (Py_ssize_t i = 0; i < count; i++) {
            mine[float_key(values[i]) >> 16]++;
        }
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (Py_ssize_t b = 0; b < RADIX_BUCKETS; b++) {
            Py_ssize_t total = 0;
            for (int w = 0; w < workers; w++) {
                total += local[(size_t)w * RADIX_BUCKETS + b];
            }
            high[b] = total;
        }
    }
    Py_ssize_t groups = 0;
    for (Py_ssize_t index = 0; index < items; index++) {
        Py_ssize_t seen = 0, bucket = 0;
        for (Py_ssize_t b = 0; b < RADIX_BUCKETS; b++) {
            if (seen + high[b] > ranks[index]) {
                bucket = b;
                break;
            }
            seen += high[b];
        }
        buckets[index] = bucket;
        below[index] = seen;
        Py_ssize_t g = 0;
        while (g < groups && distinct[g] != bucket) {
            g++;
        }
        if (g == groups) {
            distinct[groups++] = bucket;
        }
    }
    free(local);
    local = (Py_ssize_t *)calloc((size_t)workers * groups * RADIX_BUCKETS, sizeof(Py_ssize_t));
    Py_ssize_t *low = (Py_ssize_t *)calloc((size_t)groups * RADIX_BUCKETS, sizeof(Py_ssize_t));
    if (local == NULL || low == NULL) {
        free(buckets);
        free(below);
        free(distinct);
        free(high);
        free(local);
        free(low);
        return -1;
    }
#ifdef _OPENMP
#pragma omp parallel num_threads(workers)
#endif
    {
        int worker = 0;
#ifdef _OPENMP
        worker = omp_get_thread_num();
#endif
        Py_ssize_t *mine = local + (size_t)worker * groups * RADIX_BUCKETS;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (Py_ssize_t i = 0; i < count; i++) {
            unsigned int key = float_key(values[i]);
            unsigned int top = key >> 16;
            for (Py_ssize_t g = 0; g < groups; g++) {
                if ((Py_ssize_t)top == distinct[g]) {
                    mine[g * RADIX_BUCKETS + (key & 0xFFFFu)]++;
                    break;
                }
            }
        }
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (Py_ssize_t slot = 0; slot < groups * RADIX_BUCKETS; slot++) {
            Py_ssize_t total = 0;
            for (int w = 0; w < workers; w++) {
                total += local[(size_t)w * groups * RADIX_BUCKETS + slot];
            }
            low[slot] = total;
        }
    }
    for (Py_ssize_t index = 0; index < items; index++) {
        Py_ssize_t g = 0;
        while (distinct[g] != buckets[index]) {
            g++;
        }
        const Py_ssize_t *histogram = low + g * RADIX_BUCKETS;
        Py_ssize_t seen = below[index];
        unsigned int fine = 0;
        for (unsigned int b = 0; b < RADIX_BUCKETS; b++) {
            if (seen + histogram[b] > ranks[index]) {
                fine = b;
                break;
            }
            seen += histogram[b];
        }
        selected[index] = key_float(((unsigned int)buckets[index] << 16) | fine);
    }
    free(buckets);
    free(below);
    free(distinct);
    free(high);
    free(local);
    free(low);
    return 0;
}

static PyObject *quantiles(PyObject *self, PyObject *args) {
    PyObject *values_object, *ranks_object;
    int threads;
    if (!PyArg_ParseTuple(args, "OOi", &values_object, &ranks_object, &threads)) {
        return NULL;
    }
    Py_buffer values;
    if (PyObject_GetBuffer(values_object, &values, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
        return NULL;
    }
    if (values.itemsize != 4) {
        PyBuffer_Release(&values);
        PyErr_SetString(PyExc_ValueError, "values must be float32");
        return NULL;
    }
    PyObject *fast = PySequence_Fast(ranks_object, "ranks must be a sequence");
    if (fast == NULL) {
        PyBuffer_Release(&values);
        return NULL;
    }
    Py_ssize_t count = values.len / 4, items = PySequence_Fast_GET_SIZE(fast);
    Py_ssize_t *ranks = (Py_ssize_t *)malloc(sizeof(Py_ssize_t) * (items > 0 ? items : 1));
    float *selected = (float *)malloc(sizeof(float) * (items > 0 ? items : 1));
    if (ranks == NULL || selected == NULL) {
        free(ranks);
        free(selected);
        Py_DECREF(fast);
        PyBuffer_Release(&values);
        return PyErr_NoMemory();
    }
    for (Py_ssize_t index = 0; index < items; index++) {
        ranks[index] = PyLong_AsSsize_t(PySequence_Fast_GET_ITEM(fast, index));
        if (ranks[index] < 0 || ranks[index] >= count) {
            free(ranks);
            free(selected);
            Py_DECREF(fast);
            PyBuffer_Release(&values);
            if (!PyErr_Occurred()) {
                PyErr_SetString(PyExc_IndexError, "rank out of range");
            }
            return NULL;
        }
    }
    int failed;
    Py_BEGIN_ALLOW_THREADS
    failed = select_ranks((const float *)values.buf, count, ranks, items, threads, selected);
    Py_END_ALLOW_THREADS
    PyObject *result = NULL;
    if (failed) {
        PyErr_NoMemory();
    } else {
        result = PyList_New(items);
        for (Py_ssize_t index = 0; index < items && result != NULL; index++) {
            PyList_SET_ITEM(result, index, PyFloat_FromDouble(selected[index]));
        }
    }
    free(ranks);
    free(selected);
    Py_DECREF(fast);
    PyBuffer_Release(&values);
    return result;
}

static PyObject *rotation_errors(PyObject *self, PyObject *args) {
    PyObject *flow_object, *reference_object;
    if (!PyArg_ParseTuple(args, "OO", &flow_object, &reference_object)) {
        return NULL;
    }
    Py_buffer flow, reference;
    if (get_buffer(flow_object, &flow, 0, 3, 4) < 0) {
        return NULL;
    }
    if (get_buffer(reference_object, &reference, 0, 3, 4) < 0) {
        PyBuffer_Release(&flow);
        return NULL;
    }
    Py_ssize_t channels = flow.shape[0], size = flow.shape[1];
    if (flow.shape[2] != size || reference.shape[1] != size || reference.shape[2] != size || reference.shape[0] != channels) {
        PyBuffer_Release(&flow);
        PyBuffer_Release(&reference);
        PyErr_SetString(PyExc_ValueError, "expected square fields of equal shape");
        return NULL;
    }
    const float *f = (const float *)flow.buf, *r = (const float *)reference.buf;
    double sums[4] = {0, 0, 0, 0};
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t c = 0; c < channels; c++) {
        const float *plane = f + c * size * size, *target = r + c * size * size;
        for (Py_ssize_t i = 0; i < size; i++) {
            for (Py_ssize_t j = 0; j < size; j++) {
                float value = target[i * size + j];
                sums[0] += fabsf(plane[i * size + j] - value);
                sums[1] += fabsf(plane[j * size + (size - 1 - i)] - value);
                sums[2] += fabsf(plane[(size - 1 - i) * size + (size - 1 - j)] - value);
                sums[3] += fabsf(plane[(size - 1 - j) * size + i] - value);
            }
        }
    }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&flow);
    PyBuffer_Release(&reference);
    double total = (double)(channels * size * size);
    return Py_BuildValue("(dddd)", sums[0] / total, sums[1] / total, sums[2] / total, sums[3] / total);
}

static PyMethodDef methods[] = {
    {"resize_align", resize_align, METH_VARARGS, NULL},
    {"resize_cubic", resize_cubic, METH_VARARGS, NULL},
    {"quantiles", quantiles, METH_VARARGS, NULL},
    {"rotation_errors", rotation_errors, METH_VARARGS, NULL},
    {"iir_rows", iir_rows, METH_VARARGS, NULL},
    {"iir_columns", iir_columns, METH_VARARGS, NULL},
    {"structure_slope", structure_slope, METH_VARARGS, NULL},
    {"warp", warp, METH_VARARGS, NULL},
    {"crop_normalize", crop_normalize, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_native", NULL, -1, methods};

PyMODINIT_FUNC PyInit__native(void) {
    return PyModule_Create(&module);
}
