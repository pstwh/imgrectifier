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

HOT static void banded_cholesky_rank1(double *ab, Py_ssize_t stride, Py_ssize_t j, Py_ssize_t m) {
    const double *col = ab + j * stride;
    for (Py_ssize_t k = 1; k <= m; k++) {
        double ljk = col[k];
        if (ljk == 0.0) {
            continue;
        }
        double *dst = ab + (j + k) * stride;
        const double *src = col + k;
        Py_ssize_t len = m - k + 1;
        for (Py_ssize_t p = 0; p < len; p++) {
            dst[p] -= ljk * src[p];
        }
    }
}

HOT static int solve_banded_spd_impl(double *ab, double *b, Py_ssize_t n, Py_ssize_t stride) {
    Py_ssize_t bw = stride - 1;
    for (Py_ssize_t j = 0; j < n; j++) {
        double *col = ab + j * stride;
        double diag = col[0];
        if (diag <= 1e-15) {
            diag = 1e-15;
        }
        double ljj = sqrt(diag);
        col[0] = ljj;
        double inv = 1.0 / ljj;
        Py_ssize_t m = n - 1 - j;
        if (m > bw) {
            m = bw;
        }
        for (Py_ssize_t k = 1; k <= m; k++) {
            col[k] *= inv;
        }
        if (m > 0) {
            banded_cholesky_rank1(ab, stride, j, m);
        }
    }
    for (Py_ssize_t j = 0; j < n; j++) {
        const double *col = ab + j * stride;
        double yj = b[j] / col[0];
        b[j] = yj;
        Py_ssize_t m = n - 1 - j;
        if (m > bw) {
            m = bw;
        }
        for (Py_ssize_t k = 1; k <= m; k++) {
            b[j + k] -= col[k] * yj;
        }
    }
    for (Py_ssize_t j = n - 1; j >= 0; j--) {
        const double *col = ab + j * stride;
        double sum = b[j];
        Py_ssize_t m = n - 1 - j;
        if (m > bw) {
            m = bw;
        }
        for (Py_ssize_t k = 1; k <= m; k++) {
            sum -= col[k] * b[j + k];
        }
        b[j] = sum / col[0];
    }
    return 0;
}

static PyObject *accumulate_banded(PyObject *self, PyObject *args) {
    PyObject *band_obj, *rhs_obj, *cols_obj, *vals_obj, *beq_obj, *w_obj;
    if (!PyArg_ParseTuple(args, "OOOOOO", &band_obj, &rhs_obj, &cols_obj, &vals_obj, &beq_obj, &w_obj)) {
        return NULL;
    }
    Py_buffer band, rhs, cols, vals, beq, w;
    if (get_buffer(band_obj, &band, 1, 2, 8) < 0) return NULL;
    if (get_buffer(rhs_obj, &rhs, 1, 1, 8) < 0) { PyBuffer_Release(&band); return NULL; }
    if (get_buffer(cols_obj, &cols, 0, 2, 4) < 0) { PyBuffer_Release(&band); PyBuffer_Release(&rhs); return NULL; }
    if (get_buffer(vals_obj, &vals, 0, 2, 8) < 0) { PyBuffer_Release(&band); PyBuffer_Release(&rhs); PyBuffer_Release(&cols); return NULL; }
    if (get_buffer(beq_obj, &beq, 0, 1, 8) < 0) { PyBuffer_Release(&band); PyBuffer_Release(&rhs); PyBuffer_Release(&cols); PyBuffer_Release(&vals); return NULL; }
    if (get_buffer(w_obj, &w, 0, 1, 8) < 0) { PyBuffer_Release(&band); PyBuffer_Release(&rhs); PyBuffer_Release(&cols); PyBuffer_Release(&vals); PyBuffer_Release(&beq); return NULL; }

    Py_ssize_t n = band.shape[0], stride = band.shape[1];
    Py_ssize_t m = cols.shape[0], k = cols.shape[1];
    int bad = (rhs.shape[0] != n || vals.shape[0] != m || vals.shape[1] != k || beq.shape[0] != m || w.shape[0] != m);
    if (!bad) {
        double *ab = (double *)band.buf;
        double *rb = (double *)rhs.buf;
        const int *ci = (const int *)cols.buf;
        const double *vd = (const double *)vals.buf;
        const double *bd = (const double *)beq.buf;
        const double *wd = (const double *)w.buf;
        Py_BEGIN_ALLOW_THREADS
        for (Py_ssize_t e = 0; e < m && !bad; e++) {
            double we = wd[e];
            double be = bd[e];
            const int *ce = ci + e * k;
            const double *ve = vd + e * k;
            for (Py_ssize_t a = 0; a < k; a++) {
                int ca = ce[a];
                if (ca < 0 || ca >= n) {
                    bad = 1;
                    break;
                }
                double wva = we * ve[a];
                rb[ca] += wva * be;
                for (Py_ssize_t b = a; b < k; b++) {
                    int cb = ce[b];
                    if (cb < 0 || cb >= n) {
                        bad = 1;
                        break;
                    }
                    int lo = ca < cb ? ca : cb;
                    int hi = ca < cb ? cb : ca;
                    int diff = hi - lo;
                    if (diff >= stride) {
                        bad = 2;
                        break;
                    }
                    double contrib = wva * ve[b];
                    if (a == b) {
                        ab[(Py_ssize_t)lo * stride] += contrib;
                    } else if (diff == 0) {
                        ab[(Py_ssize_t)lo * stride] += 2.0 * contrib;
                    } else {
                        ab[(Py_ssize_t)lo * stride + diff] += contrib;
                    }
                }
            }
        }
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&band);
    PyBuffer_Release(&rhs);
    PyBuffer_Release(&cols);
    PyBuffer_Release(&vals);
    PyBuffer_Release(&beq);
    PyBuffer_Release(&w);
    if (bad) {
        PyErr_SetString(PyExc_ValueError, bad == 2 ? "equation exceeds banded matrix bandwidth" : "invalid shape or index for accumulate_banded");
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *solve_banded_spd(PyObject *self, PyObject *args) {
    PyObject *band_obj, *rhs_obj;
    if (!PyArg_ParseTuple(args, "OO", &band_obj, &rhs_obj)) {
        return NULL;
    }
    Py_buffer band, rhs;
    if (get_buffer(band_obj, &band, 1, 2, 8) < 0) return NULL;
    if (get_buffer(rhs_obj, &rhs, 1, 1, 8) < 0) { PyBuffer_Release(&band); return NULL; }
    Py_ssize_t n = band.shape[0], stride = band.shape[1];
    if (rhs.shape[0] != n || stride < 1) {
        PyBuffer_Release(&band);
        PyBuffer_Release(&rhs);
        PyErr_SetString(PyExc_ValueError, "invalid shapes for solve_banded_spd");
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    solve_banded_spd_impl((double *)band.buf, (double *)rhs.buf, n, stride);
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&band);
    PyBuffer_Release(&rhs);
    Py_RETURN_NONE;
}

static void edt_1d(const double *f, Py_ssize_t n, double *out_d, int *out_q, int *v, double *z) {
    const double inf = 1e20;
    Py_ssize_t k = -1;
    for (Py_ssize_t q = 0; q < n; q++) {
        if (f[q] >= inf * 0.5) {
            continue;
        }
        double s = -inf;
        while (k >= 0) {
            Py_ssize_t vk = v[k];
            s = ((f[q] + (double)(q * q)) - (f[vk] + (double)(vk * vk))) / (2.0 * (double)(q - vk));
            if (s <= z[k]) {
                k--;
            } else {
                break;
            }
        }
        k++;
        v[k] = (int)q;
        z[k] = (k == 0) ? -inf : s;
        z[k + 1] = inf;
    }
    if (k < 0) {
        for (Py_ssize_t p = 0; p < n; p++) {
            out_d[p] = inf;
            out_q[p] = 0;
        }
        return;
    }
    Py_ssize_t j = 0;
    for (Py_ssize_t p = 0; p < n; p++) {
        while (z[j + 1] < (double)p) {
            j++;
        }
        int q = v[j];
        double diff = (double)(p - q);
        out_d[p] = diff * diff + f[q];
        out_q[p] = q;
    }
}

static PyObject *edt_nearest(PyObject *self, PyObject *args) {
    PyObject *mask_obj, *dist_obj, *ny_obj, *nx_obj;
    if (!PyArg_ParseTuple(args, "OOOO", &mask_obj, &dist_obj, &ny_obj, &nx_obj)) {
        return NULL;
    }
    Py_buffer mask, dist, ny, nx;
    if (get_buffer(mask_obj, &mask, 0, 2, 1) < 0) return NULL;
    if (get_buffer(dist_obj, &dist, 1, 2, 4) < 0) { PyBuffer_Release(&mask); return NULL; }
    if (get_buffer(ny_obj, &ny, 1, 2, 4) < 0) { PyBuffer_Release(&mask); PyBuffer_Release(&dist); return NULL; }
    if (get_buffer(nx_obj, &nx, 1, 2, 4) < 0) { PyBuffer_Release(&mask); PyBuffer_Release(&dist); PyBuffer_Release(&ny); return NULL; }

    Py_ssize_t h = mask.shape[0], w = mask.shape[1];
    if (dist.shape[0] != h || dist.shape[1] != w || ny.shape[0] != h || ny.shape[1] != w || nx.shape[0] != h || nx.shape[1] != w) {
        PyBuffer_Release(&mask); PyBuffer_Release(&dist); PyBuffer_Release(&ny); PyBuffer_Release(&nx);
        PyErr_SetString(PyExc_ValueError, "all arrays must have identical 2D shape");
        return NULL;
    }
    Py_ssize_t max_dim = h > w ? h : w;
    double *row_d = (double *)malloc(sizeof(double) * (size_t)(h * w));
    int *row_nx = (int *)malloc(sizeof(int) * (size_t)(h * w));
    double *f = (double *)malloc(sizeof(double) * (size_t)max_dim);
    double *col_d = (double *)malloc(sizeof(double) * (size_t)h);
    int *col_ny = (int *)malloc(sizeof(int) * (size_t)h);
    int *v = (int *)malloc(sizeof(int) * (size_t)max_dim);
    double *z = (double *)malloc(sizeof(double) * (size_t)(max_dim + 1));
    int failed = (!row_d || !row_nx || !f || !col_d || !col_ny || !v || !z);
    if (!failed) {
        const unsigned char *m = (const unsigned char *)mask.buf;
        float *dout = (float *)dist.buf;
        int *nyout = (int *)ny.buf;
        int *nxout = (int *)nx.buf;
        const double inf = 1e20;
        Py_BEGIN_ALLOW_THREADS
        for (Py_ssize_t y = 0; y < h; y++) {
            const unsigned char *mr = m + y * w;
            for (Py_ssize_t x = 0; x < w; x++) {
                f[x] = mr[x] ? 0.0 : inf;
            }
            edt_1d(f, w, row_d + y * w, row_nx + y * w, v, z);
        }
        for (Py_ssize_t x = 0; x < w; x++) {
            for (Py_ssize_t y = 0; y < h; y++) {
                f[y] = row_d[y * w + x];
            }
            edt_1d(f, h, col_d, col_ny, v, z);
            for (Py_ssize_t y = 0; y < h; y++) {
                int qy = col_ny[y];
                dout[y * w + x] = (float)sqrt(col_d[y]);
                nyout[y * w + x] = qy;
                nxout[y * w + x] = row_nx[(Py_ssize_t)qy * w + x];
            }
        }
        Py_END_ALLOW_THREADS
    }
    free(row_d); free(row_nx); free(f); free(col_d); free(col_ny); free(v); free(z);
    PyBuffer_Release(&mask); PyBuffer_Release(&dist); PyBuffer_Release(&ny); PyBuffer_Release(&nx);
    if (failed) return PyErr_NoMemory();
    Py_RETURN_NONE;
}

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline Py_ssize_t clamp_idx(Py_ssize_t v, Py_ssize_t hi) {
    return v < 0 ? 0 : (v > hi ? hi : v);
}

static inline float sample_flow_extrap(const float *plane, Py_ssize_t s, Py_ssize_t pad, double x, double y) {
    double fx = x - (double)pad;
    double fy = y - (double)pad;
    double bx0 = 0.0, bx1 = (double)(s - 1);
    double by0 = 0.0, by1 = (double)(s - 1);
    double cx = fx < bx0 ? bx0 : (fx > bx1 ? bx1 : fx);
    double cy = fy < by0 ? by0 : (fy > by1 ? by1 : fy);
    Py_ssize_t x0 = (Py_ssize_t)cx, y0 = (Py_ssize_t)cy;
    if (x0 > s - 1) x0 = s - 1;
    if (y0 > s - 1) y0 = s - 1;
    Py_ssize_t x1 = x0 < s - 1 ? x0 + 1 : x0;
    Py_ssize_t y1 = y0 < s - 1 ? y0 + 1 : y0;
    double tx = cx - (double)x0, ty = cy - (double)y0;
    double val = (1.0 - ty) * ((1.0 - tx) * plane[y0 * s + x0] + tx * plane[y0 * s + x1])
               + ty * ((1.0 - tx) * plane[y1 * s + x0] + tx * plane[y1 * s + x1]);
    if (fx < 0.0 && s > 8) {
        double slope_l = ((1.0 - ty) * (plane[y0 * s] - plane[y0 * s + 8]) + ty * (plane[y1 * s] - plane[y1 * s + 8])) * 0.125;
        val += slope_l * (-fx);
    } else if (fx > bx1 && s > 8) {
        double slope_r = ((1.0 - ty) * (plane[y0 * s + (s - 1)] - plane[y0 * s + (s - 9)])
                        + ty * (plane[y1 * s + (s - 1)] - plane[y1 * s + (s - 9)])) * 0.125;
        val += slope_r * (fx - bx1);
    }
    if (fy < 0.0 && s > 8) {
        double top0 = (1.0 - tx) * plane[x0] + tx * plane[x1];
        double top8 = (1.0 - tx) * plane[8 * s + x0] + tx * plane[8 * s + x1];
        if (fx < 0.0) {
            top0 += (plane[0] - plane[8]) * 0.125 * (-fx);
            top8 += (plane[8 * s] - plane[8 * s + 8]) * 0.125 * (-fx);
        } else if (fx > bx1) {
            top0 += (plane[s - 1] - plane[s - 9]) * 0.125 * (fx - bx1);
            top8 += (plane[8 * s + s - 1] - plane[8 * s + s - 9]) * 0.125 * (fx - bx1);
        }
        val += (top0 - top8) * 0.125 * (-fy);
    } else if (fy > by1 && s > 8) {
        double bot0 = (1.0 - tx) * plane[(s - 1) * s + x0] + tx * plane[(s - 1) * s + x1];
        double bot8 = (1.0 - tx) * plane[(s - 9) * s + x0] + tx * plane[(s - 9) * s + x1];
        if (fx < 0.0) {
            bot0 += (plane[(s - 1) * s] - plane[(s - 1) * s + 8]) * 0.125 * (-fx);
            bot8 += (plane[(s - 9) * s] - plane[(s - 9) * s + 8]) * 0.125 * (-fx);
        } else if (fx > bx1) {
            bot0 += (plane[(s - 1) * s + s - 1] - plane[(s - 1) * s + s - 9]) * 0.125 * (fx - bx1);
            bot8 += (plane[(s - 9) * s + s - 1] - plane[(s - 9) * s + s - 9]) * 0.125 * (fx - bx1);
        }
        val += (bot0 - bot8) * 0.125 * (fy - by1);
    }
    return (float)val;
}

static inline float sample_u8_const0(const unsigned char *img, Py_ssize_t h, Py_ssize_t w, float px, float py, int c) {
    if (px < -1.0f || py < -1.0f || px > (float)w || py > (float)h) {
        return 0.0f;
    }
    Py_ssize_t x0 = (Py_ssize_t)floorf(px);
    Py_ssize_t y0 = (Py_ssize_t)floorf(py);
    float tx = px - (float)x0;
    float ty = py - (float)y0;
    Py_ssize_t x1 = x0 + 1, y1 = y0 + 1;
    float v00 = (x0 >= 0 && x0 < w && y0 >= 0 && y0 < h) ? (float)img[(y0 * w + x0) * 3 + c] : 0.0f;
    float v01 = (x1 >= 0 && x1 < w && y0 >= 0 && y0 < h) ? (float)img[(y0 * w + x1) * 3 + c] : 0.0f;
    float v10 = (x0 >= 0 && x0 < w && y1 >= 0 && y1 < h) ? (float)img[(y1 * w + x0) * 3 + c] : 0.0f;
    float v11 = (x1 >= 0 && x1 < w && y1 >= 0 && y1 < h) ? (float)img[(y1 * w + x1) * 3 + c] : 0.0f;
    float top = (1.0f - tx) * v00 + tx * v01;
    float bot = (1.0f - tx) * v10 + tx * v11;
    return (1.0f - ty) * top + ty * bot;
}

HOT static void warp_u8_row(const unsigned char *pixels, Py_ssize_t height, Py_ssize_t width, const float *fx_plane,
                            const float *fy_plane, Py_ssize_t flow_w, Py_ssize_t out_w, const Taps *cols,
                            Py_ssize_t fy0, Py_ssize_t fy1, double wy, unsigned char *out_row, unsigned char *mask_row,
                            unsigned char fill) {
    const float w_scale = (float)(width - 1), h_scale = (float)(height - 1);
    const float wyf = (float)wy, iwyf = 1.0f - wyf;
    for (Py_ssize_t j = 0; j < out_w; j++) {
        Py_ssize_t fx0 = cols->lower[j], fx1 = cols->upper[j];
        float wxf = (float)cols->fraction[j], iwxf = 1.0f - wxf;
        Py_ssize_t a = fy0 * flow_w + fx0, b = fy0 * flow_w + fx1, c = fy1 * flow_w + fx0, d = fy1 * flow_w + fx1;
        float u = iwyf * (iwxf * fx_plane[a] + wxf * fx_plane[b]) + wyf * (iwxf * fx_plane[c] + wxf * fx_plane[d]);
        float v = iwyf * (iwxf * fy_plane[a] + wxf * fy_plane[b]) + wyf * (iwxf * fy_plane[c] + wxf * fy_plane[d]);
        if (u >= 0.0f && u <= 1.0f && v >= 0.0f && v <= 1.0f) {
            mask_row[j] = 1;
            float px = u * w_scale, py = v * h_scale;
            Py_ssize_t x0 = (Py_ssize_t)px, y0 = (Py_ssize_t)py;
            if (x0 > width - 1) x0 = width - 1;
            if (y0 > height - 1) y0 = height - 1;
            Py_ssize_t x1 = x0 < width - 1 ? x0 + 1 : x0;
            Py_ssize_t y1 = y0 < height - 1 ? y0 + 1 : y0;
            float tx = px - (float)x0, ty = py - (float)y0;
            float itx = 1.0f - tx, ity = 1.0f - ty;
            const unsigned char *p00 = pixels + (y0 * width + x0) * 3;
            const unsigned char *p01 = pixels + (y0 * width + x1) * 3;
            const unsigned char *p10 = pixels + (y1 * width + x0) * 3;
            const unsigned char *p11 = pixels + (y1 * width + x1) * 3;
            unsigned char *dst = out_row + j * 3;
            for (int k = 0; k < 3; k++) {
                float top = itx * (float)p00[k] + tx * (float)p01[k];
                float bot = itx * (float)p10[k] + tx * (float)p11[k];
                int val = (int)(ity * top + ty * bot + 0.5f);
                dst[k] = (unsigned char)(val < 0 ? 0 : (val > 255 ? 255 : val));
            }
        } else {
            mask_row[j] = 0;
            unsigned char *dst = out_row + j * 3;
            dst[0] = fill;
            dst[1] = fill;
            dst[2] = fill;
        }
    }
}

static PyObject *warp_u8(PyObject *self, PyObject *args) {
    PyObject *image_obj, *flow_obj, *out_obj, *inside_obj;
    int fill, threads;
    if (!PyArg_ParseTuple(args, "OOOOii", &image_obj, &flow_obj, &out_obj, &inside_obj, &fill, &threads)) {
        return NULL;
    }
    Py_buffer image, flow, output, inside;
    if (get_buffer(image_obj, &image, 0, 3, 1) < 0) return NULL;
    if (get_buffer(flow_obj, &flow, 0, 3, 4) < 0) { PyBuffer_Release(&image); return NULL; }
    if (get_buffer(out_obj, &output, 1, 3, 1) < 0) { PyBuffer_Release(&image); PyBuffer_Release(&flow); return NULL; }
    if (get_buffer(inside_obj, &inside, 1, 2, 1) < 0) { PyBuffer_Release(&image); PyBuffer_Release(&flow); PyBuffer_Release(&output); return NULL; }
    if (image.shape[2] != 3 || output.shape[2] != 3 || flow.shape[0] != 2 ||
        inside.shape[0] != output.shape[0] || inside.shape[1] != output.shape[1]) {
        PyBuffer_Release(&image); PyBuffer_Release(&flow); PyBuffer_Release(&output); PyBuffer_Release(&inside);
        PyErr_SetString(PyExc_ValueError, "invalid shapes for warp_u8");
        return NULL;
    }
    Py_ssize_t height = image.shape[0], width = image.shape[1];
    Py_ssize_t flow_h = flow.shape[1], flow_w = flow.shape[2];
    Py_ssize_t out_h = output.shape[0], out_w = output.shape[1];
    const unsigned char *pixels = (const unsigned char *)image.buf;
    const float *fx = (const float *)flow.buf;
    const float *fy = fx + flow_h * flow_w;
    unsigned char *out = (unsigned char *)output.buf;
    unsigned char *mask = (unsigned char *)inside.buf;
    double scale_y = out_h > 1 ? (double)(float)((double)(flow_h - 1) / (double)(out_h - 1)) : 0.0;
    double scale_x = out_w > 1 ? (double)(float)((double)(flow_w - 1) / (double)(out_w - 1)) : 0.0;
    Taps columns;
    int failed = align_taps(&columns, out_w, scale_x, flow_w, 1);
    unsigned char fill_u8 = (unsigned char)(fill < 0 ? 0 : (fill > 255 ? 255 : fill));
    if (!failed) {
        Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
        if (threads > 0) omp_set_num_threads(threads);
#pragma omp parallel for schedule(static)
#endif
        for (Py_ssize_t i = 0; i < out_h; i++) {
            Py_ssize_t fy0, fy1;
            double wy;
            align_tap((double)(float)(scale_y * (double)i), flow_h, &fy0, &fy1, &wy);
            warp_u8_row(pixels, height, width, fx, fy, flow_w, out_w, &columns, fy0, fy1, wy,
                        out + i * out_w * 3, mask + i * out_w, fill_u8);
        }
        Py_END_ALLOW_THREADS
    }
    free_taps(&columns);
    PyBuffer_Release(&image); PyBuffer_Release(&flow); PyBuffer_Release(&output); PyBuffer_Release(&inside);
    if (failed) return PyErr_NoMemory();
    Py_RETURN_NONE;
}

static PyObject *resize_rgb(PyObject *self, PyObject *args) {
    PyObject *src_obj, *dst_obj;
    int area, threads;
    if (!PyArg_ParseTuple(args, "OOii", &src_obj, &dst_obj, &area, &threads)) return NULL;
    Py_buffer src, dst;
    if (get_buffer(src_obj, &src, 0, 3, 1) < 0) return NULL;
    if (get_buffer(dst_obj, &dst, 1, 3, 1) < 0) { PyBuffer_Release(&src); return NULL; }
    if (src.shape[2] != 3 || dst.shape[2] != 3) {
        PyBuffer_Release(&src); PyBuffer_Release(&dst);
        PyErr_SetString(PyExc_ValueError, "expected HxWx3 uint8 arrays");
        return NULL;
    }
    Py_ssize_t in_h = src.shape[0], in_w = src.shape[1], out_h = dst.shape[0], out_w = dst.shape[1];
    const unsigned char *in = (const unsigned char *)src.buf;
    unsigned char *out = (unsigned char *)dst.buf;
    double scale_y = (double)in_h / (double)out_h;
    double scale_x = (double)in_w / (double)out_w;
    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#endif
    if (area && (in_h > out_h || in_w > out_w)) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (Py_ssize_t dy = 0; dy < out_h; dy++) {
            double sy0 = dy * scale_y, sy1 = (dy + 1) * scale_y;
            Py_ssize_t iy0 = (Py_ssize_t)floor(sy0), iy1 = (Py_ssize_t)ceil(sy1);
            if (iy0 < 0) iy0 = 0;
            if (iy1 > in_h) iy1 = in_h;
            unsigned char *row = out + dy * out_w * 3;
            for (Py_ssize_t dx = 0; dx < out_w; dx++) {
                double sx0 = dx * scale_x, sx1 = (dx + 1) * scale_x;
                Py_ssize_t ix0 = (Py_ssize_t)floor(sx0), ix1 = (Py_ssize_t)ceil(sx1);
                if (ix0 < 0) ix0 = 0;
                if (ix1 > in_w) ix1 = in_w;
                double acc[3] = {0.0, 0.0, 0.0};
                double wsum = 0.0;
                for (Py_ssize_t y = iy0; y < iy1; y++) {
                    double wy = fmin((double)(y + 1), sy1) - fmax((double)y, sy0);
                    if (wy <= 0.0) continue;
                    const unsigned char *in_row = in + y * in_w * 3;
                    for (Py_ssize_t x = ix0; x < ix1; x++) {
                        double wx = fmin((double)(x + 1), sx1) - fmax((double)x, sx0);
                        if (wx <= 0.0) continue;
                        double w = wx * wy;
                        wsum += w;
                        const unsigned char *p = in_row + x * 3;
                        acc[0] += w * p[0];
                        acc[1] += w * p[1];
                        acc[2] += w * p[2];
                    }
                }
                double inv = wsum > 0.0 ? 1.0 / wsum : 0.0;
                for (int c = 0; c < 3; c++) {
                    int v = (int)(acc[c] * inv + 0.5);
                    row[dx * 3 + c] = (unsigned char)(v < 0 ? 0 : (v > 255 ? 255 : v));
                }
            }
        }
    } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (Py_ssize_t dy = 0; dy < out_h; dy++) {
            double fy = ((double)dy + 0.5) * scale_y - 0.5;
            Py_ssize_t y0 = (Py_ssize_t)floor(fy);
            double wy = fy - (double)y0;
            Py_ssize_t y1 = clamp_idx(y0 + 1, in_h - 1);
            y0 = clamp_idx(y0, in_h - 1);
            const unsigned char *r0 = in + y0 * in_w * 3;
            const unsigned char *r1 = in + y1 * in_w * 3;
            unsigned char *row = out + dy * out_w * 3;
            for (Py_ssize_t dx = 0; dx < out_w; dx++) {
                double fx = ((double)dx + 0.5) * scale_x - 0.5;
                Py_ssize_t x0 = (Py_ssize_t)floor(fx);
                double wx = fx - (double)x0;
                Py_ssize_t x1 = clamp_idx(x0 + 1, in_w - 1);
                x0 = clamp_idx(x0, in_w - 1);
                for (int c = 0; c < 3; c++) {
                    double top = (1.0 - wx) * r0[x0 * 3 + c] + wx * r0[x1 * 3 + c];
                    double bot = (1.0 - wx) * r1[x0 * 3 + c] + wx * r1[x1 * 3 + c];
                    int v = (int)((1.0 - wy) * top + wy * bot + 0.5);
                    row[dx * 3 + c] = (unsigned char)(v < 0 ? 0 : (v > 255 ? 255 : v));
                }
            }
        }
    }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&src); PyBuffer_Release(&dst);
    Py_RETURN_NONE;
}

static PyObject *resize_f32(PyObject *self, PyObject *args) {
    PyObject *src_obj, *dst_obj;
    int area, threads;
    if (!PyArg_ParseTuple(args, "OOii", &src_obj, &dst_obj, &area, &threads)) return NULL;
    Py_buffer src, dst;
    if (get_buffer(src_obj, &src, 0, 2, 4) < 0) return NULL;
    if (get_buffer(dst_obj, &dst, 1, 2, 4) < 0) { PyBuffer_Release(&src); return NULL; }
    Py_ssize_t in_h = src.shape[0], in_w = src.shape[1], out_h = dst.shape[0], out_w = dst.shape[1];
    const float *in = (const float *)src.buf;
    float *out = (float *)dst.buf;
    double scale_y = (double)in_h / (double)out_h;
    double scale_x = (double)in_w / (double)out_w;
    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#endif
    if (area && (in_h > out_h || in_w > out_w)) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (Py_ssize_t dy = 0; dy < out_h; dy++) {
            double sy0 = dy * scale_y, sy1 = (dy + 1) * scale_y;
            Py_ssize_t iy0 = (Py_ssize_t)floor(sy0), iy1 = (Py_ssize_t)ceil(sy1);
            if (iy0 < 0) iy0 = 0;
            if (iy1 > in_h) iy1 = in_h;
            float *row = out + dy * out_w;
            for (Py_ssize_t dx = 0; dx < out_w; dx++) {
                double sx0 = dx * scale_x, sx1 = (dx + 1) * scale_x;
                Py_ssize_t ix0 = (Py_ssize_t)floor(sx0), ix1 = (Py_ssize_t)ceil(sx1);
                if (ix0 < 0) ix0 = 0;
                if (ix1 > in_w) ix1 = in_w;
                double acc = 0.0, wsum = 0.0;
                for (Py_ssize_t y = iy0; y < iy1; y++) {
                    double wy = fmin((double)(y + 1), sy1) - fmax((double)y, sy0);
                    if (wy <= 0.0) continue;
                    const float *in_row = in + y * in_w;
                    for (Py_ssize_t x = ix0; x < ix1; x++) {
                        double wx = fmin((double)(x + 1), sx1) - fmax((double)x, sx0);
                        if (wx <= 0.0) continue;
                        double w = wx * wy;
                        wsum += w;
                        acc += w * (double)in_row[x];
                    }
                }
                row[dx] = (float)(wsum > 0.0 ? acc / wsum : 0.0);
            }
        }
    } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (Py_ssize_t dy = 0; dy < out_h; dy++) {
            double fy = ((double)dy + 0.5) * scale_y - 0.5;
            Py_ssize_t y0 = (Py_ssize_t)floor(fy);
            double wy = fy - (double)y0;
            Py_ssize_t y1 = clamp_idx(y0 + 1, in_h - 1);
            y0 = clamp_idx(y0, in_h - 1);
            const float *r0 = in + y0 * in_w;
            const float *r1 = in + y1 * in_w;
            float *row = out + dy * out_w;
            for (Py_ssize_t dx = 0; dx < out_w; dx++) {
                double fx = ((double)dx + 0.5) * scale_x - 0.5;
                Py_ssize_t x0 = (Py_ssize_t)floor(fx);
                double wx = fx - (double)x0;
                Py_ssize_t x1 = clamp_idx(x0 + 1, in_w - 1);
                x0 = clamp_idx(x0, in_w - 1);
                double top = (1.0 - wx) * r0[x0] + wx * r0[x1];
                double bot = (1.0 - wx) * r1[x0] + wx * r1[x1];
                row[dx] = (float)((1.0 - wy) * top + wy * bot);
            }
        }
    }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&src); PyBuffer_Release(&dst);
    Py_RETURN_NONE;
}

static PyObject *remap_f32(PyObject *self, PyObject *args) {
    PyObject *src_obj, *mx_obj, *my_obj, *dst_obj;
    int threads;
    if (!PyArg_ParseTuple(args, "OOOOi", &src_obj, &mx_obj, &my_obj, &dst_obj, &threads)) return NULL;
    Py_buffer src, mx, my, dst;
    if (get_buffer(src_obj, &src, 0, 2, 4) < 0) return NULL;
    if (get_buffer(mx_obj, &mx, 0, 2, 4) < 0) { PyBuffer_Release(&src); return NULL; }
    if (get_buffer(my_obj, &my, 0, 2, 4) < 0) { PyBuffer_Release(&src); PyBuffer_Release(&mx); return NULL; }
    if (get_buffer(dst_obj, &dst, 1, 2, 4) < 0) { PyBuffer_Release(&src); PyBuffer_Release(&mx); PyBuffer_Release(&my); return NULL; }
    Py_ssize_t sh = src.shape[0], sw = src.shape[1];
    Py_ssize_t oh = dst.shape[0], ow = dst.shape[1];
    if (mx.shape[0] != oh || mx.shape[1] != ow || my.shape[0] != oh || my.shape[1] != ow) {
        PyBuffer_Release(&src); PyBuffer_Release(&mx); PyBuffer_Release(&my); PyBuffer_Release(&dst);
        PyErr_SetString(PyExc_ValueError, "map and dst shapes must match");
        return NULL;
    }
    const float *in = (const float *)src.buf;
    const float *mapx = (const float *)mx.buf;
    const float *mapy = (const float *)my.buf;
    float *out = (float *)dst.buf;
    Py_ssize_t total = oh * ow;
    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#pragma omp parallel for schedule(static) if (total >= 16384)
#endif
    for (Py_ssize_t idx = 0; idx < total; idx++) {
        float px = mapx[idx], py = mapy[idx];
        Py_ssize_t x0 = (Py_ssize_t)floorf(px), y0 = (Py_ssize_t)floorf(py);
        float tx = px - (float)x0, ty = py - (float)y0;
        Py_ssize_t x1 = clamp_idx(x0 + 1, sw - 1);
        Py_ssize_t y1 = clamp_idx(y0 + 1, sh - 1);
        x0 = clamp_idx(x0, sw - 1);
        y0 = clamp_idx(y0, sh - 1);
        if (px <= 0.0f) { x0 = x1 = 0; tx = 0.0f; } else if (px >= (float)(sw - 1)) { x0 = x1 = sw - 1; tx = 0.0f; }
        if (py <= 0.0f) { y0 = y1 = 0; ty = 0.0f; } else if (py >= (float)(sh - 1)) { y0 = y1 = sh - 1; ty = 0.0f; }
        float top = (1.0f - tx) * in[y0 * sw + x0] + tx * in[y0 * sw + x1];
        float bot = (1.0f - tx) * in[y1 * sw + x0] + tx * in[y1 * sw + x1];
        out[idx] = (1.0f - ty) * top + ty * bot;
    }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&src); PyBuffer_Release(&mx); PyBuffer_Release(&my); PyBuffer_Release(&dst);
    Py_RETURN_NONE;
}

static PyObject *refiner_prep(PyObject *self, PyObject *args) {
    PyObject *photo_obj, *flow_obj, *vflow_obj, *rect_obj;
    Py_ssize_t pad;
    int threads;
    if (!PyArg_ParseTuple(args, "OOnOOi", &photo_obj, &flow_obj, &pad, &vflow_obj, &rect_obj, &threads)) return NULL;
    Py_buffer photo, flow, vflow, rect;
    if (get_buffer(photo_obj, &photo, 0, 3, 1) < 0) return NULL;
    if (get_buffer(flow_obj, &flow, 0, 3, 4) < 0) { PyBuffer_Release(&photo); return NULL; }
    if (get_buffer(vflow_obj, &vflow, 1, 3, 4) < 0) { PyBuffer_Release(&photo); PyBuffer_Release(&flow); return NULL; }
    if (get_buffer(rect_obj, &rect, 1, 3, 4) < 0) { PyBuffer_Release(&photo); PyBuffer_Release(&flow); PyBuffer_Release(&vflow); return NULL; }
    Py_ssize_t ph = photo.shape[0], pw = photo.shape[1];
    Py_ssize_t s = flow.shape[1];
    Py_ssize_t view = vflow.shape[1];
    if (photo.shape[2] != 3 || flow.shape[0] != 2 || flow.shape[2] != s ||
        vflow.shape[0] != 2 || vflow.shape[2] != view || rect.shape[0] != 3 || rect.shape[1] != view || rect.shape[2] != view) {
        PyBuffer_Release(&photo); PyBuffer_Release(&flow); PyBuffer_Release(&vflow); PyBuffer_Release(&rect);
        PyErr_SetString(PyExc_ValueError, "invalid shapes for refiner_prep");
        return NULL;
    }
    const unsigned char *img = (const unsigned char *)photo.buf;
    const float *fx = (const float *)flow.buf;
    const float *fy = fx + s * s;
    float *vfx = (float *)vflow.buf;
    float *vfy = vfx + view * view;
    float *r0 = (float *)rect.buf;
    float *r1 = r0 + view * view;
    float *r2 = r1 + view * view;
    Py_ssize_t full = s + 2 * pad;
    double step = view > 1 ? (double)(full - 1) / (double)(view - 1) : 0.0;
    float pw_s = (float)(pw - 1), ph_s = (float)(ph - 1);
    const float inv255 = 1.0f / 255.0f;
    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#pragma omp parallel for schedule(static)
#endif
    for (Py_ssize_t i = 0; i < view; i++) {
        double gy = (double)i * step;
        for (Py_ssize_t j = 0; j < view; j++) {
            double gx = (double)j * step;
            float u = sample_flow_extrap(fx, s, pad, gx, gy);
            float v = sample_flow_extrap(fy, s, pad, gx, gy);
            Py_ssize_t idx = i * view + j;
            vfx[idx] = u;
            vfy[idx] = v;
            float px = u * pw_s, py = v * ph_s;
            r0[idx] = sample_u8_const0(img, ph, pw, px, py, 0) * inv255;
            r1[idx] = sample_u8_const0(img, ph, pw, px, py, 1) * inv255;
            r2[idx] = sample_u8_const0(img, ph, pw, px, py, 2) * inv255;
        }
    }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&photo); PyBuffer_Release(&flow); PyBuffer_Release(&vflow); PyBuffer_Release(&rect);
    Py_RETURN_NONE;
}

static PyObject *refiner_compose(PyObject *self, PyObject *args) {
    PyObject *flow_obj, *res_obj, *out_obj;
    Py_ssize_t pad;
    int threads;
    if (!PyArg_ParseTuple(args, "OOnOi", &flow_obj, &res_obj, &pad, &out_obj, &threads)) return NULL;
    Py_buffer flow, res, out;
    if (get_buffer(flow_obj, &flow, 0, 3, 4) < 0) return NULL;
    if (get_buffer(res_obj, &res, 0, 3, 4) < 0) { PyBuffer_Release(&flow); return NULL; }
    if (get_buffer(out_obj, &out, 1, 3, 4) < 0) { PyBuffer_Release(&flow); PyBuffer_Release(&res); return NULL; }
    Py_ssize_t s = flow.shape[1], cells = res.shape[1];
    if (flow.shape[0] != 2 || flow.shape[2] != s || res.shape[0] != 2 || res.shape[2] != cells ||
        out.shape[0] != 2 || out.shape[1] != s || out.shape[2] != s) {
        PyBuffer_Release(&flow); PyBuffer_Release(&res); PyBuffer_Release(&out);
        PyErr_SetString(PyExc_ValueError, "invalid shapes for refiner_compose");
        return NULL;
    }
    const float *fx = (const float *)flow.buf;
    const float *fy = fx + s * s;
    const float *rx = (const float *)res.buf;
    const float *ry = rx + cells * cells;
    float *ox = (float *)out.buf;
    float *oy = ox + s * s;
    Py_ssize_t full = s + 2 * pad;
    double c_scale = (double)(cells - 1) / (double)(full - 1);
    double r_scale = (double)(full - 1);
    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#pragma omp parallel for schedule(static)
#endif
    for (Py_ssize_t i = 0; i < s; i++) {
        double cy = (double)(pad + i) * c_scale;
        Py_ssize_t cy0 = clamp_idx((Py_ssize_t)floor(cy), cells - 1);
        Py_ssize_t cy1 = clamp_idx(cy0 + 1, cells - 1);
        double wy = cy - (double)cy0;
        for (Py_ssize_t j = 0; j < s; j++) {
            double cx = (double)(pad + j) * c_scale;
            Py_ssize_t cx0 = clamp_idx((Py_ssize_t)floor(cx), cells - 1);
            Py_ssize_t cx1 = clamp_idx(cx0 + 1, cells - 1);
            double wx = cx - (double)cx0;
            double dx = (1.0 - wy) * ((1.0 - wx) * rx[cy0 * cells + cx0] + wx * rx[cy0 * cells + cx1])
                      + wy * ((1.0 - wx) * rx[cy1 * cells + cx0] + wx * rx[cy1 * cells + cx1]);
            double dy = (1.0 - wy) * ((1.0 - wx) * ry[cy0 * cells + cx0] + wx * ry[cy0 * cells + cx1])
                      + wy * ((1.0 - wx) * ry[cy1 * cells + cx0] + wx * ry[cy1 * cells + cx1]);
            double mx = (double)j + dx * r_scale + (double)pad;
            double my = (double)i + dy * r_scale + (double)pad;
            if (mx < 0.0) mx = 0.0; else if (mx > (double)(full - 1)) mx = (double)(full - 1);
            if (my < 0.0) my = 0.0; else if (my > (double)(full - 1)) my = (double)(full - 1);
            Py_ssize_t idx = i * s + j;
            ox[idx] = sample_flow_extrap(fx, s, pad, mx, my);
            oy[idx] = sample_flow_extrap(fy, s, pad, mx, my);
        }
    }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&flow); PyBuffer_Release(&res); PyBuffer_Release(&out);
    Py_RETURN_NONE;
}

static PyObject *sep_conv_2d(PyObject *self, PyObject *args) {
    PyObject *src_obj, *kx_obj, *ky_obj, *dst_obj;
    int replicate, threads;
    if (!PyArg_ParseTuple(args, "OOOOii", &src_obj, &kx_obj, &ky_obj, &dst_obj, &replicate, &threads)) return NULL;
    Py_buffer src, kx, ky, dst;
    if (get_buffer(src_obj, &src, 0, 2, 4) < 0) return NULL;
    if (get_buffer(kx_obj, &kx, 0, 1, 4) < 0) { PyBuffer_Release(&src); return NULL; }
    if (get_buffer(ky_obj, &ky, 0, 1, 4) < 0) { PyBuffer_Release(&src); PyBuffer_Release(&kx); return NULL; }
    if (get_buffer(dst_obj, &dst, 1, 2, 4) < 0) { PyBuffer_Release(&src); PyBuffer_Release(&kx); PyBuffer_Release(&ky); return NULL; }
    Py_ssize_t h = src.shape[0], w = src.shape[1];
    if (dst.shape[0] != h || dst.shape[1] != w) {
        PyBuffer_Release(&src); PyBuffer_Release(&kx); PyBuffer_Release(&ky); PyBuffer_Release(&dst);
        PyErr_SetString(PyExc_ValueError, "src and dst must have identical shape");
        return NULL;
    }
    Py_ssize_t kw = kx.shape[0], kh = ky.shape[0];
    Py_ssize_t rx = kw / 2, ry = kh / 2;
    float *tmp = (float *)malloc(sizeof(float) * (size_t)(h * w));
    if (!tmp) {
        PyBuffer_Release(&src); PyBuffer_Release(&kx); PyBuffer_Release(&ky); PyBuffer_Release(&dst);
        return PyErr_NoMemory();
    }
    const float *in = (const float *)src.buf;
    const float *kxd = (const float *)kx.buf;
    const float *kyd = (const float *)ky.buf;
    float *out = (float *)dst.buf;
    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#pragma omp parallel for schedule(static) if (h * w >= 16384)
#endif
    for (Py_ssize_t y = 0; y < h; y++) {
        const float *in_row = in + y * w;
        float *tmp_row = tmp + y * w;
        for (Py_ssize_t x = 0; x < w; x++) {
            double acc = 0.0;
            for (Py_ssize_t k = 0; k < kw; k++) {
                Py_ssize_t ix = x + k - rx;
                ix = replicate ? clamp_idx(ix, w - 1) : reflect101(ix, w);
                acc += (double)kxd[k] * (double)in_row[ix];
            }
            tmp_row[x] = (float)acc;
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (h * w >= 16384)
#endif
    for (Py_ssize_t y = 0; y < h; y++) {
        float *out_row = out + y * w;
        memset(out_row, 0, sizeof(float) * (size_t)w);
        for (Py_ssize_t k = 0; k < kh; k++) {
            float wk = kyd[k];
            Py_ssize_t iy = y + k - ry;
            iy = replicate ? clamp_idx(iy, h - 1) : reflect101(iy, h);
            const float *src_row = tmp + iy * w;
            for (Py_ssize_t x = 0; x < w; x++) {
                out_row[x] += wk * src_row[x];
            }
        }
    }
    Py_END_ALLOW_THREADS
    free(tmp);
    PyBuffer_Release(&src); PyBuffer_Release(&kx); PyBuffer_Release(&ky); PyBuffer_Release(&dst);
    Py_RETURN_NONE;
}

static PyObject *binarize_open(PyObject *self, PyObject *args) {
    PyObject *gray_obj, *out_obj;
    int radius;
    double c_offset;
    if (!PyArg_ParseTuple(args, "OOid", &gray_obj, &out_obj, &radius, &c_offset)) return NULL;
    Py_buffer gray, out;
    if (get_buffer(gray_obj, &gray, 0, 2, 1) < 0) return NULL;
    if (get_buffer(out_obj, &out, 1, 2, 1) < 0) { PyBuffer_Release(&gray); return NULL; }
    Py_ssize_t h = gray.shape[0], w = gray.shape[1];
    if (out.shape[0] != h || out.shape[1] != w) {
        PyBuffer_Release(&gray); PyBuffer_Release(&out);
        PyErr_SetString(PyExc_ValueError, "shape mismatch in binarize_open");
        return NULL;
    }
    Py_ssize_t pw = w + 1;
    int *integ = (int *)calloc((size_t)((h + 1) * pw), sizeof(int));
    unsigned char *raw = (unsigned char *)malloc((size_t)(h * w));
    unsigned char *eroded = (unsigned char *)malloc((size_t)(h * w));
    if (!integ || !raw || !eroded) {
        free(integ); free(raw); free(eroded);
        PyBuffer_Release(&gray); PyBuffer_Release(&out);
        return PyErr_NoMemory();
    }
    const unsigned char *g = (const unsigned char *)gray.buf;
    unsigned char *dst = (unsigned char *)out.buf;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t y = 0; y < h; y++) {
        int row_sum = 0;
        const unsigned char *gr = g + y * w;
        int *cur = integ + (y + 1) * pw;
        const int *prev = integ + y * pw;
        for (Py_ssize_t x = 0; x < w; x++) {
            row_sum += gr[x];
            cur[x + 1] = prev[x + 1] + row_sum;
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (h * w >= 16384)
#endif
    for (Py_ssize_t y = 0; y < h; y++) {
        Py_ssize_t y0 = y - radius; if (y0 < 0) y0 = 0;
        Py_ssize_t y1 = y + radius + 1; if (y1 > h) y1 = h;
        const int *r0 = integ + y0 * pw;
        const int *r1 = integ + y1 * pw;
        const unsigned char *gr = g + y * w;
        unsigned char *rr = raw + y * w;
        Py_ssize_t dy = y1 - y0;
        for (Py_ssize_t x = 0; x < w; x++) {
            Py_ssize_t x0 = x - radius; if (x0 < 0) x0 = 0;
            Py_ssize_t x1 = x + radius + 1; if (x1 > w) x1 = w;
            int sum = r1[x1] - r0[x1] - r1[x0] + r0[x0];
            double mean = (double)sum / (double)(dy * (x1 - x0));
            rr[x] = ((double)gr[x] < mean - c_offset) ? 255 : 0;
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (h * w >= 16384)
#endif
    for (Py_ssize_t y = 0; y < h; y++) {
        Py_ssize_t y1 = y + 1 < h ? y + 1 : h - 1;
        for (Py_ssize_t x = 0; x < w; x++) {
            Py_ssize_t x1 = x + 1 < w ? x + 1 : w - 1;
            unsigned char v = raw[y * w + x] & raw[y * w + x1] & raw[y1 * w + x] & raw[y1 * w + x1];
            eroded[y * w + x] = v;
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (h * w >= 16384)
#endif
    for (Py_ssize_t y = 0; y < h; y++) {
        Py_ssize_t y0 = y > 0 ? y - 1 : 0;
        for (Py_ssize_t x = 0; x < w; x++) {
            Py_ssize_t x0 = x > 0 ? x - 1 : 0;
            dst[y * w + x] = eroded[y * w + x] | eroded[y * w + x0] | eroded[y0 * w + x] | eroded[y0 * w + x0];
        }
    }
    Py_END_ALLOW_THREADS
    free(integ); free(raw); free(eroded);
    PyBuffer_Release(&gray); PyBuffer_Release(&out);
    Py_RETURN_NONE;
}

static int uf_find(int *parent, int x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

static int uf_union(int *parent, int a, int b) {
    a = uf_find(parent, a);
    b = uf_find(parent, b);
    if (a < b) {
        parent[b] = a;
        return a;
    }
    if (b < a) {
        parent[a] = b;
        return b;
    }
    return a;
}

static PyObject *connected_glyphs(PyObject *self, PyObject *args) {
    PyObject *bin_obj;
    double min_h, max_h;
    if (!PyArg_ParseTuple(args, "Odd", &bin_obj, &min_h, &max_h)) return NULL;
    Py_buffer bin;
    if (get_buffer(bin_obj, &bin, 0, 2, 1) < 0) return NULL;
    Py_ssize_t h = bin.shape[0], w = bin.shape[1];
    const unsigned char *b = (const unsigned char *)bin.buf;
    int *labels = (int *)calloc((size_t)(h * w), sizeof(int));
    int max_labels = (int)((h * w) / 2 + 4);
    int *parent = (int *)malloc(sizeof(int) * (size_t)max_labels);
    if (!labels || !parent) {
        free(labels); free(parent); PyBuffer_Release(&bin);
        return PyErr_NoMemory();
    }
    int next_label = 1;
    parent[0] = 0;
    float *boxes = NULL;
    Py_ssize_t kept = 0;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t y = 0; y < h; y++) {
        const unsigned char *row = b + y * w;
        int *lrow = labels + y * w;
        int *prow = y > 0 ? labels + (y - 1) * w : NULL;
        for (Py_ssize_t x = 0; x < w; x++) {
            if (!row[x]) continue;
            int root = 0;
            if (x > 0 && lrow[x - 1]) root = lrow[x - 1];
            if (prow) {
                if (x > 0 && prow[x - 1]) root = root ? uf_union(parent, root, prow[x - 1]) : prow[x - 1];
                if (prow[x]) root = root ? uf_union(parent, root, prow[x]) : prow[x];
                if (x + 1 < w && prow[x + 1]) root = root ? uf_union(parent, root, prow[x + 1]) : prow[x + 1];
            }
            if (!root) {
                root = next_label++;
                parent[root] = root;
            }
            lrow[x] = root;
        }
    }
    int *remap = (int *)calloc((size_t)next_label, sizeof(int));
    int n_comp = 0;
    for (int i = 1; i < next_label; i++) {
        int r = uf_find(parent, i);
        if (!remap[r]) remap[r] = ++n_comp;
        remap[i] = remap[r];
    }
    int *min_x = (int *)malloc(sizeof(int) * (size_t)(n_comp + 1));
    int *min_y = (int *)malloc(sizeof(int) * (size_t)(n_comp + 1));
    int *max_x = (int *)malloc(sizeof(int) * (size_t)(n_comp + 1));
    int *max_y = (int *)malloc(sizeof(int) * (size_t)(n_comp + 1));
    int *area = (int *)calloc((size_t)(n_comp + 1), sizeof(int));
    double *sum_x = (double *)calloc((size_t)(n_comp + 1), sizeof(double));
    double *sum_y = (double *)calloc((size_t)(n_comp + 1), sizeof(double));
    for (int i = 1; i <= n_comp; i++) {
        min_x[i] = (int)w; min_y[i] = (int)h; max_x[i] = 0; max_y[i] = 0;
    }
    for (Py_ssize_t y = 0; y < h; y++) {
        const int *lrow = labels + y * w;
        for (Py_ssize_t x = 0; x < w; x++) {
            int lbl = lrow[x];
            if (!lbl) continue;
            int id = remap[lbl];
            if ((int)x < min_x[id]) min_x[id] = (int)x;
            if ((int)x > max_x[id]) max_x[id] = (int)x;
            if ((int)y < min_y[id]) min_y[id] = (int)y;
            if ((int)y > max_y[id]) max_y[id] = (int)y;
            area[id]++;
            sum_x[id] += (double)x;
            sum_y[id] += (double)y;
        }
    }
    boxes = (float *)malloc(sizeof(float) * (size_t)(n_comp * 6 + 6));
    kept = 0;
    if (boxes) {
        for (int i = 1; i <= n_comp; i++) {
            int a = area[i];
            if (a <= 0) continue;
            int bw = max_x[i] - min_x[i] + 1;
            int bh = max_y[i] - min_y[i] + 1;
            if ((double)bh < min_h || (double)bh > max_h) continue;
            if (bw > 12 * bh) continue;
            if ((double)a < 0.15 * (double)bw * (double)bh) continue;
            float *dst = boxes + kept * 6;
            dst[0] = (float)min_x[i];
            dst[1] = (float)min_y[i];
            dst[2] = (float)bw;
            dst[3] = (float)bh;
            dst[4] = (float)(sum_x[i] / (double)a);
            dst[5] = (float)(sum_y[i] / (double)a);
            kept++;
        }
    }
    free(remap); free(min_x); free(min_y); free(max_x); free(max_y); free(area); free(sum_x); free(sum_y);
    Py_END_ALLOW_THREADS
    free(labels); free(parent);
    PyBuffer_Release(&bin);
    if (!boxes) return PyErr_NoMemory();
    PyObject *result = PyBytes_FromStringAndSize((const char *)boxes, kept * 6 * (Py_ssize_t)sizeof(float));
    free(boxes);
    return result;
}

static void morph_1d(const float *in, Py_ssize_t n, Py_ssize_t stride, Py_ssize_t ksize, int is_dilate, float *out, int *dq) {
    Py_ssize_t r_left = ksize / 2;
    Py_ssize_t r_right = ksize - 1 - r_left;
    int head = 0, tail = 0;
    for (Py_ssize_t i = 0; i < r_right && i < n; i++) {
        float val = in[i * stride];
        while (tail > head && (is_dilate ? in[dq[tail - 1] * stride] <= val : in[dq[tail - 1] * stride] >= val)) tail--;
        dq[tail++] = (int)i;
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        Py_ssize_t add = i + r_right;
        if (add < n) {
            float val = in[add * stride];
            while (tail > head && (is_dilate ? in[dq[tail - 1] * stride] <= val : in[dq[tail - 1] * stride] >= val)) tail--;
            dq[tail++] = (int)add;
        }
        Py_ssize_t drop = i - r_left;
        while (tail > head && dq[head] < drop) head++;
        out[i * stride] = in[dq[head] * stride];
    }
}

static PyObject *morph_rect_f32(PyObject *self, PyObject *args) {
    PyObject *src_obj, *dst_obj;
    Py_ssize_t kh, kw;
    int is_dilate, threads;
    if (!PyArg_ParseTuple(args, "OOnnii", &src_obj, &dst_obj, &kh, &kw, &is_dilate, &threads)) return NULL;
    Py_buffer src, dst;
    if (get_buffer(src_obj, &src, 0, 3, 4) < 0) return NULL;
    if (get_buffer(dst_obj, &dst, 1, 3, 4) < 0) { PyBuffer_Release(&src); return NULL; }
    Py_ssize_t h = src.shape[0], w = src.shape[1], ch = src.shape[2];
    if (dst.shape[0] != h || dst.shape[1] != w || dst.shape[2] != ch) {
        PyBuffer_Release(&src); PyBuffer_Release(&dst);
        PyErr_SetString(PyExc_ValueError, "shape mismatch in morph_rect_f32");
        return NULL;
    }
    float *tmp = (float *)malloc(sizeof(float) * (size_t)(h * w * ch));
    if (!tmp) { PyBuffer_Release(&src); PyBuffer_Release(&dst); return PyErr_NoMemory(); }
    const float *in = (const float *)src.buf;
    float *out = (float *)dst.buf;
    Py_ssize_t max_d = h > w ? h : w;
    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#pragma omp parallel
#endif
    {
        int *dq = (int *)malloc(sizeof(int) * (size_t)(max_d + 2));
        if (dq) {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (Py_ssize_t y = 0; y < h; y++) {
                for (Py_ssize_t c = 0; c < ch; c++) {
                    morph_1d(in + y * w * ch + c, w, ch, kw, is_dilate, tmp + y * w * ch + c, dq);
                }
            }
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (Py_ssize_t x = 0; x < w; x++) {
                for (Py_ssize_t c = 0; c < ch; c++) {
                    morph_1d(tmp + x * ch + c, h, w * ch, kh, is_dilate, out + x * ch + c, dq);
                }
            }
        }
        free(dq);
    }
    Py_END_ALLOW_THREADS
    free(tmp);
    PyBuffer_Release(&src); PyBuffer_Release(&dst);
    Py_RETURN_NONE;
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
    {"warp_u8", warp_u8, METH_VARARGS, NULL},
    {"crop_normalize", crop_normalize, METH_VARARGS, NULL},
    {"accumulate_banded", accumulate_banded, METH_VARARGS, NULL},
    {"solve_banded_spd", solve_banded_spd, METH_VARARGS, NULL},
    {"edt_nearest", edt_nearest, METH_VARARGS, NULL},
    {"resize_rgb", resize_rgb, METH_VARARGS, NULL},
    {"resize_f32", resize_f32, METH_VARARGS, NULL},
    {"remap_f32", remap_f32, METH_VARARGS, NULL},
    {"refiner_prep", refiner_prep, METH_VARARGS, NULL},
    {"refiner_compose", refiner_compose, METH_VARARGS, NULL},
    {"sep_conv_2d", sep_conv_2d, METH_VARARGS, NULL},
    {"binarize_open", binarize_open, METH_VARARGS, NULL},
    {"connected_glyphs", connected_glyphs, METH_VARARGS, NULL},
    {"morph_rect_f32", morph_rect_f32, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_native", NULL, -1, methods};

PyMODINIT_FUNC PyInit__native(void) {
    return PyModule_Create(&module);
}
