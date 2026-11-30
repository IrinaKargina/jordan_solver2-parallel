#define _GNU_SOURCE
#include "solve_2.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <pthread.h>

#define EPS 1e-15
#define MAX_B 32
#define NB 128

typedef struct {
    int n;
    int p;
    int tid;
    int block_size;
    double *a;
    double *b;
    double *work_panel;
    int *pivots;
    int *error_code;
    pthread_barrier_t *barrier;
} ThreadData;

static void update_row_range(int r_start, int r_end, int k0, int k1, int n,
                             double *a, double *b) {
    int i, j, s, jb, je;
    int bw;
    double sum_b;
    double * __restrict__ r0;
    double * __restrict__ r1;
    double * __restrict__ r2;
    double * __restrict__ r3;
    const double * __restrict__ ap0;
    const double * __restrict__ ap1;
    const double * __restrict__ ap2;
    const double * __restrict__ ap3;
    const double * __restrict__ p0;
    const double * __restrict__ p1;
    const double * __restrict__ p2;
    const double * __restrict__ p3;
    const double * __restrict__ b_p;
    double a00, a01, a02, a03;
    double a10, a11, a12, a13;
    double a20, a21, a22, a23;
    double a30, a31, a32, a33;
    double pv0, pv1, pv2, pv3;

    bw = k1 - k0;
    b_p = b + k0;

    for (i = r_start; i < r_end; i++) {
        ap0 = a + (size_t)i * n + k0;
        sum_b = 0.0;
        for (s = 0; s < bw; s++) {
            sum_b += ap0[s] * b_p[s];
        }
        b[i] -= sum_b;
    }

    if (k1 >= n) {
        return;
    }

    for (jb = k1; jb < n; jb += NB) {
        je = (jb + NB < n) ? (jb + NB) : n;

        // Основной цикл по 4 строки одновременно + по 4 столбца 
        for (i = r_start; i + 3 < r_end; i += 4) {
            r0 = a + (size_t)(i + 0) * n;
            r1 = a + (size_t)(i + 1) * n;
            r2 = a + (size_t)(i + 2) * n;
            r3 = a + (size_t)(i + 3) * n;

            ap0 = r0 + k0;
            ap1 = r1 + k0;
            ap2 = r2 + k0;
            ap3 = r3 + k0;

            for (s = 0; s + 3 < bw; s += 4) {
                a00 = ap0[s + 0]; a01 = ap0[s + 1]; a02 = ap0[s + 2]; a03 = ap0[s + 3];
                a10 = ap1[s + 0]; a11 = ap1[s + 1]; a12 = ap1[s + 2]; a13 = ap1[s + 3];
                a20 = ap2[s + 0]; a21 = ap2[s + 1]; a22 = ap2[s + 2]; a23 = ap2[s + 3];
                a30 = ap3[s + 0]; a31 = ap3[s + 1]; a32 = ap3[s + 2]; a33 = ap3[s + 3];

                p0 = a + (size_t)(k0 + s + 0) * n;
                p1 = a + (size_t)(k0 + s + 1) * n;
                p2 = a + (size_t)(k0 + s + 2) * n;
                p3 = a + (size_t)(k0 + s + 3) * n;

                #pragma GCC ivdep //элементы r0 ... r3 и р0...р3 не мешают друг другу
                for (j = jb; j < je; j++) { //обновление строк
                    pv0 = p0[j];
                    pv1 = p1[j];
                    pv2 = p2[j];
                    pv3 = p3[j];

                    r0[j] -= a00 * pv0 + a01 * pv1 + a02 * pv2 + a03 * pv3;
                    r1[j] -= a10 * pv0 + a11 * pv1 + a12 * pv2 + a13 * pv3;
                    r2[j] -= a20 * pv0 + a21 * pv1 + a22 * pv2 + a23 * pv3;
                    r3[j] -= a30 * pv0 + a31 * pv1 + a32 * pv2 + a33 * pv3;
                }
            }

            for (; s < bw; s++) {
                a00 = ap0[s];
                a10 = ap1[s];
                a20 = ap2[s];
                a30 = ap3[s];
                p0 = a + (size_t)(k0 + s) * n;

                #pragma GCC ivdep
                for (j = jb; j < je; j++) {
                    pv0 = p0[j];
                    r0[j] -= a00 * pv0;
                    r1[j] -= a10 * pv0;
                    r2[j] -= a20 * pv0;
                    r3[j] -= a30 * pv0;
                }
            }
        }

        // Хвост строк (< 4)
        for (; i < r_end; i++) {
            r0 = a + (size_t)i * n;
            ap0 = r0 + k0;

            for (s = 0; s + 3 < bw; s += 4) {
                a00 = ap0[s + 0]; a01 = ap0[s + 1]; a02 = ap0[s + 2]; a03 = ap0[s + 3];
                p0 = a + (size_t)(k0 + s + 0) * n;
                p1 = a + (size_t)(k0 + s + 1) * n;
                p2 = a + (size_t)(k0 + s + 2) * n;
                p3 = a + (size_t)(k0 + s + 3) * n;

                #pragma GCC ivdep
                for (j = jb; j < je; j++) {
                    r0[j] -= a00 * p0[j] + a01 * p1[j] + a02 * p2[j] + a03 * p3[j];
                }
            }

            for (; s < bw; s++) {
                a00 = ap0[s];
                p0 = a + (size_t)(k0 + s) * n;

                #pragma GCC ivdep
                for (j = jb; j < je; j++) {
                    r0[j] -= a00 * p0[j];
                }
            }
        }
    }
}

static void *thread_worker(void *arg) {
    ThreadData *data;
    int n, p, tid, block_size;
    double *a, *b, *w;
    int *pivots;
    pthread_barrier_t *barrier;
    double local_p1[MAX_B * MAX_B];
    int k0, k1, bw, rows_w;
    int r, c, s, j, max_r, r1, r2;
    int total_cols, rem_cols, rem_rows;
    int col_start, col_end, idx_start, idx_end;
    int seg_start, seg_end;
    double max_val, cur_val, tmp, inv_z, mult, weight;
    double * __restrict__ row_s;
    double * __restrict__ row_r;

    data = (ThreadData *)arg;
    n = data->n;
    p = data->p;
    tid = data->tid;
    block_size = data->block_size;
    a = data->a;
    b = data->b;
    w = data->work_panel;
    pivots = data->pivots;
    barrier = data->barrier;

    for (k0 = 0; k0 < n; k0 += block_size) {
        k1 = (k0 + block_size < n) ? (k0 + block_size) : n;
        bw = k1 - k0;
        rows_w = n - k0;

        // поиск ведущих элементов для  [k0, k1) (только нить 0) 
        if (tid == 0) {
            for (r = 0; r < rows_w; r++) {
                for (c = 0; c < bw; c++) {
                    w[(size_t)r * bw + c] = a[(size_t)(k0 + r) * n + (k0 + c)];
                }
            }

            for (s = 0; s < bw; s++) {
                max_r = s;
                max_val = fabs(w[(size_t)s * bw + s]);

                for (r = s + 1; r < rows_w; r++) {
                    cur_val = fabs(w[(size_t)r * bw + s]);
                    if (cur_val > max_val) {
                        max_val = cur_val;
                        max_r = r;
                    }
                }

                if (max_val < EPS) {
                    *(data->error_code) = -1;
                    break;
                }

                pivots[s] = k0 + max_r;

                if (max_r != s) {
                    for (c = s; c < bw; c++) {
                        tmp = w[(size_t)s * bw + c];
                        w[(size_t)s * bw + c] = w[(size_t)max_r * bw + c];
                        w[(size_t)max_r * bw + c] = tmp;
                    }
                }

                inv_z = 1.0 / w[(size_t)s * bw + s];
                for (r = s + 1; r < rows_w; r++) {
                    mult = w[(size_t)r * bw + s] * inv_z;
                    for (c = s + 1; c < bw; c++) {
                        w[(size_t)r * bw + c] -= mult * w[(size_t)s * bw + c];
                    }
                }
            }
        }

        pthread_barrier_wait(barrier);

        if (*(data->error_code) != 0) {
            return NULL;
        }

        // параллельная перестановка строк по столбцам [k0, n)
        total_cols = n - k0;
        col_start = k0 + (int)(((long)total_cols * tid) / p);
        col_end = k0 + (int)(((long)total_cols * (tid + 1)) / p);

        if (col_start < col_end) {
            for (s = 0; s < bw; s++) {
                r1 = k0 + s;
                r2 = pivots[s];
                if (r1 != r2) {
                    row_s = a + (size_t)r1 * n;
                    row_r = a + (size_t)r2 * n;
                    for (j = col_start; j < col_end; j++) {
                        tmp = row_s[j];
                        row_s[j] = row_r[j];
                        row_r[j] = tmp;
                    }
                }
            }
        }

        if (tid == 0) {
            for (s = 0; s < bw; s++) {
                r1 = k0 + s;
                r2 = pivots[s];
                if (r1 != r2) {
                    tmp = b[r1];
                    b[r1] = b[r2];
                    b[r2] = tmp;
                }
            }
        }

        pthread_barrier_wait(barrier);

        // параллельный метод Жордана на полосе из bw строк [k0, k1)
        rem_cols = n - k1;
        col_start = k1 + (int)(((long)rem_cols * tid) / p);
        col_end = k1 + (int)(((long)rem_cols * (tid + 1)) / p);

        if (col_start < col_end || tid == 0) {
            for (r = 0; r < bw; r++) {
                for (c = 0; c < bw; c++) {
                    local_p1[r * bw + c] = a[(size_t)(k0 + r) * n + (k0 + c)];
                }
            }

            for (s = 0; s < bw; s++) {
                inv_z = 1.0 / local_p1[s * bw + s];
                row_s = a + (size_t)(k0 + s) * n;

                for (c = s + 1; c < bw; c++) {
                    local_p1[s * bw + c] *= inv_z;
                }
                #pragma GCC ivdep
                for (j = col_start; j < col_end; j++) {
                    row_s[j] *= inv_z;
                }
                if (tid == 0) {
                    b[k0 + s] *= inv_z;
                }

                for (r = 0; r < bw; r++) {
                    if (r == s) {
                        continue;
                    }
                    weight = local_p1[r * bw + s];
                    row_r = a + (size_t)(k0 + r) * n;

                    for (c = s + 1; c < bw; c++) {
                        local_p1[r * bw + c] -= weight * local_p1[s * bw + c];
                    }
                    #pragma GCC ivdep
                    for (j = col_start; j < col_end; j++) {
                        row_r[j] -= weight * row_s[j];
                    }
                    if (tid == 0) {
                        b[k0 + r] -= weight * b[k0 + s];
                    }
                }
            }
        }

        pthread_barrier_wait(barrier);

        // параллельное обновление всех остальных строк [0, k0) и [k1, n)
        rem_rows = n - bw;
        if (rem_rows > 0) {
            idx_start = (int)(((long)rem_rows * tid) / p);
            idx_end = (int)(((long)rem_rows * (tid + 1)) / p);

            // Верхний блок строк: [0, k0)
            if (idx_start < k0) {
                seg_start = idx_start;
                seg_end = (idx_end < k0) ? idx_end : k0;
                update_row_range(seg_start, seg_end, k0, k1, n, a, b);
            }

            // Нижний блок строк: [k1, n) 
            if (idx_end > k0) {
                seg_start = ((idx_start > k0) ? idx_start : k0) + bw;
                seg_end = idx_end + bw;
                update_row_range(seg_start, seg_end, k0, k1, n, a, b);
            }
        }

        pthread_barrier_wait(barrier);
    }

    return NULL;
}

int solve(int n, double *a, double *b, double *x, int num_threads) {
    int i;
    int block_size;
    int error_code;
    double *work_panel;
    int *pivots;
    pthread_t *threads;
    ThreadData *tdata;
    pthread_barrier_t barrier;

    error_code = 0;

    if (num_threads > n) {
        num_threads = n;
    }
    if (num_threads < 1) {
        num_threads = 1;
    }

    block_size = MAX_B;
    if (n < 256) {
        block_size = 16;
    }
    if (n < 64) {
        block_size = 8;
    }
    if (block_size > n) {
        block_size = n;
    }

    threads = (pthread_t *)malloc((size_t)num_threads * sizeof(pthread_t));
    tdata = (ThreadData *)malloc((size_t)num_threads * sizeof(ThreadData));
    work_panel = (double *)malloc((size_t)n * block_size * sizeof(double));
    pivots = (int *)malloc((size_t)block_size * sizeof(int));

    if (!threads || !tdata || !work_panel || !pivots) {
        free(threads);
        free(tdata);
        free(work_panel);
        free(pivots);
        return -1;
    }

    pthread_barrier_init(&barrier, NULL, (unsigned int)num_threads);

    for (i = 0; i < num_threads; i++) {
        tdata[i].n = n;
        tdata[i].p = num_threads;
        tdata[i].tid = i;
        tdata[i].block_size = block_size;
        tdata[i].a = a;
        tdata[i].b = b;
        tdata[i].work_panel = work_panel;
        tdata[i].pivots = pivots;
        tdata[i].error_code = &error_code;
        tdata[i].barrier = &barrier;

        pthread_create(&threads[i], NULL, thread_worker, &tdata[i]);
    }

    for (i = 0; i < num_threads; i++) {
        pthread_join(threads[i], NULL);
    }

    pthread_barrier_destroy(&barrier);
    free(threads);
    free(tdata);
    free(work_panel);
    free(pivots);

    if (error_code != 0) {
        return -1;
    }

    for (i = 0; i < n; i++) {
        x[i] = b[i];
    }

    return 0;
}
