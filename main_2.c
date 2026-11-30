#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include "matrix_2.h"
#include "solve_2.h"

double calc_residual(const double *a, const double *b, const double *x, int n, int p);
double calc_error(const double *x, int n, int p);

// Структуры для параллельного подсчета невязки и погрешности
typedef struct {
    const double *a;
    const double *b;
    const double *x;
    int n;
    int p;
    int tid;
    double res_norm_part;
    double b_norm_part;
} ResData;

typedef struct {
    const double *x;
    int n;
    int p;
    int tid;
    double err_sq_part;
} ErrData;

static double get_wall_time(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

// Поточная функция для невязки 
static void *res_worker(void *arg) {
    ResData *data;
    int n, p, tid, i, j;
    int row_start, row_end;
    double local_res, local_b, ax_i, diff;
    const double *a, *b, *x;

    data = (ResData *)arg;
    n = data->n;
    p = data->p;
    tid = data->tid;
    a = data->a;
    b = data->b;
    x = data->x;

    row_start = (n * tid) / p;
    row_end = (n * (tid + 1)) / p;

    local_res = 0.0;
    local_b = 0.0;

    for (i = row_start; i < row_end; i++) {
        ax_i = 0.0;
        for (j = 0; j < n; j++) {
            ax_i += a[i * n + j] * x[j];
        }
        diff = ax_i - b[i];
        local_res += diff * diff;
        local_b += b[i] * b[i];
    }

    data->res_norm_part = local_res;
    data->b_norm_part = local_b;

    return NULL;
}

double calc_residual(const double *a, const double *b, const double *x, int n, int p) {
    int i;
    double total_res, total_b;
    pthread_t *threads;
    ResData *tdata;

    threads = (pthread_t *)malloc((size_t)p * sizeof(pthread_t));
    tdata = (ResData *)malloc((size_t)p * sizeof(ResData));

    for (i = 0; i < p; i++) {
        tdata[i].a = a;
        tdata[i].b = b;
        tdata[i].x = x;
        tdata[i].n = n;
        tdata[i].p = p;
        tdata[i].tid = i;
        pthread_create(&threads[i], NULL, res_worker, &tdata[i]);
    }

    total_res = 0.0;
    total_b = 0.0;

    for (i = 0; i < p; i++) {
        pthread_join(threads[i], NULL);
        total_res += tdata[i].res_norm_part;
        total_b += tdata[i].b_norm_part;
    }

    free(threads);
    free(tdata);

    return (total_b > 0.0) ? sqrt(total_res) / sqrt(total_b) : sqrt(total_res);
}

// Поточная функция для погрешности 
static void *err_worker(void *arg) {
    ErrData *data;
    int n, p, tid, i;
    int row_start, row_end;
    double local_err, exact, diff;
    const double *x;

    data = (ErrData *)arg;
    n = data->n;
    p = data->p;
    tid = data->tid;
    x = data->x;

    row_start = (n * tid) / p;
    row_end = (n * (tid + 1)) / p;

    local_err = 0.0;

    for (i = row_start; i < row_end; i++) {
        exact = (i % 2 == 0) ? 1.0 : 0.0;
        diff = x[i] - exact;
        local_err += diff * diff;
    }

    data->err_sq_part = local_err;

    return NULL;
}

double calc_error(const double *x, int n, int p) {
    int i;
    double total_err;
    pthread_t *threads;
    ErrData *tdata;

    threads = (pthread_t *)malloc((size_t)p * sizeof(pthread_t));
    tdata = (ErrData *)malloc((size_t)p * sizeof(ErrData));

    for (i = 0; i < p; i++) {
        tdata[i].x = x;
        tdata[i].n = n;
        tdata[i].p = p;
        tdata[i].tid = i;
        pthread_create(&threads[i], NULL, err_worker, &tdata[i]);
    }

    total_err = 0.0;

    for (i = 0; i < p; i++) {
        pthread_join(threads[i], NULL);
        total_err += tdata[i].err_sq_part;
    }

    free(threads);
    free(tdata);

    return sqrt(total_err);
}

int main(int argc, char *argv[]) {
    int n, m, k, p, i, err, flag;
    double *a;
    double *a_orig;
    double *b;
    double *b_orig;
    double *x;
    double start_time;
    double end_time;
    double elapsed_time;
    double residual;
    double error;
    double t_start, t_end, t_res;
    double err_start, err_end, err_res;

    if (argc < 5) {
        printf("Usage: %s n m k p [filename]\n", argv[0]);
        printf("  p - number of threads (>= 1)\n");
        return 1;
    }

    n = atoi(argv[1]);
    m = atoi(argv[2]);
    k = atoi(argv[3]);
    p = atoi(argv[4]);

    if (n <= 0 || m < 0 || k < 0 || k > 4 || p <= 0) {
        printf("Error: Invalid arguments\n");
        return 1;
    }

    if (k == 0 && argc < 6) {
        printf("Error: Filename required for k = 0\n");
        return 1;
    }

    if (argc > 5 && k != 0) {
        printf("Error: File specified, but k != 0\n");
        return 1;
    }

    a = (double *)malloc((size_t)n * n * sizeof(double));
    a_orig = (double *)malloc((size_t)n * n * sizeof(double));
    b = (double *)malloc((size_t)n * sizeof(double));
    b_orig = (double *)malloc((size_t)n * sizeof(double));
    x = (double *)malloc((size_t)n * sizeof(double));

    if (!a || !a_orig || !b || !b_orig || !x) {
        printf("Error: Memory allocation failed\n");
        free(a); free(a_orig); free(b); free(b_orig); free(x);
        return 2;
    }

    // Параллельная генерация матрицы или чтение из файла 
    if (k > 0) {
        matr_form(a, n, k, p);
    } else {
        err = matr_file(a, n, argv[5]);
        if (err == -1) {
            printf("Error: Cannot open file '%s'\n", argv[5]);
            free(a); free(a_orig); free(b); free(b_orig); free(x);
            return 3;
        } else if (err == -2) {
            printf("Error: File '%s' corrupted or incomplete\n", argv[5]);
            free(a); free(a_orig); free(b); free(b_orig); free(x);
            return 4;
        }
    }

    // Параллельное построение вектора правой части
    init_rhs(a, b, n, p);

    for (i = 0; i < n * n; i++) {
        a_orig[i] = a[i];
    }
    for (i = 0; i < n; i++) {
        b_orig[i] = b[i];
    }

    printf("Initial Matrix A:\n");
    print_matrix(a, n, n, m);
    printf("Initial Right-Hand Side b:\n");
    print_matrix(b, 1, n, m);

    // Параллельное решение СЛАУ
    start_time = get_wall_time();
    flag = solve(n, a, b, x, p);
    end_time = get_wall_time();

    if (flag != 0) {
        printf("Error: Matrix is singular\n");
        free(a); free(a_orig); free(b); free(b_orig); free(x);
        return 5;
    }

    elapsed_time = end_time - start_time;

    printf("\nSolution x:\n");
    print_matrix(x, 1, n, m);
    printf("\n");

    t_start = get_wall_time();
    residual = calc_residual(a_orig, b_orig, x, n, p);
    t_end = get_wall_time();
    
    t_res = t_end - t_start;
    
    err_start = get_wall_time();
    error = calc_error(x, n, p);
    err_end = get_wall_time();
    
    err_res = err_end - err_start;

    printf("Residual norm ||Ax - b|| / ||b|| : %10.3e\n", residual);
    printf("Error norm ||x - x_exact||       : %10.3e\n", error);
    printf("Elapsed time (%d threads)        : %.2f seconds\n", p, elapsed_time);
    
    printf("Residual time (%d threads)   : %.4f seconds\n", p, t_res);
    printf("Error time (%d threads)        : %.4f seconds\n", p, err_res);

    free(a);
    free(a_orig);
    free(b);
    free(b_orig);
    free(x);

    return 0;
}
