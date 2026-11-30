#include "matrix_2.h"
#include <math.h>
#include <stdlib.h>
#include <pthread.h>

typedef struct {
    double *a;
    int n;
    int k;
    int p;
    int tid;
} MatrData;

typedef struct {
    const double *a;
    double *b;
    int n;
    int p;
    int tid;
} RhsData;

double f(int k, int n, int i, int j) {
    switch (k) {
        case 1:
            return (double)(n - (i > j ? i : j) + 1);
        case 2:
            return (double)(i > j ? i : j);
        case 3:
            return (double)(i > j ? (i - j) : (j - i));
        case 4:
            return 1.0 / (double)(i + j - 1);
        default:
            return 0.0;
    }
}

static void *matr_worker(void *arg) {
    MatrData *data;
    int n, k, p, tid, i, j;
    int row_start, row_end;
    double *a;

    data = (MatrData *)arg;
    a = data->a;
    n = data->n;
    k = data->k;
    p = data->p;
    tid = data->tid;

    row_start = (n * tid) / p;
    row_end = (n * (tid + 1)) / p;

    for (i = row_start; i < row_end; i++) {
        for (j = 0; j < n; j++) {
            a[i * n + j] = f(k, n, i + 1, j + 1);
        }
    }

    return NULL;
}

void matr_form(double *a, int n, int k, int p) {
    int i;
    pthread_t *threads;
    MatrData *tdata;

    threads = (pthread_t *)malloc((size_t)p * sizeof(pthread_t));
    tdata = (MatrData *)malloc((size_t)p * sizeof(MatrData));

    for (i = 0; i < p; i++) {
        tdata[i].a = a;
        tdata[i].n = n;
        tdata[i].k = k;
        tdata[i].p = p;
        tdata[i].tid = i;
        pthread_create(&threads[i], NULL, matr_worker, &tdata[i]);
    }

    for (i = 0; i < p; i++) {
        pthread_join(threads[i], NULL);
    }

    free(threads);
    free(tdata);
}

int matr_file(double *a, int n, const char *file) {
    int i, j;
    FILE *fp;

    fp = fopen(file, "r");
    if (!fp) {
        return -1;
    }

    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            if (fscanf(fp, "%lf", &a[i * n + j]) != 1) {
                fclose(fp);
                return -2;
            }
        }
    }

    fclose(fp);
    return 0;
}

static void *rhs_worker(void *arg) {
    RhsData *data;
    int n, p, tid, i, j;
    int row_start, row_end;
    const double *a;
    double *b;

    data = (RhsData *)arg;
    a = data->a;
    b = data->b;
    n = data->n;
    p = data->p;
    tid = data->tid;

    row_start = (n * tid) / p;
    row_end = (n * (tid + 1)) / p;

    for (i = row_start; i < row_end; i++) {
        b[i] = 0.0;
        for (j = 0; j < n; j += 2) {
            b[i] += a[i * n + j];
        }
    }

    return NULL;
}

void init_rhs(const double *a, double *b, int n, int p) {
    int i;
    pthread_t *threads;
    RhsData *tdata;

    threads = (pthread_t *)malloc((size_t)p * sizeof(pthread_t));
    tdata = (RhsData *)malloc((size_t)p * sizeof(RhsData));

    for (i = 0; i < p; i++) {
        tdata[i].a = a;
        tdata[i].b = b;
        tdata[i].n = n;
        tdata[i].p = p;
        tdata[i].tid = i;
        pthread_create(&threads[i], NULL, rhs_worker, &tdata[i]);
    }

    for (i = 0; i < p; i++) {
        pthread_join(threads[i], NULL);
    }

    free(threads);
    free(tdata);
}

void print_matrix(const double *a, int l, int n, int m) {
    int am_rows, am_cols, i, j;

    am_rows = (l < m) ? l : m;
    am_cols = (n < m) ? n : m;

    for (i = 0; i < am_rows; i++) {
        for (j = 0; j < am_cols; j++) {
            printf(" %10.3e", a[i * n + j]);
        }
        printf("\n");
    }
}
