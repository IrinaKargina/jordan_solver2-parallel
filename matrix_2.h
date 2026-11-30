#ifndef MATRIX_2_H
#define MATRIX_2_H

#include <stdio.h>

double f(int k, int n, int i, int j);
void matr_form(double *a, int n, int k, int p);
int matr_file(double *a, int n, const char *filename);
void init_rhs(const double *a, double *b, int n, int p);
void print_matrix(const double *a, int l, int n, int m);

#endif
