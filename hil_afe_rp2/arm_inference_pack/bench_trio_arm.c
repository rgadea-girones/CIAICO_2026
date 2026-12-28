/*
 * bench_trio_arm.c — Verificacion bit-exacta + Benchmark de latencia (ms) del Trio Final CIAICO
 * ==============================================================================================
 * Compilar en Red Pitaya Gen 2 (ARMv7 Cortex-A9):
 *   gcc -O3 -std=c99 -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard -ffast-math bench_trio_arm.c -lm -o bench_trio_arm
 *
 * Compilar en PC (Linux / MinGW):
 *   gcc -O3 -std=c99 bench_trio_arm.c -lm -o bench_trio_arm
 */
#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "weights/resconv1d_weights.h"
#include "resconv1d_arm_infer.h"

#include "weights/bisweep_gru_weights.h"
#include "bisweep_gru_q88_arm_infer.h"

#include "weights/rbf_svm_weights.h"
#include "rbf_svm_arm_infer.h"

#include "weights/golden_vectors_arm.h"

static double now_ms(void) {
#if defined(CLOCK_MONOTONIC) && !defined(_WIN32)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#else
    return (double)clock() * 1000.0 / (double)CLOCKS_PER_SEC;
#endif
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static void print_latency_stats(const char *name, const double *lat_ms, int n_runs) {
    double *copy = (double *)malloc((size_t)n_runs * sizeof(double));
    double sum = 0.0;
    for (int i = 0; i < n_runs; ++i) {
        copy[i] = lat_ms[i];
        sum += lat_ms[i];
    }
    qsort(copy, (size_t)n_runs, sizeof(double), cmp_double);
    double mean = sum / (double)n_runs;
    double p50 = copy[n_runs / 2];
    double p99 = copy[(int)(n_runs * 0.99)];
    printf("  %-28s | mean = %6.3f ms | p50 = %6.3f ms | p99 = %6.3f ms\n", name, mean, p50, p99);
    free(copy);
}

int main(int argc, char **argv) {
    int n_runs = (argc > 1) ? atoi(argv[1]) : 500;
    if (n_runs < 10) n_runs = 10;

    printf("===========================================================================\n");
    printf("  PROYECTO CIAICO — VERIFICACION Y BENCHMARK ARM DEL TRIO FINAL (N=%d)\n", n_runs);
    printf("===========================================================================\n");

    /* 1) Verificacion numerica contra Golden Vectors generados en Python */
    int ok_rc = 0, ok_gru = 0, ok_svm = 0;
    float max_err_rc = 0.0f, max_err_svm = 0.0f;
    int max_err_gru_lsb = 0;

    for (int s = 0; s < GV_N_SAMPLES; ++s) {
        /* ResConv1D-LiteRT FP32 */
        float lg_rc[RESCONV1D_N_LOGITS];
        int p_rc = resconv1d_infer_scaled(GV_X_RC_SCALED + s * RESCONV1D_N_FREQS * RESCONV1D_C_IN, lg_rc);
        if (p_rc == GV_RC_PRED[s]) ok_rc++;
        for (int k = 0; k < RESCONV1D_N_LOGITS; ++k) {
            float e = fabsf(lg_rc[k] - GV_RC_LOGITS[s * RESCONV1D_N_LOGITS + k]);
            if (e > max_err_rc) max_err_rc = e;
        }

        /* BiSweep-GRU Q8.8 int16 */
        int16_t lg_gru[BISWEEP_N_LOGITS];
        int p_gru = bisweep_gru_q88_infer(GV_X_GRU_Q88 + s * 100 * 4, 100, lg_gru);
        if (p_gru == GV_GRU_PRED[s]) ok_gru++;
        for (int k = 0; k < BISWEEP_N_LOGITS; ++k) {
            int diff = abs((int)lg_gru[k] - (int)GV_GRU_LOGITS_Q88[s * BISWEEP_N_LOGITS + k]);
            if (diff > max_err_gru_lsb) max_err_gru_lsb = diff;
        }

        /* RBF-SVM compacto FP32 */
        float sc_svm[RBF_N_CLASSES];
        int p_svm = rbf_svm_infer_scaled(GV_X_SVM_SCALED + s * RBF_N_FREQS * RBF_C_IN, sc_svm);
        if (p_svm == GV_SVM_PRED[s]) ok_svm++;
        for (int k = 0; k < RBF_N_CLASSES; ++k) {
            float e = fabsf(sc_svm[k] - GV_SVM_SCORES[s * RBF_N_CLASSES + k]);
            if (e > max_err_svm) max_err_svm = e;
        }
    }

    printf("\n[1] PARIDAD NUMERICA VS PYTHON (Golden Vectors = %d):\n", GV_N_SAMPLES);
    printf("  ResConv1D-LiteRT (FP32)      | Coincidencia = %2d/%2d | max |err| = %.2e\n", ok_rc, GV_N_SAMPLES, max_err_rc);
    printf("  BiSweep-GRU (Q8.8 int16)     | Coincidencia = %2d/%2d | max |err| = %d LSB\n", ok_gru, GV_N_SAMPLES, max_err_gru_lsb);
    printf("  RBF-SVM Nystrom (FP32)       | Coincidencia = %2d/%2d | max |err| = %.2e\n", ok_svm, GV_N_SAMPLES, max_err_svm);

    /* 2) Benchmark de latencia */
    double *lat = (double *)malloc((size_t)n_runs * sizeof(double));
    volatile int sink = 0;

    printf("\n[2] LATENCIA DE INFERENCIA (batch = 1, 1 hilo):\n");

    /* Warmup + ResConv1D */
    float lg_rc[RESCONV1D_N_LOGITS];
    for (int i = 0; i < 10; ++i) sink += resconv1d_infer_scaled(GV_X_RC_SCALED, lg_rc);
    for (int i = 0; i < n_runs; ++i) {
        int s = i % GV_N_SAMPLES;
        double t0 = now_ms();
        sink += resconv1d_infer_scaled(GV_X_RC_SCALED + s * RESCONV1D_N_FREQS * RESCONV1D_C_IN, lg_rc);
        lat[i] = now_ms() - t0;
    }
    print_latency_stats("ResConv1D-LiteRT (FP32)", lat, n_runs);

    /* Warmup + BiSweep-GRU Q8.8 */
    int16_t lg_gru[BISWEEP_N_LOGITS];
    for (int i = 0; i < 10; ++i) sink += bisweep_gru_q88_infer(GV_X_GRU_Q88, 100, lg_gru);
    for (int i = 0; i < n_runs; ++i) {
        int s = i % GV_N_SAMPLES;
        double t0 = now_ms();
        sink += bisweep_gru_q88_infer(GV_X_GRU_Q88 + s * 100 * 4, 100, lg_gru);
        lat[i] = now_ms() - t0;
    }
    print_latency_stats("BiSweep-GRU (Q8.8 int16)", lat, n_runs);

    /* Warmup + RBF-SVM */
    float sc_svm[RBF_N_CLASSES];
    for (int i = 0; i < 10; ++i) sink += rbf_svm_infer_scaled(GV_X_SVM_SCALED, sc_svm);
    for (int i = 0; i < n_runs; ++i) {
        int s = i % GV_N_SAMPLES;
        double t0 = now_ms();
        sink += rbf_svm_infer_scaled(GV_X_SVM_SCALED + s * RBF_N_FREQS * RBF_C_IN, sc_svm);
        lat[i] = now_ms() - t0;
    }
    print_latency_stats("RBF-SVM Nystrom (FP32)", lat, n_runs);

    free(lat);
    printf("===========================================================================\n");
    (void)sink;
    return (ok_rc == GV_N_SAMPLES && ok_gru == GV_N_SAMPLES && ok_svm == GV_N_SAMPLES && max_err_rc < 1e-4f && max_err_gru_lsb <= 1 && max_err_svm < 1e-4f) ? 0 : 1;
}
