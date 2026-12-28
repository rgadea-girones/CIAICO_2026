/*
 * rbf_svm_arm_infer.h — Motor C99 puro para RBF-Kernel SVM / Nystrom compacto en ARM Cortex-A9
 * ============================================================================================
 * Proyecto CIAICO — Rama Machine Learning clasico (no neuronal), < 0.5 ms con ~150 prototipos.
 *
 * Uso:
 *   #include "rbf_svm_arm_fp32_<tag>.h"
 *   #include "rbf_svm_arm_infer.h"
 */
#pragma once

#include <math.h>

static int rbf_svm_infer_scaled(const float *x_scaled_fc, float *scores_out) {
    const int bins = RBF_N_BINS;
    const int C = RBF_C_IN;
    const int step = RBF_N_FREQS / bins;
    const float inv_step = 1.0f / (float)step;
    float feat[RBF_FEAT_DIM];

    /* Promediar en RBF_N_BINS bandas -> vector compacto de 100 features */
    for (int b = 0; b < bins; ++b) {
        for (int c = 0; c < C; ++c) {
            float acc = 0.0f;
            for (int s = 0; s < step; ++s) {
                acc += x_scaled_fc[(b * step + s) * C + c];
            }
            feat[b * C + c] = acc * inv_step;
        }
    }

    float scores[RBF_N_CLASSES];
    for (int c = 0; c < RBF_N_CLASSES; ++c) scores[c] = 0.0f;

    for (int m = 0; m < RBF_N_PROTO; ++m) {
        const float *p = RBF_PROTOS + m * RBF_FEAT_DIM;
        float dist2 = 0.0f;
        for (int d = 0; d < RBF_FEAT_DIM; ++d) {
            float diff = feat[d] - p[d];
            dist2 += diff * diff;
        }
        float k_val = expf(-RBF_GAMMA * dist2);
        const float *a = RBF_ALPHA + m * RBF_N_CLASSES;
        for (int c = 0; c < RBF_N_CLASSES; ++c) {
            scores[c] += k_val * a[c];
        }
    }

    int best_c = 0;
    for (int c = 0; c < RBF_N_CLASSES; ++c) {
        if (scores_out) scores_out[c] = scores[c];
        if (scores[c] > scores[best_c]) best_c = c;
    }
    return best_c;
}
