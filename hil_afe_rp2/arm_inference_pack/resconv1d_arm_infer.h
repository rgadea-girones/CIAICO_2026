/*
 * resconv1d_arm_infer.h — Motor de inferencia C99 puro para ResConv1D-LiteRT (BN fusionado, ReLU)
 * ===============================================================================================
 * Proyecto CIAICO — Red Pitaya Gen 2 (ARM Cortex-A9 @ 667 MHz, NEON SIMD, 0 dependencias externas)
 *
 * Uso:
 *   #include "resconv1d_arm_fp32_<tag>.h"
 *   #include "resconv1d_arm_infer.h"
 *
 *   float x_raw[RESCONV1D_N_FREQS * RESCONV1D_C_IN]; // [F, C] orden fila (log10|Z|, phase, cos, sin)
 *   float logits[RESCONV1D_N_LOGITS];
 *   int pred = resconv1d_infer_raw(x_raw, logits);
 */
#pragma once

#include <stddef.h>

static inline float rc1d_relu(float v) {
    return v > 0.0f ? v : 0.0f;
}

static void rc1d_conv1d_same(
    const float *in_cl,   /* [C_in, L] */
    int c_in,
    int L,
    const float *w_oik,   /* [C_out, C_in, K] */
    const float *b_o,     /* [C_out] */
    int c_out,
    int K,
    int dilation,
    int apply_relu,
    float *out_cl         /* [C_out, L] */
) {
    const int pad = dilation * (K - 1) / 2;
    for (int oc = 0; oc < c_out; ++oc) {
        float *dst = out_cl + (size_t)oc * (size_t)L;
        const float bias = b_o[oc];
        for (int t = 0; t < L; ++t) {
            dst[t] = bias;
        }
        const float *w_oc = w_oik + (size_t)oc * (size_t)(c_in * K);
        for (int ic = 0; ic < c_in; ++ic) {
            const float *src = in_cl + (size_t)ic * (size_t)L;
            const float *w_k = w_oc + (size_t)ic * (size_t)K;
            for (int k = 0; k < K; ++k) {
                const float wk = w_k[k];
                const int shift = k * dilation - pad;
                int t_start = shift < 0 ? -shift : 0;
                int t_end = L - (shift > 0 ? shift : 0);
                for (int t = t_start; t < t_end; ++t) {
                    dst[t] += wk * src[t + shift];
                }
            }
        }
        if (apply_relu) {
            for (int t = 0; t < L; ++t) {
                dst[t] = rc1d_relu(dst[t]);
            }
        }
    }
}

static void rc1d_resblock(
    float *x_cl,          /* [CH, L] entrada y salida in-place */
    float *tmp1_cl,       /* [CH, L] buffer temporal */
    float *tmp2_cl,       /* [CH, L] buffer temporal */
    const float *w1, const float *b1,
    const float *w2, const float *b2,
    int dilation
) {
    const int ch = RESCONV1D_CH;
    const int L = RESCONV1D_N_FREQS;
    rc1d_conv1d_same(x_cl, ch, L, w1, b1, ch, 3, dilation, 1, tmp1_cl);
    rc1d_conv1d_same(tmp1_cl, ch, L, w2, b2, ch, 3, dilation, 0, tmp2_cl);
    const int total = ch * L;
    for (int i = 0; i < total; ++i) {
        x_cl[i] = rc1d_relu(x_cl[i] + tmp2_cl[i]);
    }
}

/* Inferencia sobre tensor YA estandarizado x_scaled_fc [F, C_in] */
static int resconv1d_infer_scaled(const float *x_scaled_fc, float *logits_out) {
    const int F = RESCONV1D_N_FREQS;
    const int C = RESCONV1D_C_IN;
    const int CH = RESCONV1D_CH;

    float x_cf[RESCONV1D_C_IN * RESCONV1D_N_FREQS];
    float h_cl[RESCONV1D_CH * RESCONV1D_N_FREQS];
    float tmp1[RESCONV1D_CH * RESCONV1D_N_FREQS];
    float tmp2[RESCONV1D_CH * RESCONV1D_N_FREQS];

    /* Transponer [F, C] -> [C, F] */
    for (int t = 0; t < F; ++t) {
        for (int c = 0; c < C; ++c) {
            x_cf[c * F + t] = x_scaled_fc[t * C + c];
        }
    }

    /* Stem Conv1D k=5 + ReLU */
    rc1d_conv1d_same(x_cf, C, F, RESCONV1D_STEM_W, RESCONV1D_STEM_B, CH, 5, 1, 1, h_cl);

    /* 4 Bloques Residuales Dilatados (d = 1, 2, 4, 8) */
    rc1d_resblock(h_cl, tmp1, tmp2, RESCONV1D_B1_C1_W, RESCONV1D_B1_C1_B, RESCONV1D_B1_C2_W, RESCONV1D_B1_C2_B, 1);
    rc1d_resblock(h_cl, tmp1, tmp2, RESCONV1D_B2_C1_W, RESCONV1D_B2_C1_B, RESCONV1D_B2_C2_W, RESCONV1D_B2_C2_B, 2);
    rc1d_resblock(h_cl, tmp1, tmp2, RESCONV1D_B3_C1_W, RESCONV1D_B3_C1_B, RESCONV1D_B3_C2_W, RESCONV1D_B3_C2_B, 4);
    rc1d_resblock(h_cl, tmp1, tmp2, RESCONV1D_B4_C1_W, RESCONV1D_B4_C1_B, RESCONV1D_B4_C2_W, RESCONV1D_B4_C2_B, 8);

    /* Global AvgPool + Global MaxPool -> [2*CH] */
    float feat[2 * RESCONV1D_CH];
    const float inv_f = 1.0f / (float)F;
    for (int c = 0; c < CH; ++c) {
        const float *row = h_cl + c * F;
        float sum = 0.0f;
        float mx = row[0];
        for (int t = 0; t < F; ++t) {
            float v = row[t];
            sum += v;
            if (v > mx) mx = v;
        }
        feat[c] = sum * inv_f;
        feat[CH + c] = mx;
    }

    /* Head FC: Linear(2*CH -> 16) + ReLU */
    float z[16];
    for (int i = 0; i < 16; ++i) {
        const float *w_row = RESCONV1D_HEAD_FC_W + i * (2 * CH);
        float acc = RESCONV1D_HEAD_FC_B[i];
        for (int j = 0; j < 2 * CH; ++j) {
            acc += w_row[j] * feat[j];
        }
        z[i] = rc1d_relu(acc);
    }

#if RESCONV1D_IS_CORAL
    /* CORAL: 1 solo producto escalar g(x) + K-1 comparadores de umbrales ordenados */
    float score = 0.0f;
    for (int j = 0; j < 16; ++j) {
        score += RESCONV1D_CLASSIFIER_W[j] * z[j];
    }
    int pred = 0;
    for (int k = 0; k < RESCONV1D_N_LOGITS; ++k) {
        float lg = score - RESCONV1D_CORAL_THRESHOLDS[k];
        if (logits_out) logits_out[k] = lg;
        if (lg > 0.0f) pred += 1;
    }
    return pred;
#else
    /* Softmax: K productos escalares + argmax */
    int best_c = 0;
    float best_v = -1e30f;
    for (int c = 0; c < RESCONV1D_N_CLASSES; ++c) {
        const float *w_row = RESCONV1D_CLASSIFIER_W + c * 16;
        float acc = RESCONV1D_CLASSIFIER_B[c];
        for (int j = 0; j < 16; ++j) {
            acc += w_row[j] * z[j];
        }
        if (logits_out) logits_out[c] = acc;
        if (acc > best_v) {
            best_v = acc;
            best_c = c;
        }
    }
    return best_c;
#endif
}

/* Inferencia directa sobre features crudas [F, C_in] aplicando StandardScaler integrado */
static inline int resconv1d_infer_raw(const float *x_raw_fc, float *logits_out) {
    float x_sc[RESCONV1D_N_FREQS * RESCONV1D_C_IN];
    for (int t = 0; t < RESCONV1D_N_FREQS; ++t) {
        for (int c = 0; c < RESCONV1D_C_IN; ++c) {
            int idx = t * RESCONV1D_C_IN + c;
            x_sc[idx] = (x_raw_fc[idx] - RESCONV1D_SCALER_MEAN[c]) * RESCONV1D_SCALER_INV_STD[c];
        }
    }
    return resconv1d_infer_scaled(x_sc, logits_out);
}
