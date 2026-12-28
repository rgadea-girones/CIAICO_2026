/*
 * bisweep_gru_q88_arm_infer.h — Motor C99 bit-accurate Q8.8 (int16_t + LUT 512) para BiSweep-GRU
 * ==============================================================================================
 * Proyecto CIAICO — Identico bit-a-bit a `verificar_cuantizacion_q88_bisweep_gru.py` y RTL FPGA.
 * Soporta tanto cabeza Softmax (`BISWEEP_IS_CORAL == 0`) como Ordinal CORAL (`BISWEEP_IS_CORAL == 1`).
 *
 * Uso:
 *   #include "bisweep_gru_Q88_<tag>.h"
 *   #include "bisweep_gru_q88_arm_infer.h"
 *
 *   int16_t x_q88[100 * 4]; // entrada estandarizada cuantizada a Q8.8
 *   int16_t logits_q88[BISWEEP_N_LOGITS];
 *   int pred = bisweep_gru_q88_infer(x_q88, 100, logits_q88);
 */
#pragma once

#include <stdint.h>

#define BSG_H 8
#define BSG_C 4
#define BSG_HALF (1 << (BISWEEP_FRAC_BITS - 1))

static inline int16_t bsg_sat16(int32_t v) {
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return (int16_t)v;
}

static inline int16_t bsg_qmul(int16_t a, int16_t b) {
    int32_t prod = (int32_t)a * (int32_t)b;
    return bsg_sat16((prod + BSG_HALF) >> BISWEEP_FRAC_BITS);
}

static inline int16_t bsg_lut_lookup(const int16_t *lut, int16_t x_q) {
    int32_t xc = (int32_t)x_q;
    if (xc < -BISWEEP_LUT_XMAX_Q) xc = -BISWEEP_LUT_XMAX_Q;
    if (xc >  BISWEEP_LUT_XMAX_Q) xc =  BISWEEP_LUT_XMAX_Q;
    /* Redondeo al entero mas cercano identico a np.round((xc + xmax) * (N-1) / (2*xmax)) */
    const int32_t num = (xc + BISWEEP_LUT_XMAX_Q) * (BISWEEP_LUT_SIZE - 1);
    const int32_t den = 2 * BISWEEP_LUT_XMAX_Q;
    int32_t idx = (num + den / 2) / den;
    if (idx < 0) idx = 0;
    if (idx >= BISWEEP_LUT_SIZE) idx = BISWEEP_LUT_SIZE - 1;
    return lut[idx];
}

static void bsg_run_branch(
    const int16_t *x_q,
    int n_freqs,
    int reverse,
    const int16_t *w_ih, /* [24, 4] */
    const int16_t *w_hh, /* [24, 8] */
    const int16_t *b_ih, /* [24] */
    const int16_t *b_hh, /* [24] */
    int16_t *h_out       /* [8] */
) {
    int16_t h[BSG_H] = {0, 0, 0, 0, 0, 0, 0, 0};
    int16_t b_r[BSG_H], b_z[BSG_H];
    for (int i = 0; i < BSG_H; ++i) {
        b_r[i] = bsg_sat16((int32_t)b_ih[i] + (int32_t)b_hh[i]);
        b_z[i] = bsg_sat16((int32_t)b_ih[BSG_H + i] + (int32_t)b_hh[BSG_H + i]);
    }

    for (int step = 0; step < n_freqs; ++step) {
        const int t = reverse ? (n_freqs - 1 - step) : step;
        const int16_t *xt = x_q + t * BSG_C;
        int16_t h_next[BSG_H];

        for (int i = 0; i < BSG_H; ++i) {
            /* Puerta reset r_t */
            int32_t acc_in = 0, acc_rec = 0;
            const int16_t *wir = w_ih + i * BSG_C;
            const int16_t *whr = w_hh + i * BSG_H;
            for (int c = 0; c < BSG_C; ++c) acc_in += (int32_t)xt[c] * (int32_t)wir[c];
            for (int j = 0; j < BSG_H; ++j) acc_rec += (int32_t)h[j] * (int32_t)whr[j];
            int16_t r_in = bsg_sat16(((acc_in + BSG_HALF) >> BISWEEP_FRAC_BITS) + b_r[i]);
            int16_t r_rc = bsg_sat16((acc_rec + BSG_HALF) >> BISWEEP_FRAC_BITS);
            int16_t r_t = bsg_lut_lookup(SIGMOID_LUT_Q, bsg_sat16((int32_t)r_in + (int32_t)r_rc));

            /* Puerta update z_t */
            acc_in = 0; acc_rec = 0;
            const int16_t *wiz = w_ih + (BSG_H + i) * BSG_C;
            const int16_t *whz = w_hh + (BSG_H + i) * BSG_H;
            for (int c = 0; c < BSG_C; ++c) acc_in += (int32_t)xt[c] * (int32_t)wiz[c];
            for (int j = 0; j < BSG_H; ++j) acc_rec += (int32_t)h[j] * (int32_t)whz[j];
            int16_t z_in = bsg_sat16(((acc_in + BSG_HALF) >> BISWEEP_FRAC_BITS) + b_z[i]);
            int16_t z_rc = bsg_sat16((acc_rec + BSG_HALF) >> BISWEEP_FRAC_BITS);
            int16_t z_t = bsg_lut_lookup(SIGMOID_LUT_Q, bsg_sat16((int32_t)z_in + (int32_t)z_rc));

            /* Candidato n_t (variante PyTorch: b_hn antes de multiplicar por r_t) */
            acc_in = 0; acc_rec = 0;
            const int16_t *win = w_ih + (2 * BSG_H + i) * BSG_C;
            const int16_t *whn = w_hh + (2 * BSG_H + i) * BSG_H;
            for (int c = 0; c < BSG_C; ++c) acc_in += (int32_t)xt[c] * (int32_t)win[c];
            for (int j = 0; j < BSG_H; ++j) acc_rec += (int32_t)h[j] * (int32_t)whn[j];
            int16_t n_in = bsg_sat16(((acc_in + BSG_HALF) >> BISWEEP_FRAC_BITS) + b_ih[2 * BSG_H + i]);
            int16_t n_rc = bsg_sat16(((acc_rec + BSG_HALF) >> BISWEEP_FRAC_BITS) + b_hh[2 * BSG_H + i]);
            int16_t n_t = bsg_lut_lookup(TANH_LUT_Q, bsg_sat16((int32_t)n_in + (int32_t)bsg_qmul(r_t, n_rc)));

            /* Estado h_t = (1 - z_t)*n_t + z_t*h_{t-1} */
            int16_t one_m_z = (int16_t)(BISWEEP_ONE_Q - z_t);
            h_next[i] = bsg_sat16((int32_t)bsg_qmul(one_m_z, n_t) + (int32_t)bsg_qmul(z_t, h[i]));
        }
        for (int i = 0; i < BSG_H; ++i) h[i] = h_next[i];
    }
    for (int i = 0; i < BSG_H; ++i) h_out[i] = h[i];
}

static int bisweep_gru_q88_infer(const int16_t *x_scaled_q88, int n_freqs, int16_t *logits_out) {
    int16_t emb[16];
    bsg_run_branch(
        x_scaled_q88, n_freqs, 0,
        FORWARD_GRU_WEIGHT_IH_L0_Q, FORWARD_GRU_WEIGHT_HH_L0_Q,
        FORWARD_GRU_BIAS_IH_L0_Q, FORWARD_GRU_BIAS_HH_L0_Q,
        emb
    );
    bsg_run_branch(
        x_scaled_q88, n_freqs, 1,
        BACKWARD_GRU_WEIGHT_IH_L0_Q, BACKWARD_GRU_WEIGHT_HH_L0_Q,
        BACKWARD_GRU_BIAS_IH_L0_Q, BACKWARD_GRU_BIAS_HH_L0_Q,
        emb + 8
    );

    /* Head FC: Linear(16 -> 16) + tanh */
    int16_t fc_act[16];
    for (int i = 0; i < 16; ++i) {
        int32_t acc = 0;
        const int16_t *w_row = HEAD_FC_WEIGHT_Q + i * 16;
        for (int j = 0; j < 16; ++j) acc += (int32_t)emb[j] * (int32_t)w_row[j];
        int16_t pre = bsg_sat16(((acc + BSG_HALF) >> BISWEEP_FRAC_BITS) + HEAD_FC_BIAS_Q[i]);
        fc_act[i] = bsg_lut_lookup(TANH_LUT_Q, pre);
    }

#if BISWEEP_IS_CORAL
    /* CORAL: 1 solo producto escalar g_q88 + K-1 comparadores */
    int32_t acc_g = 0;
    for (int j = 0; j < 16; ++j) acc_g += (int32_t)fc_act[j] * (int32_t)CLASSIFIER_WEIGHT_Q[j];
    int16_t g_q = bsg_sat16((acc_g + BSG_HALF) >> BISWEEP_FRAC_BITS);
    int pred = 0;
    for (int k = 0; k < BISWEEP_N_LOGITS; ++k) {
        int16_t lg = bsg_sat16((int32_t)g_q - (int32_t)CORAL_THRESHOLDS_Q[k]);
        if (logits_out) logits_out[k] = lg;
        if (g_q > CORAL_THRESHOLDS_Q[k]) pred += 1;
    }
    return pred;
#else
    /* Softmax: K productos escalares + argmax */
    int best_c = 0;
    int16_t best_v = -32768;
    for (int c = 0; c < BISWEEP_N_CLASSES; ++c) {
        int32_t acc = 0;
        const int16_t *w_row = CLASSIFIER_WEIGHT_Q + c * 16;
        for (int j = 0; j < 16; ++j) acc += (int32_t)fc_act[j] * (int32_t)w_row[j];
        int16_t lg = bsg_sat16(((acc + BSG_HALF) >> BISWEEP_FRAC_BITS) + CLASSIFIER_BIAS_Q[c]);
        if (logits_out) logits_out[c] = lg;
        if (c == 0 || lg > best_v) {
            best_v = lg;
            best_c = c;
        }
    }
    return best_c;
#endif
}
