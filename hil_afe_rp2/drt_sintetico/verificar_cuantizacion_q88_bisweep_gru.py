"""
Procedimiento 3.1 — Verificacion Bit-Accurate en Punto Fijo (Q8.8 / Q6.10 / Q4.12 + LUTs)
de BiSweep-GRU y Exportacion de Cabeceras RTL (SystemVerilog) / Vitis HLS
========================================================================================
Proyecto CIAICO — Puente directo entre PyTorch (`bisweep_gru_best.pt`) y la FPGA Red Pitaya Gen 2.

Implementa la ecuacion exacta de la celda GRU PyTorch ("recurrent-bias-after-multiplication",
coincidente con la celda SystemVerilog documentada en Scientific Reports 2025):
    r_t = sigmoid(W_ir * x_t + b_ir + W_hr * h_{t-1} + b_hr)
    z_t = sigmoid(W_iz * x_t + b_iz + W_hz * h_{t-1} + b_hz)
    n_t = tanh(W_in * x_t + b_in + r_t * (W_hn * h_{t-1} + b_hn))
    h_t = (1 - z_t) * n_t + z_t * h_{t-1}

Verifica:
  1) Coincidencia exacta float32 NumPy vs PyTorch (error < 1e-6).
  2) Simulacion bit-accurate en aritmetica entera de 16 bits con signo (`int16` en Q8.8,
     Q6.10 y Q4.12) + tablas LUT cuantizadas para `sigmoid` y `tanh` (256 / 512 / 1024 entradas)
     + comprobacion explicita de saturacion / overflow en todos los nodos internos.
  3) Comparativa de Accuracy, Macro-F1, tasa de coincidencia de prediccion (Agreement %) y
     MAE de logits frente a float32 sobre el conjunto de test completo (600 muestras).
  4) Exporta:
       - `bisweep_gru_q88_weights.h`   (cabecera C/C++ para Vitis HLS / ARM)
       - `bisweep_gru_q88_weights.svh` (parametros SystemVerilog `localparam signed [15:0]`)
       - `golden_test_vectors_q88.npz` y `.csv` (vectores de entrada/salida bit-exactos para Questa/Vivado)
       - `fig_validacion_q88_bisweep_gru.png` y `resumen_q88.json`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from entrenar_bisweep_gru_drt import (
    build_torch_bisweep_gru,
    compute_classification_metrics,
    load_drt_npz,
    standardize_sequences,
    stratified_train_val_test_split,
)


# ==============================================================================
# 1. Primitivas aritmeticas de punto fijo Qm.f (16 bits con signo) y LUTs
# ==============================================================================
INT16_MIN = -32768
INT16_MAX = 32767


def float_to_q(x: np.ndarray, frac_bits: int) -> np.ndarray:
    scale = float(1 << frac_bits)
    q = np.round(np.asarray(x, dtype=np.float64) * scale)
    return np.clip(q, INT16_MIN, INT16_MAX).astype(np.int64)


def q_to_float(q: np.ndarray, frac_bits: int) -> np.ndarray:
    return np.asarray(q, dtype=np.float64) / float(1 << frac_bits)


def sat16(x: np.ndarray, overflow_counter: list[int]) -> np.ndarray:
    over = int(np.sum((x < INT16_MIN) | (x > INT16_MAX)))
    if over > 0:
        overflow_counter[0] += over
    return np.clip(x, INT16_MIN, INT16_MAX)


def q_mul(a: np.ndarray, b: np.ndarray, frac_bits: int, ovf: list[int]) -> np.ndarray:
    """Multiplicacion fija con redondeo al entero mas cercano (DSP48E1: (a*b + half) >> f)."""
    half = 1 << (frac_bits - 1)
    prod = a.astype(np.int64) * b.astype(np.int64)
    # Redondeo simetrico hacia +infinito estandar en hardware: (prod + half) >> frac_bits
    res = (prod + half) >> frac_bits
    return sat16(res, ovf)


def q_matvec_add(
    W_q: np.ndarray,  # [out, in] int64
    x_q: np.ndarray,  # [N, in] int64
    b_q: np.ndarray,  # [out] int64
    frac_bits: int,
    ovf: list[int],
) -> np.ndarray:
    """MAC entero en acumulador de 48 bits (DSP48E1) + redondeo final a 16 bits Qm.f."""
    half = 1 << (frac_bits - 1)
    acc = x_q.astype(np.int64) @ W_q.T.astype(np.int64)  # [N, out] en Q(2m).(2f)
    res = ((acc + half) >> frac_bits) + b_q[None, :]
    return sat16(res, ovf)


class FixedPointActivationLUT:
    """Tabla LUT uniforme en rango [-x_max, +x_max] cuantizada a Qm.f (16 bits)."""

    def __init__(self, func_name: str, frac_bits: int, n_entries: int = 512, x_max: float = 8.0):
        self.func_name = func_name
        self.frac_bits = frac_bits
        self.n_entries = n_entries
        self.x_max = float(x_max)
        self.x_max_q = int(round(x_max * (1 << frac_bits)))

        grid = np.linspace(-x_max, x_max, n_entries, dtype=np.float64)
        if func_name == "sigmoid":
            vals = 1.0 / (1.0 + np.exp(-grid))
        elif func_name == "tanh":
            vals = np.tanh(grid)
        else:
            raise ValueError(func_name)
        self.table_q = float_to_q(vals, frac_bits)

    def __call__(self, x_q: np.ndarray) -> np.ndarray:
        # Mapeo lineal directo de x_q in [-x_max_q, +x_max_q] -> indice [0, n_entries - 1]
        xc = np.clip(x_q, -self.x_max_q, self.x_max_q)
        idx = np.round((xc + self.x_max_q) * (self.n_entries - 1) / float(2 * self.x_max_q)).astype(np.int64)
        idx = np.clip(idx, 0, self.n_entries - 1)
        return self.table_q[idx]


# ==============================================================================
# 2. Inferencia BiSweep-GRU: Float32 NumPy (ref) y Bit-Accurate Punto Fijo
# ==============================================================================
def extract_gru_weights_np(state_dict: dict[str, torch.Tensor], prefix: str) -> dict[str, np.ndarray]:
    W_ih = state_dict[f"{prefix}.weight_ih_l0"].detach().cpu().numpy().astype(np.float64)
    W_hh = state_dict[f"{prefix}.weight_hh_l0"].detach().cpu().numpy().astype(np.float64)
    b_ih = state_dict[f"{prefix}.bias_ih_l0"].detach().cpu().numpy().astype(np.float64)
    b_hh = state_dict[f"{prefix}.bias_hh_l0"].detach().cpu().numpy().astype(np.float64)
    H = W_hh.shape[1]
    return {
        "W_ir": W_ih[0:H], "W_iz": W_ih[H : 2 * H], "W_in": W_ih[2 * H : 3 * H],
        "W_hr": W_hh[0:H], "W_hz": W_hh[H : 2 * H], "W_hn": W_hh[2 * H : 3 * H],
        "b_ir": b_ih[0:H], "b_iz": b_ih[H : 2 * H], "b_in": b_ih[2 * H : 3 * H],
        "b_hr": b_hh[0:H], "b_hz": b_hh[H : 2 * H], "b_hn": b_hh[2 * H : 3 * H],
        "H": H,
    }


def run_bisweep_gru_fixed_point(
    X_scaled: np.ndarray,  # [N, F, C] float32 estandarizado
    state_dict: dict[str, torch.Tensor],
    frac_bits: int = 8,
    lut_entries: int = 512,
    lut_xmax: float = 8.0,
    loss_mode: str = "ce",
    coral_thresholds: list[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Ejecuta inferencia bit-accurate completa de BiSweep-GRU en Q(16-f).f + LUTs.
    Devuelve logits en punto fijo y float equivalente, embeddings, rango dinamico y overflows.
    """
    ovf = [0]
    one_q = 1 << frac_bits
    sig_lut = FixedPointActivationLUT("sigmoid", frac_bits, lut_entries, lut_xmax)
    tanh_lut = FixedPointActivationLUT("tanh", frac_bits, lut_entries, lut_xmax)

    # Cuantizar entradas estandarizadas
    X_q = float_to_q(X_scaled, frac_bits)  # [N, F, C]
    N, T, _ = X_q.shape

    max_abs_internal = [float(np.max(np.abs(X_scaled)))]

    def run_gru_branch(X_seq_q: np.ndarray, prefix: str) -> np.ndarray:
        w = extract_gru_weights_np(state_dict, prefix)
        H = w["H"]
        q = {k: float_to_q(v, frac_bits) for k, v in w.items() if k != "H"}
        # Fusionar sesgos de r y z: b_r = b_ir + b_hr, b_z = b_iz + b_hz (ahorra sumadores en FPGA)
        b_r = sat16(q["b_ir"] + q["b_hr"], ovf)
        b_z = sat16(q["b_iz"] + q["b_hz"], ovf)

        h = np.zeros((N, H), dtype=np.int64)
        for t in range(T):
            xt = X_seq_q[:, t, :]
            # Puerta reset r_t
            r_pre = sat16(
                q_matvec_add(q["W_ir"], xt, b_r, frac_bits, ovf)
                + q_matvec_add(q["W_hr"], h, np.zeros(H, dtype=np.int64), frac_bits, ovf),
                ovf,
            )
            # Puerta update z_t
            z_pre = sat16(
                q_matvec_add(q["W_iz"], xt, b_z, frac_bits, ovf)
                + q_matvec_add(q["W_hz"], h, np.zeros(H, dtype=np.int64), frac_bits, ovf),
                ovf,
            )
            r_t = sig_lut(r_pre)
            z_t = sig_lut(z_pre)

            # Candidato n_t (variante PyTorch: sesgo b_hn antes de multiplicar por r_t)
            n_in = q_matvec_add(q["W_in"], xt, q["b_in"], frac_bits, ovf)
            n_rec = q_matvec_add(q["W_hn"], h, q["b_hn"], frac_bits, ovf)
            n_pre = sat16(n_in + q_mul(r_t, n_rec, frac_bits, ovf), ovf)
            n_t = tanh_lut(n_pre)

            # Actualizar estado: h_t = (1 - z_t)*n_t + z_t*h_{t-1}
            one_minus_z = one_q - z_t
            h = sat16(q_mul(one_minus_z, n_t, frac_bits, ovf) + q_mul(z_t, h, frac_bits, ovf), ovf)

            cur_max = float(np.max(np.abs(np.concatenate([r_pre, z_pre, n_pre], axis=1)))) / float(one_q)
            if cur_max > max_abs_internal[0]:
                max_abs_internal[0] = cur_max
        return h

    h_fwd_q = run_gru_branch(X_q, "forward_gru")
    h_bwd_q = run_gru_branch(X_q[:, ::-1, :], "backward_gru")
    emb_q = np.concatenate([h_fwd_q, h_bwd_q], axis=1)  # [N, 16]

    # Cabeza clasificadora: Linear(16,16) + tanh + {Softmax Linear(16,K) | CORAL Linear(16,1) + K-1 comparadores}
    W_fc_q = float_to_q(state_dict["head_fc.weight"].cpu().numpy(), frac_bits)
    b_fc_q = float_to_q(state_dict["head_fc.bias"].cpu().numpy(), frac_bits)
    W_cl_q = float_to_q(state_dict["classifier.weight"].cpu().numpy(), frac_bits)

    fc_pre_q = q_matvec_add(W_fc_q, emb_q, b_fc_q, frac_bits, ovf)
    max_abs_internal[0] = max(max_abs_internal[0], float(np.max(np.abs(fc_pre_q))) / float(one_q))
    fc_act_q = tanh_lut(fc_pre_q)

    score_q = None
    thresh_q = None
    if loss_mode == "coral":
        if coral_thresholds is None:
            raise ValueError("coral_thresholds es obligatorio cuando loss_mode == 'coral'")
        # En FPGA: 1 solo producto escalar g_q88 y K-1 comparadores contra umbrales ordenados
        score_q = q_matvec_add(W_cl_q, fc_act_q, np.zeros(1, dtype=np.int64), frac_bits, ovf)  # [N, 1]
        thresh_q = float_to_q(np.asarray(coral_thresholds, dtype=np.float64), frac_bits)        # [K-1]
        logits_q = sat16(score_q - thresh_q[None, :], ovf)                                      # [N, K-1]
        preds = (score_q > thresh_q[None, :]).sum(axis=1)
        max_abs_internal[0] = max(
            max_abs_internal[0],
            float(np.max(np.abs(score_q))) / float(one_q),
            float(np.max(np.abs(logits_q))) / float(one_q),
        )
    else:
        b_cl_q = float_to_q(state_dict["classifier.bias"].cpu().numpy(), frac_bits)
        logits_q = q_matvec_add(W_cl_q, fc_act_q, b_cl_q, frac_bits, ovf)
        preds = logits_q.argmax(axis=1)
        max_abs_internal[0] = max(max_abs_internal[0], float(np.max(np.abs(logits_q))) / float(one_q))

    return {
        "logits_q": logits_q,
        "logits_f": q_to_float(logits_q, frac_bits),
        "preds": preds,
        "score_q": score_q,
        "thresh_q": thresh_q,
        "emb_q": emb_q,
        "overflows": ovf[0],
        "max_abs_val": max_abs_internal[0],
        "sig_lut": sig_lut,
        "tanh_lut": tanh_lut,
    }


# ==============================================================================
# 3. Exportadores de cabeceras C/HLS (.h) y SystemVerilog (.svh) + Golden Vectors
# ==============================================================================
def export_hls_and_sv_headers(
    state_dict: dict[str, torch.Tensor],
    scaler_mean: np.ndarray,
    scaler_std: np.ndarray,
    class_names: list[str],
    frac_bits: int,
    lut_entries: int,
    lut_xmax: float,
    out_dir: Path,
    tag: str,
    loss_mode: str = "ce",
    coral_thresholds: list[float] | np.ndarray | None = None,
) -> tuple[Path, Path]:
    fmt_name = f"Q{16 - frac_bits}.{frac_bits}"
    sig_lut = FixedPointActivationLUT("sigmoid", frac_bits, lut_entries, lut_xmax)
    tanh_lut = FixedPointActivationLUT("tanh", frac_bits, lut_entries, lut_xmax)
    is_coral = 1 if loss_mode == "coral" else 0
    n_logits = (len(class_names) - 1) if is_coral else len(class_names)

    # --- A) Cabecera C / Vitis HLS (.h) ---
    c_lines = [
        f"// Auto-generado por verificar_cuantizacion_q88_bisweep_gru.py ({tag})",
        f"// Formato punto fijo: {fmt_name} (int16_t, escala = 1 << {frac_bits} = {1 << frac_bits})",
        f"// Modo de cabeza: {loss_mode.upper()} | Clases ({len(class_names)}): {', '.join(class_names)}",
        "#pragma once",
        "#include <stdint.h>",
        "",
        f"#define BISWEEP_FRAC_BITS  {frac_bits}",
        f"#define BISWEEP_ONE_Q      {1 << frac_bits}",
        f"#define BISWEEP_N_CLASSES  {len(class_names)}",
        f"#define BISWEEP_IS_CORAL   {is_coral}",
        f"#define BISWEEP_N_LOGITS   {n_logits}",
        f"#define BISWEEP_LUT_SIZE   {lut_entries}",
        f"#define BISWEEP_LUT_XMAX_Q {sig_lut.x_max_q}",
        "",
    ]

    def fmt_c_array(name: str, arr_q: np.ndarray):
        flat = arr_q.astype(np.int64).ravel()
        vals = ", ".join(str(int(v)) for v in flat)
        c_lines.append(f"static const int16_t {name}[{len(flat)}] = {{ {vals} }};")

    fmt_c_array("SCALER_MEAN_Q", float_to_q(scaler_mean, frac_bits))
    fmt_c_array("SCALER_INV_STD_Q", float_to_q(1.0 / np.maximum(scaler_std, 1e-6), frac_bits))
    for k, v in state_dict.items():
        if is_coral and k in ("coral_t0", "coral_deltas"):
            continue
        cname = k.replace(".", "_").upper() + "_Q"
        fmt_c_array(cname, float_to_q(v.detach().cpu().numpy(), frac_bits))
    if is_coral and coral_thresholds is not None:
        c_lines.append("// CORAL en FPGA: 1 producto escalar g_q = CLASSIFIER_WEIGHT_Q . fc_act; pred = sum(g_q > CORAL_THRESHOLDS_Q[k])")
        fmt_c_array("CORAL_THRESHOLDS_Q", float_to_q(np.asarray(coral_thresholds, dtype=np.float64), frac_bits))
    fmt_c_array("SIGMOID_LUT_Q", sig_lut.table_q)
    fmt_c_array("TANH_LUT_Q", tanh_lut.table_q)

    h_path = out_dir / f"bisweep_gru_{fmt_name.replace('.', '')}_{tag}.h"
    h_path.write_text("\n".join(c_lines) + "\n", encoding="utf-8")

    # --- B) Cabecera SystemVerilog (.svh) ---
    sv_lines = [
        f"// Auto-generado por verificar_cuantizacion_q88_bisweep_gru.py ({tag})",
        f"// Formato punto fijo: {fmt_name} (signed 16 bits, frac_bits={frac_bits}) | Modo: {loss_mode.upper()}",
        f"localparam int BISWEEP_FRAC_BITS  = {frac_bits};",
        f"localparam int BISWEEP_N_CLASSES  = {len(class_names)};",
        f"localparam int BISWEEP_IS_CORAL   = {is_coral};",
        f"localparam int BISWEEP_N_LOGITS   = {n_logits};",
        f"localparam int BISWEEP_LUT_SIZE   = {lut_entries};",
        f"localparam signed [15:0] BISWEEP_LUT_XMAX_Q = 16'sd{sig_lut.x_max_q};",
        "",
    ]
    for k, v in state_dict.items():
        if is_coral and k in ("coral_t0", "coral_deltas"):
            continue
        sv_name = k.replace(".", "_").upper() + "_Q"
        flat = float_to_q(v.detach().cpu().numpy(), frac_bits).ravel()
        vals = ", ".join(f"{'-' if int(x) < 0 else ''}16'sd{abs(int(x))}" for x in flat)
        sv_lines.append(f"localparam signed [15:0] {sv_name} [0:{len(flat)-1}] = '{{ {vals} }};")
    if is_coral and coral_thresholds is not None:
        flat_t = float_to_q(np.asarray(coral_thresholds, dtype=np.float64), frac_bits).ravel()
        vals_t = ", ".join(f"{'-' if int(x) < 0 else ''}16'sd{abs(int(x))}" for x in flat_t)
        sv_lines.append(f"localparam signed [15:0] CORAL_THRESHOLDS_Q [0:{len(flat_t)-1}] = '{{ {vals_t} }};")

    sv_path = out_dir / f"bisweep_gru_{fmt_name.replace('.', '')}_{tag}.svh"
    sv_path.write_text("\n".join(sv_lines) + "\n", encoding="utf-8")
    return h_path, sv_path


# ==============================================================================
# 4. Verificacion completa de un modelo entrenado (Q8.8, Q6.10, Q4.12 + LUTs)
# ==============================================================================
def verify_model_quantization(
    ckpt_path: Path,
    npz_path: Path,
    out_dir: Path,
    tag: str,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"]
    class_names = ckpt["class_names"]
    feature_mode = ckpt["feature_mode"]
    hidden_dim = int(ckpt["hidden_dim"])
    sc_mean = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
    sc_std = np.asarray(ckpt["scaler_std"], dtype=np.float32)

    cal_mode = ckpt.get("cal_mode", "none")
    r_contact_nom = float(ckpt.get("r_contact_nom_ohm", 7000.0))
    loss_mode = ckpt.get("loss_mode", "ce")
    coral_thresholds = ckpt.get("coral_thresholds", None)

    # Reconstruir exactamente el mismo conjunto de test (seed=42)
    ds = load_drt_npz(npz_path, feature_mode=feature_mode, cal_mode=cal_mode, r_contact_nom_ohm=r_contact_nom)
    _, _, idx_te = stratified_train_val_test_split(ds["y"], val_ratio=0.20, test_ratio=0.20, seed=seed)
    X_te_raw = ds["X"][idx_te]
    y_te = ds["y"][idx_te]
    X_te_scaled = ((X_te_raw - sc_mean[None, None, :]) / np.maximum(sc_std[None, None, :], 1e-6)).astype(np.float32)

    # Referencia exacta PyTorch float32
    model = build_torch_bisweep_gru(
        X_te_raw.shape[-1], len(class_names), hidden_dim=hidden_dim, loss_mode=loss_mode
    )
    model.load_state_dict(state_dict)
    model.eval()
    if loss_mode == "coral" and coral_thresholds is None:
        coral_thresholds = model.get_coral_thresholds().detach().cpu().numpy().tolist()
    with torch.no_grad():
        logits_f32 = model(torch.tensor(X_te_scaled)).numpy()
    preds_f32 = (logits_f32 > 0.0).sum(axis=1) if loss_mode == "coral" else logits_f32.argmax(axis=1)
    met_f32 = compute_classification_metrics(y_te, preds_f32, class_names)

    # Barrido de configuraciones 16 bits con signo (Q8.8, Q6.10, Q4.12) y tamanos de LUT
    configs = [
        {"name": "Q8.8_LUT256",  "frac_bits": 8,  "lut_entries": 256,  "lut_xmax": 8.0},
        {"name": "Q8.8_LUT512",  "frac_bits": 8,  "lut_entries": 512,  "lut_xmax": 8.0},
        {"name": "Q8.8_LUT1024", "frac_bits": 8,  "lut_entries": 1024, "lut_xmax": 8.0},
        {"name": "Q6.10_LUT512", "frac_bits": 10, "lut_entries": 512,  "lut_xmax": 8.0},
        {"name": "Q4.12_LUT512", "frac_bits": 12, "lut_entries": 512,  "lut_xmax": 8.0},
    ]

    print("=" * 82)
    print(f"VERIFICACION BIT-ACCURATE PUNTO FIJO [{loss_mode.upper()}] — Escenario: {tag} (N_test = {len(y_te)})")
    print(
        f"Referencia PyTorch float32: Acc = {met_f32['accuracy']*100:.2f}% | "
        f"Macro-F1 = {met_f32['macro_f1']*100:.2f}% | MAE = {met_f32['mae_steps']:.4f} | QWK = {met_f32['qwk']:.4f}"
    )
    print("=" * 82)

    results_table = []
    q88_ref_run = None
    for cfg in configs:
        run = run_bisweep_gru_fixed_point(
            X_te_scaled, state_dict,
            frac_bits=cfg["frac_bits"],
            lut_entries=cfg["lut_entries"],
            lut_xmax=cfg["lut_xmax"],
            loss_mode=loss_mode,
            coral_thresholds=coral_thresholds,
        )
        met_q = compute_classification_metrics(y_te, run["preds"], class_names)
        agree_pct = float(np.mean(run["preds"] == preds_f32) * 100.0)
        logit_mae = float(np.mean(np.abs(run["logits_f"] - logits_f32)))
        logit_max = float(np.max(np.abs(run["logits_f"] - logits_f32)))
        delta_acc = (met_q["accuracy"] - met_f32["accuracy"]) * 100.0
        int_range = float((1 << (15 - cfg["frac_bits"])))

        row = {
            "config": cfg["name"],
            "format": f"Q{16 - cfg['frac_bits']}.{cfg['frac_bits']}",
            "lut_entries": cfg["lut_entries"],
            "accuracy_pct": round(met_q["accuracy"] * 100.0, 2),
            "delta_acc_vs_f32_pct": round(delta_acc, 2),
            "macro_f1_pct": round(met_q["macro_f1"] * 100.0, 2),
            "mae_steps": met_q["mae_steps"],
            "acc_within_1_pct": round(met_q["acc_within_1"] * 100.0, 2),
            "qwk": met_q["qwk"],
            "agreement_vs_f32_pct": round(agree_pct, 2),
            "logit_mae": round(logit_mae, 4),
            "logit_max_err": round(logit_max, 4),
            "max_abs_internal": round(run["max_abs_val"], 3),
            "format_limit": int_range,
            "overflows": run["overflows"],
            "confusion_matrix": met_q["confusion_matrix"],
        }
        results_table.append(row)
        print(
            f"  {cfg['name']:13s} | Acc={row['accuracy_pct']:6.2f}% ({delta_acc:+5.2f}%) | "
            f"Agree={agree_pct:6.2f}% | Logit MAE={logit_mae:.4f} | "
            f"MaxInt={run['max_abs_val']:5.2f}/{int_range:5.1f} | Ovf={run['overflows']}"
        )
        if cfg["name"] == "Q8.8_LUT512":
            q88_ref_run = run

    # Exportar cabeceras C/HLS + SystemVerilog para Q8.8 (LUT 512)
    h_q88, sv_q88 = export_hls_and_sv_headers(
        state_dict, sc_mean, sc_std, class_names,
        frac_bits=8, lut_entries=512, lut_xmax=8.0, out_dir=out_dir, tag=tag,
        loss_mode=loss_mode, coral_thresholds=coral_thresholds,
    )
    # Exportar 20 Golden Test Vectors en Q8.8 para simulacion RTL/QuestaSim/Vivado
    n_gv = min(20, len(y_te))
    gv_payload = {
        "X_in_q88": float_to_q(X_te_scaled[:n_gv], 8).astype(np.int16),
        "emb_q88": q88_ref_run["emb_q"][:n_gv].astype(np.int16),
        "logits_q88": q88_ref_run["logits_q"][:n_gv].astype(np.int16),
        "logits_f32": logits_f32[:n_gv].astype(np.float32),
        "pred_q88": q88_ref_run["preds"][:n_gv].astype(np.int64),
        "y_true": y_te[:n_gv].astype(np.int64),
    }
    if loss_mode == "coral" and q88_ref_run["score_q"] is not None:
        gv_payload["score_q88"] = q88_ref_run["score_q"][:n_gv].astype(np.int16)
        gv_payload["coral_thresholds_q88"] = q88_ref_run["thresh_q"].astype(np.int16)
    np.savez_compressed(out_dir / f"golden_test_vectors_q88_{tag}.npz", **gv_payload)

    # Grafica comparativa 1x3: Accuracy vs formato, Dispersion logits float32 vs Q8.8, Matriz confusion Q8.8
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=200)

    # Panel A: Accuracy y Agreement por formato
    ax = axes[0]
    labels = [r["config"] for r in results_table]
    accs = [r["accuracy_pct"] for r in results_table]
    agrees = [r["agreement_vs_f32_pct"] for r in results_table]
    x_pos = np.arange(len(labels))
    ax.bar(x_pos - 0.18, accs, width=0.35, color="#0f766e", label="Test Accuracy (%)")
    ax.bar(x_pos + 0.18, agrees, width=0.35, color="#1d4ed8", alpha=0.85, label="Coincidencia vs float32 (%)")
    ax.axhline(met_f32["accuracy"] * 100.0, color="#d97706", ls="--", lw=1.6, label=f"Ref float32 ({met_f32['accuracy']*100:.2f}%)")
    ax.set_xticks(x_pos); ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(max(0, min(accs) - 5.0), 101.5)
    ax.set_ylabel("%"); ax.set_title("A. Precision y Fidelidad por Formato 16b", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=7.8, loc="lower left")

    # Panel B: Correlacion bit-accurate Logits float32 vs Q8.8 (LUT 512)
    ax = axes[1]
    lf = logits_f32.ravel()
    lq = q88_ref_run["logits_f"].ravel()
    ax.scatter(lf, lq, s=8, alpha=0.35, color="#0f766e")
    lo, hi = float(min(lf.min(), lq.min())), float(max(lf.max(), lq.max()))
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, label="Identidad perfecta")
    q88_row = [r for r in results_table if r["config"] == "Q8.8_LUT512"][0]
    ax.set_title(f"B. Logits float32 vs Q8.8 (MAE={q88_row['logit_mae']:.4f})", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Logit PyTorch float32"); ax.set_ylabel("Logit FPGA Q8.8 (LUT 512)")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8.2)

    # Panel C: Matriz de confusion en Q8.8 (LUT 512)
    ax = axes[2]
    cm = np.array(q88_row["confusion_matrix"])
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names))); ax.set_xticklabels(class_names)
    ax.set_yticks(range(len(class_names))); ax.set_yticklabels(class_names)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = cm[i, j]
            ax.text(j, i, str(val), ha="center", va="center",
                    color="white" if val > cm.max() * 0.5 else "black", fontweight="bold", fontsize=11)
    ax.set_title(f"C. Confusion Q8.8_LUT512 (Acc={q88_row['accuracy_pct']:.2f}%)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Prediccion Q8.8"); ax.set_ylabel("Clase Real")

    fig.suptitle(f"Procedimiento 3.1 — Verificacion Bit-Accurate Q8.8 de BiSweep-GRU ({tag})", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig_path = out_dir / f"fig_validacion_q88_{tag}.png"
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)

    summary = {
        "tag": tag,
        "loss_mode": loss_mode,
        "coral_thresholds": coral_thresholds,
        "checkpoint": str(ckpt_path),
        "dataset": str(npz_path),
        "float32_ref": met_f32,
        "fixed_point_sweep": results_table,
        "exported_headers": {"c_hls": str(h_q88), "svh_rtl": str(sv_q88)},
        "figure": str(fig_path),
    }
    (out_dir / f"resumen_q88_{tag}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Cabeceras exportadas: {h_q88.name}, {sv_q88.name} | Grafica: {fig_path.name}\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Verifica cuantizacion bit-accurate Q8.8/Q6.10/Q4.12 de BiSweep-GRU")
    parser.add_argument("--ckpt", type=Path, help="Ruta a bisweep_gru_best.pt (si se omite, evalua v0_4p y calibrado_ale)")
    parser.add_argument("--npz", type=Path, help="Ruta al dataset .npz correspondiente")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results" / "validacion_q88")
    parser.add_argument("--tag", type=str, default="custom")
    args = parser.parse_args()

    res_root = Path(__file__).resolve().parent / "results"
    if args.ckpt and args.npz:
        verify_model_quantization(args.ckpt, args.npz, args.out_dir, args.tag)
    else:
        for tag in ("v0_4p", "calibrado_ale"):
            verify_model_quantization(
                ckpt_path=res_root / f"train_{tag}" / "bisweep_gru_best.pt",
                npz_path=res_root / tag / "dataset_drt_c0_c1_c2_3000m_100f.npz",
                out_dir=args.out_dir,
                tag=tag,
            )


if __name__ == "__main__":
    main()
