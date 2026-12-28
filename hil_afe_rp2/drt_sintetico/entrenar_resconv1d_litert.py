"""
ResConv1D-LiteRT (ReLU puro + Softmax / CORAL Ordinal + Fusion exacta BatchNorm + Test de Estres)
==================================================================================================
Proyecto CIAICO — Arquitectura principal de Deep Learning para despliegue en ARM Cortex-A9
de Red Pitaya Gen 2 (via LiteRT `.tflite` o binario C puro `gcc -O3 -mfpu=neon`).

Caracteristicas clave:
  1) 100% agnostica a la tarea: funciona igual en C0/C1/C2 (3 clases), YAKE (5 niveles A..C)
     y YAKE industrial binario (2 clases).
  2) Solo operadores nativos XNNPACK/LiteRT: `Conv1D` (dilataciones 1,2,4,8) + `ReLU` + `Add`
     + `GlobalAvgPool` + `GlobalMaxPool` + `Dense` (sin GELU, sin lazo recurrente, sin Flex Ops).
  3) Soporte completo de cabeza:
       - `ce`    : Softmax estandar (K logits)
       - `coral` : Ordinal CORAL (1 producto escalar g(x) + K-1 umbrales ordenados t_1 < ... < t_{K-1})
  4) Fusion matematica exacta `Conv1d + BatchNorm1d -> Conv1d` verificada (< 1e-5 vs PyTorch).
  5) Auditoria de robustez frente a dispersion:
       - Cuartiles de resistencia de contacto R_sp (Q1 bajo vs Q4 alto: Acc absoluta y delta)
       - Inyeccion de ruido relativo sobre la impedancia compleja Z_meas (0%, 0.5%, 1%, 2%, 3%, 5%)
  6) Exporta checkpoint `.pt`, pesos fusionados `.npz` (para generar `.tflite`), y cabecera C
     `resconv1d_arm_fp32_<tag>.h` lista para compilar directamente en el ARM de la Red Pitaya.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from entrenar_bisweep_gru_drt import (
    apply_analytical_inversion_afe_ver06,
    compute_classification_metrics,
    coral_targets_from_labels,
    load_drt_npz,
    predict_from_logits,
    standardize_sequences,
    stratified_train_val_test_split,
)


# ==============================================================================
# 1. Arquitectura ResConv1D-LiteRT (entrenamiento con BN y despliegue BN-fusionado)
# ==============================================================================
class ResBlock1DReLU(nn.Module):
    def __init__(self, ch: int, dilation: int):
        super().__init__()
        self.dilation = dilation
        self.conv1 = nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(ch)
        self.conv2 = nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.relu(x + h)


class ResConv1DLiteRT(nn.Module):
    """ResConv1D Multi-Escala con ReLU puro y cabeza Softmax (`ce`) u Ordinal (`coral`)."""

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        ch: int = 16,
        dropout: float = 0.25,
        loss_mode: str = "ce",
    ):
        super().__init__()
        self.n_features = n_features
        self.n_classes = n_classes
        self.ch = ch
        self.loss_mode = loss_mode

        self.stem_conv = nn.Conv1d(n_features, ch, kernel_size=5, padding=2)
        self.stem_bn = nn.BatchNorm1d(ch)

        self.b1 = ResBlock1DReLU(ch, dilation=1)
        self.b2 = ResBlock1DReLU(ch, dilation=2)
        self.b3 = ResBlock1DReLU(ch, dilation=4)
        self.b4 = ResBlock1DReLU(ch, dilation=8)

        self.head_drop = nn.Dropout(dropout)
        self.head_fc = nn.Linear(2 * ch, 16)
        if loss_mode == "coral":
            self.classifier = nn.Linear(16, 1, bias=False)
            self.coral_t0 = nn.Parameter(torch.tensor([-0.5 * (n_classes - 2)], dtype=torch.float32))
            if n_classes > 2:
                self.coral_deltas = nn.Parameter(torch.zeros(n_classes - 2, dtype=torch.float32))
            else:
                self.register_parameter("coral_deltas", None)
        elif loss_mode == "ce":
            self.classifier = nn.Linear(16, n_classes)
        else:
            raise ValueError(f"loss_mode no reconocido: {loss_mode}")

    def get_coral_thresholds(self) -> torch.Tensor:
        if self.coral_deltas is None:
            return self.coral_t0
        gaps = F.softplus(self.coral_deltas) + 1e-3
        return torch.cat([self.coral_t0, self.coral_t0 + torch.cumsum(gaps, dim=0)], dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, F, C] -> [B, C, F]
        h = F.relu(self.stem_bn(self.stem_conv(x.transpose(1, 2))))
        h = self.b4(self.b3(self.b2(self.b1(h))))
        feat = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        z = F.relu(self.head_fc(self.head_drop(feat)))
        if self.loss_mode == "coral":
            score = self.classifier(z)
            thr = self.get_coral_thresholds()
            return score - thr[None, :]
        return self.classifier(z)


def fuse_conv_bn_weights(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> tuple[np.ndarray, np.ndarray]:
    """Fusiona exactamente BatchNorm1d dentro de Conv1d para despliegue sin BN (LiteRT / C)."""
    w = conv.weight.detach().cpu().numpy().astype(np.float64)  # [C_out, C_in, K]
    b = (
        conv.bias.detach().cpu().numpy().astype(np.float64)
        if conv.bias is not None
        else np.zeros(w.shape[0], dtype=np.float64)
    )
    gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
    beta = bn.bias.detach().cpu().numpy().astype(np.float64)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)
    var = bn.running_var.detach().cpu().numpy().astype(np.float64)
    scale = gamma / np.sqrt(var + bn.eps)

    w_fused = w * scale[:, None, None]
    b_fused = (b - mean) * scale + beta
    return w_fused.astype(np.float32), b_fused.astype(np.float32)


def extract_fused_dict(model: ResConv1DLiteRT) -> dict[str, np.ndarray]:
    """Extrae diccionario completo de pesos BN-fusionados (cero capas BatchNorm)."""
    model.eval()
    fused: dict[str, np.ndarray] = {}
    fused["stem_w"], fused["stem_b"] = fuse_conv_bn_weights(model.stem_conv, model.stem_bn)
    for idx, blk in enumerate((model.b1, model.b2, model.b3, model.b4), start=1):
        fused[f"b{idx}_c1_w"], fused[f"b{idx}_c1_b"] = fuse_conv_bn_weights(blk.conv1, blk.bn1)
        fused[f"b{idx}_c2_w"], fused[f"b{idx}_c2_b"] = fuse_conv_bn_weights(blk.conv2, blk.bn2)
    fused["head_fc_w"] = model.head_fc.weight.detach().cpu().numpy().astype(np.float32)
    fused["head_fc_b"] = model.head_fc.bias.detach().cpu().numpy().astype(np.float32)
    fused["classifier_w"] = model.classifier.weight.detach().cpu().numpy().astype(np.float32)
    if model.loss_mode == "coral":
        fused["coral_thresholds"] = model.get_coral_thresholds().detach().cpu().numpy().astype(np.float32)
    else:
        fused["classifier_b"] = model.classifier.bias.detach().cpu().numpy().astype(np.float32)
    return fused


def forward_fused_numpy(X_scaled: np.ndarray, fused: dict[str, np.ndarray], loss_mode: str) -> np.ndarray:
    """Inferencia exacta de referencia en NumPy sin BatchNorm (identica a LiteRT y C en ARM)."""
    def conv1d_same(x: np.ndarray, w: np.ndarray, b: np.ndarray, dilation: int) -> np.ndarray:
        # x: [N, C_in, L], w: [C_out, C_in, K]
        N, C_in, L = x.shape
        C_out, _, K = w.shape
        pad = dilation * (K - 1) // 2
        xp = np.pad(x, ((0, 0), (0, 0), (pad, pad)), mode="constant")
        out = np.broadcast_to(b[None, :, None], (N, C_out, L)).copy()
        for k_idx in range(K):
            sl = xp[:, :, k_idx * dilation : k_idx * dilation + L]  # [N, C_in, L]
            out += np.einsum("oi,nil->nol", w[:, :, k_idx], sl)
        return out

    x = np.transpose(X_scaled.astype(np.float32), (0, 2, 1))  # [N, C, F]
    h = np.maximum(conv1d_same(x, fused["stem_w"], fused["stem_b"], dilation=1), 0.0)
    for idx, dil in enumerate((1, 2, 4, 8), start=1):
        r = np.maximum(conv1d_same(h, fused[f"b{idx}_c1_w"], fused[f"b{idx}_c1_b"], dilation=dil), 0.0)
        r = conv1d_same(r, fused[f"b{idx}_c2_w"], fused[f"b{idx}_c2_b"], dilation=dil)
        h = np.maximum(h + r, 0.0)
    feat = np.concatenate([h.mean(axis=-1), h.max(axis=-1)], axis=-1)  # [N, 2*ch]
    z = np.maximum(feat @ fused["head_fc_w"].T + fused["head_fc_b"][None, :], 0.0)
    if loss_mode == "coral":
        score = z @ fused["classifier_w"].T  # [N, 1]
        return score - fused["coral_thresholds"][None, :]
    return z @ fused["classifier_w"].T + fused["classifier_b"][None, :]


# ==============================================================================
# 2. Exportacion a cabecera C FP32 (ARM Cortex-A9 NEON) y .npz para LiteRT
# ==============================================================================
def export_arm_c_header(
    fused: dict[str, np.ndarray],
    sc_mean: np.ndarray,
    sc_std: np.ndarray,
    class_names: list[str],
    n_freqs: int,
    loss_mode: str,
    out_path: Path,
    tag: str,
) -> Path:
    ch = int(fused["stem_w"].shape[0])
    c_in = int(fused["stem_w"].shape[1])
    is_coral = 1 if loss_mode == "coral" else 0
    n_logits = (len(class_names) - 1) if is_coral else len(class_names)

    lines = [
        f"// Auto-generado por entrenar_resconv1d_litert.py ({tag})",
        f"// ResConv1D-LiteRT (ReLU puro, BatchNorm 100% fusionado en Conv1D) | Modo: {loss_mode.upper()}",
        f"// Listo para Red Pitaya Gen 2 ARM Cortex-A9 (`gcc -O3 -mfpu=neon -mfloat-abi=hard`)",
        f"// Clases ({len(class_names)}): {', '.join(class_names)}",
        "#pragma once",
        "",
        f"#define RESCONV1D_N_FREQS   {n_freqs}",
        f"#define RESCONV1D_C_IN      {c_in}",
        f"#define RESCONV1D_CH        {ch}",
        f"#define RESCONV1D_N_CLASSES {len(class_names)}",
        f"#define RESCONV1D_IS_CORAL  {is_coral}",
        f"#define RESCONV1D_N_LOGITS  {n_logits}",
        "",
    ]

    def emit_arr(name: str, arr: np.ndarray):
        flat = arr.astype(np.float32).ravel()
        vals = ", ".join(f"{float(v):.7g}f" for v in flat)
        lines.append(f"static const float {name}[{len(flat)}] = {{ {vals} }};")

    emit_arr("RESCONV1D_SCALER_MEAN", sc_mean)
    emit_arr("RESCONV1D_SCALER_INV_STD", 1.0 / np.maximum(sc_std, 1e-6))
    for k, v in fused.items():
        emit_arr(f"RESCONV1D_{k.upper()}", v)

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


# ==============================================================================
# 3. Prueba de estres sobre impedancia compleja Z_meas (ruido + contactos R_sp)
# ==============================================================================
def build_features_from_z(z_complex: np.ndarray, feature_mode: str = "mag_phase_re_im") -> np.ndarray:
    z_mag = np.maximum(np.abs(z_complex).astype(np.float32), 1.0)
    z_pha = np.degrees(np.angle(z_complex)).astype(np.float32)
    z_re = z_complex.real.astype(np.float32)
    z_im = z_complex.imag.astype(np.float32)
    if feature_mode == "mag_phase_re_im":
        return np.stack([np.log10(z_mag), z_pha, z_re / z_mag, z_im / z_mag], axis=-1).astype(np.float32)
    if feature_mode == "mag_phase":
        return np.stack([np.log10(z_mag), z_pha], axis=-1).astype(np.float32)
    return np.stack([z_mag, z_pha], axis=-1).astype(np.float32)


def run_noise_and_contact_stress_test(
    model: nn.Module,
    npz_path: Path,
    idx_te: np.ndarray,
    sc_mean: np.ndarray,
    sc_std: np.ndarray,
    loss_mode: str,
    class_names: list[str],
    feature_mode: str = "mag_phase_re_im",
    cal_mode: str = "none",
    fmax_hz: float | None = None,
    noise_levels_pct: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0),
) -> dict[str, Any]:
    d = np.load(npz_path, allow_pickle=True)
    freqs_hz = d["freqs_hz"].astype(np.float64)
    fmask = (freqs_hz <= fmax_hz) if fmax_hz is not None else np.ones(len(freqs_hz), dtype=bool)
    freqs_sel = freqs_hz[fmask]

    z_te = (d["Z_meas_re"][idx_te][:, fmask].astype(np.float64) + 1j * d["Z_meas_im"][idx_te][:, fmask].astype(np.float64))
    shunt_te = d["shunt_ohm"][idx_te][:, fmask].astype(np.float64) if "shunt_ohm" in d else None
    y_te = d["class_id"][idx_te].astype(np.int64)
    r_sp_te = d["R_sp"][idx_te].astype(np.float32) if "R_sp" in d else np.zeros(len(y_te), dtype=np.float32)

    q25, q75 = np.percentile(r_sp_te, [25, 75]) if np.any(r_sp_te > 0) else (0.0, 0.0)
    m_low = r_sp_te <= q25
    m_high = r_sp_te >= q75

    model.eval()
    rng = np.random.default_rng(12345)
    curve = []
    for n_pct in noise_levels_pct:
        if n_pct > 0.0:
            sig = (n_pct / 100.0) * np.abs(z_te)
            z_noisy = z_te + sig * (rng.standard_normal(z_te.shape) + 1j * rng.standard_normal(z_te.shape)) / np.sqrt(2.0)
        else:
            z_noisy = z_te

        z_eval = (
            apply_analytical_inversion_afe_ver06(freqs_sel, z_noisy, shunt_te, cal_mode=cal_mode)
            if cal_mode != "none"
            else z_noisy
        )
        X_ev = build_features_from_z(z_eval, feature_mode)
        X_ev_s = ((X_ev - sc_mean[None, None, :]) / np.maximum(sc_std[None, None, :], 1e-6)).astype(np.float32)
        with torch.no_grad():
            logits = model(torch.tensor(X_ev_s))
            preds = predict_from_logits(logits, loss_mode).numpy()
        met = compute_classification_metrics(y_te, preds, class_names)
        acc_low = float(np.mean(preds[m_low] == y_te[m_low])) * 100.0 if np.any(r_sp_te > 0) else 0.0
        acc_high = float(np.mean(preds[m_high] == y_te[m_high])) * 100.0 if np.any(r_sp_te > 0) else 0.0
        curve.append({
            "extra_noise_pct": n_pct,
            "acc_pct": round(met["accuracy"] * 100.0, 2),
            "macro_f1_pct": round(met["macro_f1"] * 100.0, 2),
            "qwk": met["qwk"],
            "acc_q1_low_rsp_pct": round(acc_low, 2),
            "acc_q4_high_rsp_pct": round(acc_high, 2),
            "delta_rsp_pct": round(acc_high - acc_low, 2),
        })
    return {
        "R_sp_q25_ohm": round(float(q25), 1),
        "R_sp_q75_ohm": round(float(q75), 1),
        "noise_stress_curve": curve,
    }


# ==============================================================================
# 4. Pipeline completo de entrenamiento, validacion, fusion BN y exportacion
# ==============================================================================
def train_resconv1d_litert(
    npz_path: Path,
    out_dir: Path,
    tag: str,
    loss_mode: str = "ce",
    ch: int = 16,
    cal_mode: str = "none",
    fmax_khz: float | None = None,
    noise_aug_pct: float = 0.0,
    epochs: int = 110,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    patience: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    ds = load_drt_npz(npz_path, feature_mode="mag_phase_re_im", cal_mode=cal_mode)
    freqs_hz = ds["freqs_hz"]
    fmax_hz = fmax_khz * 1e3 if fmax_khz is not None else None
    fmask = (freqs_hz <= fmax_hz) if fmax_hz is not None else np.ones(len(freqs_hz), dtype=bool)

    X = ds["X"][:, fmask, :]
    freqs_sel = freqs_hz[fmask]
    y = ds["y"]
    class_names = ds["class_names"]
    n_cls = len(class_names)

    idx_tr, idx_va, idx_te = stratified_train_val_test_split(y, val_ratio=0.20, test_ratio=0.20, seed=seed)
    X_tr, X_va, X_te, sc_mean, sc_std = standardize_sequences(X[idx_tr], X[idx_va], X[idx_te])
    y_tr, y_va, y_te = y[idx_tr], y[idx_va], y[idx_te]

    loader = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)), batch_size=batch_size, shuffle=True)
    va_x, va_y = torch.tensor(X_va), torch.tensor(y_va)
    te_x = torch.tensor(X_te)

    model = ResConv1DLiteRT(X.shape[-1], n_cls, ch=ch, dropout=0.25, loss_mode=loss_mode)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    crit = nn.BCEWithLogitsLoss() if loss_mode == "coral" else nn.CrossEntropyLoss()

    print("=" * 88, flush=True)
    print(
        f"ResConv1D-LiteRT [{loss_mode.upper()} | ReLU | ch={ch}] ({n_params} params) | Tag: {tag}\n"
        f"Banda: {freqs_sel[0]/1e3:.1f}-{freqs_sel[-1]/1e3:.1f} kHz ({len(freqs_sel)} pts) | "
        f"Cal: {cal_mode} | NoiseAug: {noise_aug_pct:.1f}% | Clases: {class_names}",
        flush=True,
    )
    print("=" * 88, flush=True)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_va_loss = float("inf")
    best_state = None
    no_imp = 0

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tr_sum, tr_n = 0.0, 0
        for bx, by in loader:
            if noise_aug_pct > 0.0:
                bx = bx + torch.randn_like(bx) * (noise_aug_pct / 100.0)
            opt.zero_grad()
            logits = model(bx)
            loss = crit(logits, coral_targets_from_labels(by, n_cls)) if loss_mode == "coral" else crit(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_sum += float(loss.item()) * len(by)
            tr_n += len(by)
        sched.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(va_x)
            va_loss = float(
                (crit(va_logits, coral_targets_from_labels(va_y, n_cls)) if loss_mode == "coral" else crit(va_logits, va_y)).item()
            )
            va_acc = float((predict_from_logits(va_logits, loss_mode) == va_y).float().mean().item())

        history["train_loss"].append(tr_sum / tr_n)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        if va_loss < best_va_loss - 1e-4:
            best_va_loss = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    dt_train = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        te_logits = model(te_x)
        te_pred = predict_from_logits(te_logits, loss_mode).numpy()
        coral_thr = model.get_coral_thresholds().detach().cpu().numpy().tolist() if loss_mode == "coral" else None

    met = compute_classification_metrics(y_te, te_pred, class_names)
    cm = np.array(met["confusion_matrix"])
    severe_ext = int(cm[0, -1] + cm[-1, 0]) if n_cls >= 3 else int(cm[0, 1] + cm[1, 0])
    col2 = None
    if n_cls == 5:
        y2_t = (y_te >= 2).astype(np.int64)
        y2_p = (te_pred >= 2).astype(np.int64)
        cm2 = compute_classification_metrics(y2_t, y2_p, ["Sin_YAKE", "Con_YAKE"])
        tn, fp = cm2["confusion_matrix"][0]
        fn, tp = cm2["confusion_matrix"][1]
        col2 = {
            "acc_pct": round(cm2["accuracy"] * 100.0, 2),
            "sens_con_yake_pct": round(tp / max(tp + fn, 1) * 100.0, 2),
            "esp_sin_yake_pct": round(tn / max(tn + fp, 1) * 100.0, 2),
        }

    # Fusion exacta BatchNorm + verificacion numerica
    fused = extract_fused_dict(model)
    fused_logits = forward_fused_numpy(X_te, fused, loss_mode)
    max_bn_fusion_err = float(np.max(np.abs(fused_logits - te_logits.numpy())))
    fused_preds = (fused_logits > 0.0).sum(axis=1) if loss_mode == "coral" else fused_logits.argmax(axis=1)
    bn_agree_pct = float(np.mean(fused_preds == te_pred) * 100.0)
    assert max_bn_fusion_err < 1e-4, f"Error fusion BN inesperado: {max_bn_fusion_err}"

    # Prueba de estres ruido + contactos R_sp
    stress = run_noise_and_contact_stress_test(
        model, npz_path, idx_te, sc_mean, sc_std, loss_mode, class_names,
        cal_mode=cal_mode, fmax_hz=fmax_hz,
    )
    c0 = stress["noise_stress_curve"][0]
    c3 = [r for r in stress["noise_stress_curve"] if r["extra_noise_pct"] == 3.0][0]
    c5 = [r for r in stress["noise_stress_curve"] if r["extra_noise_pct"] == 5.0][0]

    print(
        f"[TEST] Acc={met['accuracy']*100:.2f}% | Macro-F1={met['macro_f1']*100:.2f}% | "
        f"Acc±1={met['acc_within_1']*100:.2f}% | QWK={met['qwk']:.4f} | Ext={severe_ext} | "
        f"BN-fusion max_err={max_bn_fusion_err:.2e} ({bn_agree_pct:.2f}% agree) | {dt_train:.1f}s (ep={ep})",
        flush=True,
    )
    print(
        f"[ESTRES] R_sp Q1={c0['acc_q1_low_rsp_pct']:.2f}% | Q4={c0['acc_q4_high_rsp_pct']:.2f}% (d={c0['delta_rsp_pct']:+.2f}%) | "
        f"Ruido +3%: {c3['acc_pct']:.2f}% | Ruido +5%: {c5['acc_pct']:.2f}%",
        flush=True,
    )
    if col2 is not None:
        print(f"[2-CLASES COLAPSADO] Acc={col2['acc_pct']:.2f}% | Sens(Con YAKE)={col2['sens_con_yake_pct']:.2f}% | Esp(Sin YAKE)={col2['esp_sin_yake_pct']:.2f}%", flush=True)

    # Guardar checkpoint .pt, pesos fusionados .npz (para LiteRT) y cabecera C ARM
    torch.save(
        {
            "state_dict": model.state_dict(),
            "class_names": class_names,
            "loss_mode": loss_mode,
            "coral_thresholds": coral_thr,
            "ch": ch,
            "cal_mode": cal_mode,
            "fmax_khz": fmax_khz,
            "scaler_mean": sc_mean,
            "scaler_std": sc_std,
            "freqs_hz": freqs_sel,
        },
        out_dir / "resconv1d_best.pt",
    )
    fused_npz_path = out_dir / f"resconv1d_fused_weights_{tag}.npz"
    np.savez_compressed(
        fused_npz_path,
        scaler_mean=sc_mean,
        scaler_std=sc_std,
        freqs_hz=freqs_sel,
        class_names=np.array(class_names),
        loss_mode=np.array([loss_mode]),
        **fused,
    )
    h_path = export_arm_c_header(
        fused, sc_mean, sc_std, class_names, len(freqs_sel), loss_mode,
        out_dir / f"resconv1d_arm_fp32_{tag}.h", tag,
    )

    # Figura 1x3: Convergencia, Matriz confusion, Curva de estres de ruido (Global vs Q4 mal contacto)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=200)
    ax = axes[0]
    ep_ax = np.arange(1, len(history["train_loss"]) + 1)
    ax.plot(ep_ax, history["train_loss"], label="Train loss", color="#1d4ed8", lw=1.7)
    ax.plot(ep_ax, history["val_loss"], label="Val loss", color="#d97706", lw=1.7)
    ax_r = ax.twinx()
    ax_r.plot(ep_ax, history["val_acc"], "--", label="Val acc", color="#0f766e", lw=1.5)
    ax_r.set_ylabel("Val Accuracy", color="#0f766e")
    ax.set_title(f"A. Convergencia ({loss_mode.upper()}, ReLU)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Epoca"); ax.set_ylabel("Loss"); ax.grid(True, alpha=0.3); ax.legend(loc="upper right")

    ax = axes[1]
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n_cls)); ax.set_xticklabels(class_names)
    ax.set_yticks(range(n_cls)); ax.set_yticklabels(class_names)
    for i in range(n_cls):
        for j in range(n_cls):
            val = cm[i, j]
            ax.text(j, i, str(val), ha="center", va="center",
                    color="white" if val > cm.max() * 0.5 else "black", fontweight="bold", fontsize=10)
    ax.set_title(f"B. Confusion Test (Acc={met['accuracy']*100:.2f}%)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Prediccion"); ax.set_ylabel("Clase Real")

    ax = axes[2]
    n_x = [r["extra_noise_pct"] for r in stress["noise_stress_curve"]]
    a_tot = [r["acc_pct"] for r in stress["noise_stress_curve"]]
    a_q1 = [r["acc_q1_low_rsp_pct"] for r in stress["noise_stress_curve"]]
    a_q4 = [r["acc_q4_high_rsp_pct"] for r in stress["noise_stress_curve"]]
    ax.plot(n_x, a_tot, "o-", color="#0f766e", lw=2.0, label="Global Test")
    ax.plot(n_x, a_q1, "s--", color="#1d4ed8", lw=1.5, label=f"Buen contacto (R_sp<={stress['R_sp_q25_ohm']/1e3:.1f}k)")
    ax.plot(n_x, a_q4, "^--", color="#b91c1c", lw=1.5, label=f"Mal contacto (R_sp>={stress['R_sp_q75_ohm']/1e3:.1f}k)")
    ax.set_xlabel("Ruido relativo inyectado en Z (%)"); ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("C. Prueba de Estres: Ruido + Contacto 4P", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=7.8)

    fig.suptitle(f"ResConv1D-LiteRT (ReLU, BN-Fusionado) — {tag}", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig_path = out_dir / f"fig_resconv1d_litert_{tag}.png"
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)

    summary = {
        "tag": tag,
        "dataset": str(npz_path),
        "loss_mode": loss_mode,
        "coral_thresholds": coral_thr,
        "ch": ch,
        "n_params": n_params,
        "weights_fp32_kb": round(n_params * 4 / 1024.0, 2),
        "cal_mode": cal_mode,
        "fmax_khz": fmax_khz,
        "noise_aug_pct": noise_aug_pct,
        "epochs_run": ep,
        "train_time_s": round(dt_train, 2),
        "bn_fusion_max_abs_err": max_bn_fusion_err,
        "bn_fusion_agreement_pct": bn_agree_pct,
        "severe_extreme_errors": severe_ext,
        "collapsed_2class": col2,
        "test_metrics": met,
        "stress_test": stress,
        "exports": {
            "fused_npz": str(fused_npz_path),
            "arm_c_header": str(h_path),
            "figure": str(fig_path),
        },
    }
    (out_dir / f"resumen_resconv1d_litert_{tag}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description="Entrena y exporta ResConv1D-LiteRT (ReLU + CORAL/Softmax + BN fusion)")
    parser.add_argument("--npz", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--loss-mode", choices=["ce", "coral"], default="ce")
    parser.add_argument("--ch", type=int, default=16)
    parser.add_argument("--cal-mode", choices=["none", "afe_only", "afe_plus_rc_nom"], default="none")
    parser.add_argument("--fmax-khz", type=float, default=None, help="Recorte opcional de banda superior en kHz (ej. 250)")
    parser.add_argument("--noise-aug-pct", type=float, default=0.0, help="Ruido gaussiano en train (ej. 2.0) para robustez")
    parser.add_argument("--epochs", type=int, default=110)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_resconv1d_litert(
        args.npz, args.out_dir, args.tag, args.loss_mode, args.ch, args.cal_mode,
        args.fmax_khz, args.noise_aug_pct, args.epochs, args.batch_size, args.lr, seed=args.seed,
    )


if __name__ == "__main__":
    main()
