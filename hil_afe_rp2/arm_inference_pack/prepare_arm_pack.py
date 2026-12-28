"""
Generador del Pack de Inferencia ARM para Red Pitaya Gen 2 (A1)
===============================================================
Empaqueta los pesos del Trio Final CIAICO en `weights/` y genera:
  1) `weights/resconv1d_weights.h`   (ResConv1D-LiteRT robusta: ReLU + BN fusionado + NoiseAug 3% + AFE)
  2) `weights/bisweep_gru_weights.h` (BiSweep-GRU Q8.8 CORAL bit-exacta)
  3) `weights/rbf_svm_weights.h`     (RBF-SVM Nystrom compacto M=150 prototipos, ~60 KB FP32)
  4) `weights/golden_vectors_arm.h`  (10 muestras reales de test + salidas exactas Python de los 3 modelos)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(r"c:\Users\rgadea\Documents\Proyecto_CIAICO")
DRT = ROOT / "hil_afe_rp2" / "drt_sintetico"
RES = DRT / "results"
PACK = ROOT / "hil_afe_rp2" / "arm_inference_pack"
WDIR = PACK / "weights"
sys.path.insert(0, str(DRT))

from entrenar_bisweep_gru_drt import load_drt_npz, standardize_sequences, stratified_train_val_test_split
from entrenar_resconv1d_litert import forward_fused_numpy
from verificar_cuantizacion_q88_bisweep_gru import float_to_q, run_bisweep_gru_fixed_point


def fit_and_export_nystrom_rbf_svm(
    npz_path: Path,
    out_h: Path,
    n_proto: int = 150,
    n_bins: int = 25,
    seed: int = 42,
) -> dict:
    """Entrena RBF-SVM compacto (Nystrom con M=150 prototipos estratificados, ~60 KB) y exporta a .h."""
    ds = load_drt_npz(npz_path, feature_mode="mag_phase_re_im", cal_mode="none")
    X, y, class_names = ds["X"], ds["y"], ds["class_names"]
    K_cls = len(class_names)
    idx_tr, idx_va, idx_te = stratified_train_val_test_split(y, val_ratio=0.20, test_ratio=0.20, seed=seed)
    X_tr, X_va, X_te, sc_mean, sc_std = standardize_sequences(X[idx_tr], X[idx_va], X[idx_te])
    y_tr, y_va, y_te = y[idx_tr], y[idx_va], y[idx_te]

    def to_bins(arr: np.ndarray) -> np.ndarray:
        N, F, C = arr.shape
        return arr.reshape(N, n_bins, F // n_bins, C).mean(axis=2).reshape(N, -1).astype(np.float64)

    Ftr, Fva, Fte = to_bins(X_tr), to_bins(X_va), to_bins(X_te)

    # Seleccionar M prototipos estratificados deterministas desde train
    rng = np.random.default_rng(seed)
    proto_idx = []
    per_cls = n_proto // K_cls
    for c in range(K_cls):
        c_idx = np.where(y_tr == c)[0]
        proto_idx.append(rng.choice(c_idx, size=min(per_cls, len(c_idx)), replace=False))
    proto_idx = np.concatenate(proto_idx)
    P = Ftr[proto_idx]  # [M, D]
    M, D = P.shape

    def sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        aa = np.sum(A * A, axis=1, keepdims=True)
        bb = np.sum(B * B, axis=1, keepdims=True).T
        return np.maximum(aa + bb - 2.0 * (A @ B.T), 0.0)

    D_tr_p = sqdist(Ftr, P)
    D_va_p = sqdist(Fva, P)
    D_te_p = sqdist(Fte, P)
    med_d = float(np.median(D_tr_p[D_tr_p > 0]))
    Y_oh = np.eye(K_cls, dtype=np.float64)[y_tr]

    best_va = -1.0
    best_gamma, best_alpha = 0.0, None
    for g_mult in (0.1, 0.3, 1.0, 3.0, 8.0):
        gamma = g_mult / max(med_d, 1e-6)
        Ktr = np.exp(-gamma * D_tr_p)  # [N_tr, M]
        Kva = np.exp(-gamma * D_va_p)  # [N_va, M]
        KtK = Ktr.T @ Ktr              # [M, M]
        KtY = Ktr.T @ Y_oh             # [M, K]
        for lam in (1e-4, 1e-3, 1e-2, 1e-1):
            alpha = np.linalg.solve(KtK + lam * np.eye(M), KtY)
            va_acc = float(np.mean((Kva @ alpha).argmax(axis=1) == y_va))
            if va_acc > best_va:
                best_va = va_acc
                best_gamma = gamma
                best_alpha = alpha

    te_scores = np.exp(-best_gamma * D_te_p) @ best_alpha
    te_pred = te_scores.argmax(axis=1)
    te_acc = float(np.mean(te_pred == y_te)) * 100.0
    print(f"[RBF-SVM Nystrom M={M}] Val={best_va*100:.2f}% | Test Acc={te_acc:.2f}% | Memoria={(M*D + M*K_cls)*4/1024:.1f} KB FP32")

    lines = [
        f"// Auto-generado por prepare_arm_pack.py (RBF-SVM Nystrom M={M}, Test Acc={te_acc:.2f}%)",
        "#pragma once",
        f"#define RBF_N_FREQS   {X.shape[1]}",
        f"#define RBF_C_IN      {X.shape[2]}",
        f"#define RBF_N_BINS    {n_bins}",
        f"#define RBF_FEAT_DIM  {D}",
        f"#define RBF_N_PROTO   {M}",
        f"#define RBF_N_CLASSES {K_cls}",
        f"#define RBF_GAMMA     {best_gamma:.8g}f",
        "",
    ]

    def emit(name: str, arr: np.ndarray):
        flat = arr.astype(np.float32).ravel()
        vals = ", ".join(f"{float(v):.7g}f" for v in flat)
        lines.append(f"static const float {name}[{len(flat)}] = {{ {vals} }};")

    emit("RBF_SCALER_MEAN", sc_mean)
    emit("RBF_SCALER_INV_STD", 1.0 / np.maximum(sc_std, 1e-6))
    emit("RBF_PROTOS", P)
    emit("RBF_ALPHA", best_alpha)
    out_h.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "X_te_scaled": X_te.astype(np.float32),
        "te_scores": te_scores.astype(np.float32),
        "te_pred": te_pred.astype(np.int64),
        "te_acc_pct": te_acc,
    }


def main():
    WDIR.mkdir(parents=True, exist_ok=True)
    npz_ale = RES / "calibrado_ale" / "dataset_drt_c0_c1_c2_3000m_100f.npz"
    n_gv = 10

    # 1) Copiar cabecera ResConv1D-LiteRT robusta (Noise 3% + AFE)
    rc_dir = RES / "resconv1d_litert" / "c012_calibrado_ale_robusta"
    shutil.copy2(rc_dir / "resconv1d_arm_fp32_c012_calibrado_ale_robusta.h", WDIR / "resconv1d_weights.h")
    rc_fused_npz = np.load(rc_dir / "resconv1d_fused_weights_c012_calibrado_ale_robusta.npz", allow_pickle=True)
    rc_loss_mode = str(rc_fused_npz["loss_mode"][0])
    rc_fused = {k: rc_fused_npz[k] for k in rc_fused_npz.files if k not in ("scaler_mean", "scaler_std", "freqs_hz", "class_names", "loss_mode")}
    ds_rc = load_drt_npz(npz_ale, feature_mode="mag_phase_re_im", cal_mode="afe_only")
    _, _, idx_te = stratified_train_val_test_split(ds_rc["y"], val_ratio=0.20, test_ratio=0.20, seed=42)
    X_rc_te = ((ds_rc["X"][idx_te] - rc_fused_npz["scaler_mean"][None, None, :]) / np.maximum(rc_fused_npz["scaler_std"][None, None, :], 1e-6)).astype(np.float32)
    rc_logits = forward_fused_numpy(X_rc_te[:n_gv], rc_fused, rc_loss_mode).astype(np.float32)
    rc_preds = rc_logits.argmax(axis=1)

    # 2) Copiar cabecera BiSweep-GRU Q8.8 CORAL
    shutil.copy2(RES / "validacion_q88" / "bisweep_gru_Q88_calibrado_ale_coral.h", WDIR / "bisweep_gru_weights.h")
    ckpt_gru = torch.load(RES / "train_calibrado_ale_coral" / "bisweep_gru_best.pt", map_location="cpu", weights_only=False)
    ds_raw = load_drt_npz(npz_ale, feature_mode="mag_phase_re_im", cal_mode="none")
    X_gru_te = ((ds_raw["X"][idx_te] - ckpt_gru["scaler_mean"][None, None, :]) / np.maximum(ckpt_gru["scaler_std"][None, None, :], 1e-6)).astype(np.float32)
    gru_run = run_bisweep_gru_fixed_point(
        X_gru_te[:n_gv], ckpt_gru["state_dict"],
        frac_bits=8, lut_entries=512, lut_xmax=8.0,
        loss_mode="coral", coral_thresholds=ckpt_gru["coral_thresholds"],
    )
    X_gru_q88 = float_to_q(X_gru_te[:n_gv], 8).astype(np.int16)

    # 3) Ajustar y exportar RBF-SVM Nystrom compacto
    svm_res = fit_and_export_nystrom_rbf_svm(npz_ale, WDIR / "rbf_svm_weights.h", n_proto=150)

    # 4) Exportar Golden Vectors combinados para autoverificacion C99
    gv_lines = [
        "// Auto-generado por prepare_arm_pack.py — 10 Golden Vectors reales de calibrado_ale",
        "#pragma once",
        "#include <stdint.h>",
        f"#define GV_N_SAMPLES {n_gv}",
        "",
    ]

    def emit_f(name: str, arr: np.ndarray):
        flat = arr.astype(np.float32).ravel()
        gv_lines.append(f"static const float {name}[{len(flat)}] = {{ " + ", ".join(f"{float(v):.7g}f" for v in flat) + " };")

    def emit_i16(name: str, arr: np.ndarray):
        flat = arr.astype(np.int16).ravel()
        gv_lines.append(f"static const int16_t {name}[{len(flat)}] = {{ " + ", ".join(str(int(v)) for v in flat) + " };")

    def emit_int(name: str, arr: np.ndarray):
        flat = arr.astype(np.int64).ravel()
        gv_lines.append(f"static const int {name}[{len(flat)}] = {{ " + ", ".join(str(int(v)) for v in flat) + " };")

    emit_f("GV_X_RC_SCALED", X_rc_te[:n_gv])
    emit_f("GV_RC_LOGITS", rc_logits)
    emit_int("GV_RC_PRED", rc_preds)

    emit_i16("GV_X_GRU_Q88", X_gru_q88)
    emit_i16("GV_GRU_LOGITS_Q88", gru_run["logits_q"].astype(np.int16))
    emit_int("GV_GRU_PRED", gru_run["preds"])

    emit_f("GV_X_SVM_SCALED", svm_res["X_te_scaled"][:n_gv])
    emit_f("GV_SVM_SCORES", svm_res["te_scores"][:n_gv])
    emit_int("GV_SVM_PRED", svm_res["te_pred"][:n_gv])

    (WDIR / "golden_vectors_arm.h").write_text("\n".join(gv_lines) + "\n", encoding="utf-8")
    print(f"Pack ARM preparado en: {PACK}")


if __name__ == "__main__":
    main()
