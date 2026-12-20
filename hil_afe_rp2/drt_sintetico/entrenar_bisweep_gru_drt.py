"""
Entrenamiento BiSweep-GRU + Analisis SHAP por Frecuencia + Auditoria Shortcut Learning
======================================================================================
Proyecto CIAICO — 100 % agnostico a la tarea (C0/C1/C2 hoy, NO_YAKE/YAKE manana).

Replica fielmente la arquitectura BiSweep-GRU del articulo Measurement / repos/CIAICO_2026:
  - Forward GRU (8 unidades) sobre el barrido en orden ascendente (1 kHz -> 1 MHz)
  - Backward GRU (8 unidades) sobre el barrido invertido (1 MHz -> 1 kHz)
  - Concatenacion (embedding de 16 dims) -> Dense(16, tanh) -> Dropout(0.25) -> Softmax(K)

Caracteristicas clave:
  1) Lee directamente cualquier `.npz` generado por `generador_drt_sintetico.py`
     (detecta automaticamente `class_names`, numero de clases K y eje `freqs_hz`).
  2) Split estratificado train/val/test (60/20/20) + StandardScaler ajustado SOLO en train.
  3) Entrenamiento en PyTorch (GPU CUDA automatico si existe, CPU si no) con Early Stopping.
  4) Explicabilidad espectral por frecuencia (1 kHz - 1 MHz):
       - Integrated Gradients exacto en PyTorch (siempre disponible, sin dependencias extra)
       - SHAP GradientExplainer automatico si `shap` esta instalado
       - Desglose de importancia en banda biologica (<100 kHz) vs HF (>=100 kHz)
  5) Auditoria de Shortcut Learning frente a contactos 4P:
       - Accuracy estratificado por cuartiles de resistencia de contacto `R_sp` (bajo vs alto)
       - Correlacion entre embeddings y `R_sp`/`R_fp`
  6) Exporta modelo `.pt`, pesos listos para cuantizacion Q8.8 (`.npz`), metricas JSON y figuras.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==============================================================================
# 1. Carga de dataset .npz, construccion de secuencias y utilidades sin sklearn
# ==============================================================================
def apply_analytical_inversion_afe_ver06(
    freqs_hz: np.ndarray,
    Z_meas: np.ndarray,
    shunt_ohm: np.ndarray | None,
    cal_mode: str = "afe_only",
    r_contact_nom_ohm: float = 7000.0,
) -> np.ndarray:
    """
    Inversion analitica adaptada a AFE_ver06 (misma filosofia que `calibracion_analitica.py`
    en `repos/AI-Impedance-Spectroscopy`, actualizada con los polos reales de `AFE_ver06`):
      - `none`            : sin correccion (Z_meas cruda).
      - `afe_only`        : invierte exactamente los polos hardware conocidos de AFE_ver06
                            (nodo TZ R_sh_eff*C_tz, AD844+RC y AD8421+RC) sin usar ningun
                            parametro oculto de la muestra.
      - `afe_plus_rc_nom` : anade compensacion analitica de etapa Sense (AD8421 + C_u8_off)
                            con resistencia de contacto nominal fija (`r_contact_nom_ohm`,
                            equivalente al modo manual de `calibracion_analitica.py`).
    """
    if cal_mode == "none":
        return Z_meas

    w = 2.0 * np.pi * np.asarray(freqs_hz, dtype=np.float64)[None, :]  # [1, F]
    r_sw_on = 7.5
    c_tz = 93.5e-12
    c_s = 13.0e-12 + 3.0e-12
    tau_rc = 49.9 * 150e-12
    tau_ina = 1.0 / (2.0 * np.pi * 11.0e6)
    tau_844 = 1.0 / (2.0 * np.pi * 60.0e6)

    if shunt_ohm is None:
        r_sh_eff = np.full_like(Z_meas.real, 1000.0 + r_sw_on, dtype=np.float64)
    else:
        r_sh_eff = np.asarray(shunt_ohm, dtype=np.float64) + r_sw_on

    # Factores complejos analiticos (sin depender de variables ocultas del tejido)
    # Z_meas = Z_tejido * (H_sense * H_ina) / (H_tz * H_844)
    # => Z_inv = Z_meas * (H_tz * H_844) / H_ina  [* 1/H_sense_nom si cal_mode == afe_plus_rc_nom]
    h_tz = 1.0 / (1.0 + 1j * w * r_sh_eff * c_tz)
    h_844 = 1.0 / (1.0 + 1j * w * (tau_rc + tau_844))
    h_ina = 1.0 / (1.0 + 1j * w * (tau_rc + tau_ina))

    z_inv = Z_meas.astype(np.complex128) * (h_tz * h_844) / h_ina
    if cal_mode == "afe_plus_rc_nom":
        h_sense_nom = 1.0 / (1.0 + 1j * w * (r_contact_nom_ohm * c_s))
        z_inv = z_inv / h_sense_nom
    elif cal_mode != "afe_only":
        raise ValueError(f"cal_mode no reconocido: {cal_mode}")
    return z_inv


def load_drt_npz(
    npz_path: Path,
    feature_mode: str = "mag_phase_re_im",
    cal_mode: str = "none",
    r_contact_nom_ohm: float = 7000.0,
) -> dict[str, Any]:
    """
    Carga un dataset `.npz` generado por `generador_drt_sintetico.py`, aplica opcionalmente
    la inversion analitica AFE_ver06 (`cal_mode`), y construye el tensor X de forma [N, F, C].

    Modos de features:
      - `mag_phase`       : [log10(|Z|), phase_deg]                    (2 canales)
      - `mag_phase_re_im` : [log10(|Z|), phase_deg, Z_re/|Z|, Z_im/|Z|] (4 canales, recomendado)
      - `raw_mag_phase`   : [|Z|, phase_deg]                           (2 canales crudos)
    """
    d = np.load(npz_path, allow_pickle=True)
    freqs_hz = d["freqs_hz"].astype(np.float64)
    y = d["class_id"].astype(np.int64)
    if "class_names" in d:
        class_names = [str(x) for x in d["class_names"].tolist()]
    else:
        n_cls = int(np.max(y)) + 1
        class_names = [f"C{i}" for i in range(n_cls)]

    z_complex = d["Z_meas_re"].astype(np.float64) + 1j * d["Z_meas_im"].astype(np.float64)
    shunt_arr = d["shunt_ohm"].astype(np.float64) if "shunt_ohm" in d else None
    if cal_mode != "none":
        z_complex = apply_analytical_inversion_afe_ver06(
            freqs_hz, z_complex, shunt_arr, cal_mode=cal_mode, r_contact_nom_ohm=r_contact_nom_ohm
        )

    z_mag = np.maximum(np.abs(z_complex).astype(np.float32), 1.0)
    z_pha = np.degrees(np.angle(z_complex)).astype(np.float32)
    z_re = z_complex.real.astype(np.float32)
    z_im = z_complex.imag.astype(np.float32)

    if feature_mode == "mag_phase":
        X = np.stack([np.log10(z_mag), z_pha], axis=-1)
        feat_names = ["log10(|Z|)", "Fase (deg)"]
    elif feature_mode == "raw_mag_phase":
        X = np.stack([z_mag, z_pha], axis=-1)
        feat_names = ["|Z| (Ohm)", "Fase (deg)"]
    elif feature_mode == "mag_phase_re_im":
        X = np.stack([np.log10(z_mag), z_pha, z_re / z_mag, z_im / z_mag], axis=-1)
        feat_names = ["log10(|Z|)", "Fase (deg)", "cos(phi)", "sin(phi)"]
    else:
        raise ValueError(f"feature_mode no reconocido: {feature_mode}")

    meta = {
        "R_sp": d["R_sp"].astype(np.float32) if "R_sp" in d else np.zeros(len(y), dtype=np.float32),
        "R_fp": d["R_fp"].astype(np.float32) if "R_fp" in d else np.zeros(len(y), dtype=np.float32),
        "shunt_ohm": d["shunt_ohm"].astype(np.float32) if "shunt_ohm" in d else None,
        "cal_mode": cal_mode,
        "r_contact_nom_ohm": r_contact_nom_ohm,
    }
    return {
        "X": X.astype(np.float32),
        "y": y,
        "freqs_hz": freqs_hz,
        "class_names": class_names,
        "feature_names": feat_names,
        "meta": meta,
    }


def stratified_train_val_test_split(
    y: np.ndarray,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split estratificado determinista (sin dependencia obligatoria de scikit-learn)."""
    rng = np.random.default_rng(seed)
    idx_train, idx_val, idx_test = [], [], []
    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        rng.shuffle(cls_idx)
        n = len(cls_idx)
        n_test = max(1, int(round(n * test_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        idx_test.append(cls_idx[:n_test])
        idx_val.append(cls_idx[n_test : n_test + n_val])
        idx_train.append(cls_idx[n_test + n_val :])
    tr = np.concatenate(idx_train)
    va = np.concatenate(idx_val)
    te = np.concatenate(idx_test)
    rng.shuffle(tr); rng.shuffle(va); rng.shuffle(te)
    return tr, va, te


def standardize_sequences(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ajusta media/desviacion por canal SOLO sobre train (cero data leakage)."""
    mean = X_train.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    std = np.maximum(X_train.std(axis=(0, 1), keepdims=True), 1e-6).astype(np.float32)
    return (
        (X_train - mean) / std,
        (X_val - mean) / std,
        (X_test - mean) / std,
        mean.squeeze(),
        std.squeeze(),
    )


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Matriz de confusion + precision/recall/F1 por clase y macro-F1 (puro NumPy)."""
    k = len(class_names)
    cm = np.zeros((k, k), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    per_class = {}
    f1s = []
    for i, name in enumerate(class_names):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class[name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": int(cm[i, :].sum()),
        }

    acc = float(np.trace(cm) / max(cm.sum(), 1))
    # Metricas ordinales (utiles para C0/C1/C2 y YAKE A,B+,B,B-,C)
    diff = np.abs(np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64))
    mae_steps = float(np.mean(diff))
    acc_within_1 = float(np.mean(diff <= 1.0))
    # Quadratic Weighted Kappa (QWK)
    n_tot = float(cm.sum())
    if k > 1 and n_tot > 0:
        w_mat = np.zeros((k, k), dtype=np.float64)
        for i in range(k):
            for j in range(k):
                w_mat[i, j] = ((i - j) ** 2) / ((k - 1) ** 2)
        hist_t = cm.sum(axis=1) / n_tot
        hist_p = cm.sum(axis=0) / n_tot
        exp_mat = np.outer(hist_t, hist_p)
        obs_mat = cm / n_tot
        denom = float(np.sum(w_mat * exp_mat))
        qwk = 1.0 - float(np.sum(w_mat * obs_mat)) / denom if denom > 1e-12 else 1.0
    else:
        qwk = 1.0

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "mae_steps": round(mae_steps, 4),
        "acc_within_1": round(acc_within_1, 4),
        "qwk": round(qwk, 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


# ==============================================================================
# 2. Arquitectura BiSweep-GRU en PyTorch (Softmax CE u Ordinal CORAL) + SHAP/IG
# ==============================================================================
def build_torch_bisweep_gru(
    n_features: int,
    n_classes: int,
    hidden_dim: int = 8,
    dropout: float = 0.25,
    loss_mode: str = "ce",
):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class BiSweepGRU(nn.Module):
        """
        Arquitectura BiSweep-GRU (CIAICO / Measurement):
          - forward_gru : barre 1 kHz -> 1 MHz (hidden_dim=8)
          - backward_gru: barre 1 MHz -> 1 kHz (hidden_dim=8)
          - concat (16) -> Linear(16,16) + tanh + Dropout -> cabeza:
              * `ce`    : Linear(16, K)             (K logits para Softmax)
              * `coral` : Linear(16, 1, bias=False) - umbrales ordenados t_1 < ... < t_{K-1}
                          (1 producto escalar g(x) + K-1 comparadores en FPGA!)
        """
        def __init__(self):
            super().__init__()
            self.loss_mode = loss_mode
            self.n_classes = n_classes
            self.forward_gru = nn.GRU(n_features, hidden_dim, batch_first=True)
            self.backward_gru = nn.GRU(n_features, hidden_dim, batch_first=True)
            self.head_fc = nn.Linear(2 * hidden_dim, 16)
            self.head_act = nn.Tanh()
            self.head_drop = nn.Dropout(dropout)
            if loss_mode == "coral":
                self.classifier = nn.Linear(16, 1, bias=False)
                # Parametrizacion estrictamente ordenada: t_1 = t0, t_k = t_{k-1} + softplus(delta)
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

        def encode(self, x: torch.Tensor) -> torch.Tensor:
            _, h_fwd = self.forward_gru(x)
            x_rev = torch.flip(x, dims=[1])
            _, h_bwd = self.backward_gru(x_rev)
            return torch.cat([h_fwd[-1], h_bwd[-1]], dim=-1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            emb = self.encode(x)
            h = self.head_drop(self.head_act(self.head_fc(emb)))
            if self.loss_mode == "coral":
                score = self.classifier(h)  # [N, 1] termometro g(x)
                thresholds = self.get_coral_thresholds()  # [K-1]
                return score - thresholds[None, :]        # [N, K-1] logits ordinales
            return self.classifier(h)

    return BiSweepGRU()


def coral_targets_from_labels(y, n_classes: int):
    import torch
    ks = torch.arange(n_classes - 1, device=y.device)[None, :]
    return (y[:, None] > ks).float()


def predict_from_logits(logits, loss_mode: str):
    if loss_mode == "coral":
        return (logits > 0.0).sum(dim=1).long()
    return logits.argmax(dim=1)


def compute_frequency_attributions(
    model,
    X_bg: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    device,
    ig_steps: int = 32,
) -> dict[str, Any]:
    """
    Calcula atribuciones espectrales por frecuencia y canal [N_eval, F, C]:
      1) Integrated Gradients (axiomatico, tipo Shapley-path, 100% nativo en PyTorch)
      2) SHAP GradientExplainer adicional si el paquete `shap` esta instalado.
    """
    import torch

    model.eval()
    baseline = torch.tensor(X_bg.mean(axis=0, keepdims=True), dtype=torch.float32, device=device)
    x_t = torch.tensor(X_eval, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_eval, dtype=torch.long, device=device)

    # Integrated Gradients respecto a la logit de la clase verdadera
    # Nota: cuDNN GRU requiere modo train para backward o desactivar cuDNN en eval;
    # usar `torch.backends.cudnn.flags(enabled=False)` permite backward exacto en eval()!
    alphas = torch.linspace(0.0, 1.0, ig_steps + 1, device=device)[1:]
    total_grads = torch.zeros_like(x_t)

    with torch.backends.cudnn.flags(enabled=False):
        for a in alphas:
            x_interp = (baseline + a * (x_t - baseline)).detach().requires_grad_(True)
            logits = model(x_interp)
            if getattr(model, "loss_mode", "ce") == "coral":
                # En CORAL explicamos el termometro escalar de severidad g(x)
                target_logits = logits.mean(dim=1).sum()
            else:
                target_logits = logits.gather(1, y_t[:, None]).sum()
            grads = torch.autograd.grad(target_logits, x_interp)[0]
            total_grads += grads

    avg_grads = total_grads / float(ig_steps)
    ig_attr = ((x_t - baseline) * avg_grads).detach().cpu().numpy()  # [N, F, C]

    method_name = "Integrated Gradients (PyTorch)"
    shap_attr = None
    try:
        import shap
        bg_sub = torch.tensor(X_bg[: min(80, len(X_bg))], dtype=torch.float32, device=device)
        ev_sub = torch.tensor(X_eval[: min(120, len(X_eval))], dtype=torch.float32, device=device)
        with torch.backends.cudnn.flags(enabled=False):
            explainer = shap.GradientExplainer(model, bg_sub)
            sv = explainer.shap_values(ev_sub)
        sv_arr = np.asarray(sv)
        # Normalizar forma a [N, F, C] promediando valor absoluto entre clases
        if sv_arr.ndim == 4:
            # Puede ser [K, N, F, C] o [N, F, C, K]
            if sv_arr.shape[0] == ev_sub.shape[0]:
                shap_attr = np.mean(np.abs(sv_arr), axis=-1)
            else:
                shap_attr = np.mean(np.abs(sv_arr), axis=0)
        method_name = "SHAP GradientExplainer + Integrated Gradients"
    except Exception:
        pass

    return {
        "method": method_name,
        "ig_attr": ig_attr,          # [N, F, C] con signo
        "shap_abs": shap_attr,       # [N_sub, F, C] o None
    }


def export_q88_weights(model, out_npz: Path) -> None:
    """Exporta pesos en float32 y cuantizados Q8.8 (int16) listos para despliegue en Red Pitaya."""
    arrays = {}
    for name, param in model.state_dict().items():
        w = param.detach().cpu().numpy().astype(np.float32)
        key = name.replace(".", "_")
        arrays[f"{key}_f32"] = w
        arrays[f"{key}_q88"] = np.clip(np.round(w * 256.0), -32768, 32767).astype(np.int16)
    if getattr(model, "loss_mode", "ce") == "coral":
        thr = model.get_coral_thresholds().detach().cpu().numpy().astype(np.float32)
        arrays["coral_thresholds_f32"] = thr
        arrays["coral_thresholds_q88"] = np.clip(np.round(thr * 256.0), -32768, 32767).astype(np.int16)
    np.savez_compressed(out_npz, **arrays)


# ==============================================================================
# 3. Pipeline completo de entrenamiento, evaluacion, auditoria y graficas
# ==============================================================================
def train_and_evaluate(
    npz_path: Path,
    out_dir: Path,
    feature_mode: str = "mag_phase_re_im",
    cal_mode: str = "none",
    r_contact_nom_ohm: float = 7000.0,
    loss_mode: str = "ce",
    hidden_dim: int = 8,
    epochs: int = 120,
    batch_size: int = 64,
    lr: float = 1e-3,
    patience: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = load_drt_npz(npz_path, feature_mode=feature_mode, cal_mode=cal_mode, r_contact_nom_ohm=r_contact_nom_ohm)
    X, y = ds["X"], ds["y"]
    freqs_hz = ds["freqs_hz"]
    class_names = ds["class_names"]
    feat_names = ds["feature_names"]
    n_classes = len(class_names)

    idx_tr, idx_va, idx_te = stratified_train_val_test_split(y, val_ratio=0.20, test_ratio=0.20, seed=seed)
    X_tr, X_va, X_te, sc_mean, sc_std = standardize_sequences(X[idx_tr], X[idx_va], X[idx_te])
    y_tr, y_va, y_te = y[idx_tr], y[idx_va], y[idx_te]

    tr_loader = DataLoader(
        TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
        batch_size=batch_size, shuffle=True,
    )
    va_x = torch.tensor(X_va, device=device)
    va_y = torch.tensor(y_va, device=device)
    te_x = torch.tensor(X_te, device=device)

    model = build_torch_bisweep_gru(
        X.shape[-1], n_classes, hidden_dim=hidden_dim, loss_mode=loss_mode
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.BCEWithLogitsLoss() if loss_mode == "coral" else nn.CrossEntropyLoss()

    print("=" * 76)
    print(f"Entrenando BiSweep-GRU [{loss_mode.upper()}] ({n_params} params) en {device} | Dataset: {npz_path.name}")
    print(f"Calibracion: {cal_mode} | Clases ({n_classes}): {class_names} | Features ({len(feat_names)}): {feat_names}")
    print(f"Split: train={len(idx_tr)}, val={len(idx_va)}, test={len(idx_te)}")
    print("=" * 76)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    best_state = None
    no_improve = 0

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum, tr_correct, tr_n = 0.0, 0, 0
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            logits = model(bx)
            if loss_mode == "coral":
                loss = crit(logits, coral_targets_from_labels(by, n_classes))
            else:
                loss = crit(logits, by)
            loss.backward()
            opt.step()
            tr_loss_sum += float(loss.item()) * len(by)
            tr_correct += int((predict_from_logits(logits, loss_mode) == by).sum().item())
            tr_n += len(by)

        model.eval()
        with torch.no_grad():
            va_logits = model(va_x)
            if loss_mode == "coral":
                va_loss = float(crit(va_logits, coral_targets_from_labels(va_y, n_classes)).item())
            else:
                va_loss = float(crit(va_logits, va_y).item())
            va_acc = float((predict_from_logits(va_logits, loss_mode) == va_y).float().mean().item())

        tr_loss = tr_loss_sum / tr_n
        tr_acc = tr_correct / tr_n
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        if va_loss < best_val_loss - 1e-4:
            best_val_loss = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if ep % 15 == 0 or ep == 1 or no_improve >= patience:
            print(f"  Epoca {ep:3d}/{epochs} | train_loss={tr_loss:.4f} acc={tr_acc:.4f} | val_loss={va_loss:.4f} acc={va_acc:.4f}")
        if no_improve >= patience:
            print(f"  Early stopping en epoca {ep} (mejor val_loss={best_val_loss:.4f})")
            break

    dt_train = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        te_logits = model(te_x)
        te_pred = predict_from_logits(te_logits, loss_mode).cpu().numpy()
        coral_thresholds = (
            model.get_coral_thresholds().detach().cpu().numpy().tolist()
            if loss_mode == "coral"
            else None
        )

    metrics = compute_classification_metrics(y_te, te_pred, class_names)
    print(
        f"\n[TEST] Accuracy = {metrics['accuracy']*100:.2f}% | Macro-F1 = {metrics['macro_f1']*100:.2f}% | "
        f"MAE = {metrics['mae_steps']:.4f} | Acc±1 = {metrics['acc_within_1']*100:.2f}% | "
        f"QWK = {metrics['qwk']:.4f} | Tiempo = {dt_train:.2f} s"
    )
    if coral_thresholds is not None:
        print(f"[CORAL] Umbrales aprendidos (t_1..t_{n_classes-1}): {[round(t, 4) for t in coral_thresholds]}")

    # Auditoria de Shortcut Learning por resistencia de contacto R_sp
    r_sp_te = ds["meta"]["R_sp"][idx_te]
    contact_audit = {}
    if np.any(r_sp_te > 0):
        q25, q75 = np.percentile(r_sp_te, [25, 75])
        m_low = r_sp_te <= q25
        m_high = r_sp_te >= q75
        acc_low = float(np.mean(te_pred[m_low] == y_te[m_low]))
        acc_high = float(np.mean(te_pred[m_high] == y_te[m_high]))
        contact_audit = {
            "R_sp_q25_ohm": round(float(q25), 1),
            "R_sp_q75_ohm": round(float(q75), 1),
            "acc_low_contact": round(acc_low, 4),
            "acc_high_contact": round(acc_high, 4),
            "delta_acc_high_minus_low": round(acc_high - acc_low, 4),
        }
        print(
            f"[Auditoria Contactos 4P] Acc R_sp<={q25/1e3:.1f}kOhm: {acc_low*100:.2f}% | "
            f"Acc R_sp>={q75/1e3:.1f}kOhm: {acc_high*100:.2f}% (delta={100*(acc_high-acc_low):+.2f}%)"
        )

    # Atribucion espectral por frecuencia (Integrated Gradients + SHAP si esta instalado)
    n_attr = min(200, len(X_te))
    attr_res = compute_frequency_attributions(model, X_tr[:200], X_te[:n_attr], y_te[:n_attr], device)
    abs_map = attr_res["shap_abs"] if attr_res["shap_abs"] is not None else np.abs(attr_res["ig_attr"])
    imp_per_freq = abs_map.mean(axis=0).sum(axis=-1)       # [F]
    imp_per_freq_chan = abs_map.mean(axis=0)               # [F, C]
    imp_norm = imp_per_freq / max(float(imp_per_freq.sum()), 1e-12)

    mask_sub100 = freqs_hz < 100e3
    share_sub100 = float(imp_norm[mask_sub100].sum() * 100.0)
    share_hi100 = float(imp_norm[~mask_sub100].sum() * 100.0)
    top5_idx = np.argsort(imp_norm)[::-1][:5]
    top5_khz = [round(float(freqs_hz[i] / 1e3), 2) for i in top5_idx]
    print(
        f"[Explicabilidad: {attr_res['method']}] "
        f"Importancia <100 kHz = {share_sub100:.1f}% | >=100 kHz = {share_hi100:.1f}% | Top-5 frec (kHz): {top5_khz}"
    )

    # Guardar checkpoint PyTorch, pesos Q8.8, scaler y resumen JSON
    torch.save(
        {
            "state_dict": model.state_dict(),
            "class_names": class_names,
            "feature_mode": feature_mode,
            "cal_mode": cal_mode,
            "r_contact_nom_ohm": r_contact_nom_ohm,
            "loss_mode": loss_mode,
            "coral_thresholds": coral_thresholds,
            "feature_names": feat_names,
            "hidden_dim": hidden_dim,
            "scaler_mean": sc_mean,
            "scaler_std": sc_std,
            "freqs_hz": freqs_hz,
        },
        out_dir / "bisweep_gru_best.pt",
    )
    export_q88_weights(model, out_dir / "bisweep_gru_weights_q88.npz")

    summary = {
        "dataset": npz_path.name,
        "cal_mode": cal_mode,
        "r_contact_nom_ohm": r_contact_nom_ohm,
        "loss_mode": loss_mode,
        "coral_thresholds": coral_thresholds,
        "device": str(device),
        "n_params": n_params,
        "feature_mode": feature_mode,
        "feature_names": feat_names,
        "class_names": class_names,
        "epochs_run": len(history["train_loss"]),
        "train_time_s": round(dt_train, 3),
        "test_metrics": metrics,
        "contact_shortcut_audit": contact_audit,
        "spectral_explainability": {
            "method": attr_res["method"],
            "importance_sub_100kHz_pct": round(share_sub100, 2),
            "importance_above_100kHz_pct": round(share_hi100, 2),
            "top5_freqs_kHz": top5_khz,
        },
    }
    (out_dir / "resumen_entrenamiento_bisweep_gru.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Figura completa 2x2: Curvas, Matriz de confusion, Importancia por frecuencia, Desglose por canal
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), dpi=200)

    # Panel A: Curvas de entrenamiento
    ax = axes[0, 0]
    ep_axis = np.arange(1, len(history["train_loss"]) + 1)
    ax.plot(ep_axis, history["train_loss"], label="Train loss", lw=1.8, color="#1d4ed8")
    ax.plot(ep_axis, history["val_loss"], label="Val loss", lw=1.8, color="#d97706")
    ax_r = ax.twinx()
    ax_r.plot(ep_axis, history["val_acc"], "--", label="Val acc", lw=1.5, color="#0f766e")
    ax_r.set_ylabel("Val Accuracy", color="#0f766e")
    loss_label = "CORAL Ordinal BCE Loss" if loss_mode == "coral" else "Cross-Entropy Loss"
    ax.set_title(f"A. Convergencia BiSweep-GRU [{loss_mode.upper()}] (8+8 uds)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Epoca"); ax.set_ylabel(loss_label); ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")

    # Panel B: Matriz de confusion
    ax = axes[0, 1]
    cm = np.array(metrics["confusion_matrix"])
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n_classes)); ax.set_xticklabels(class_names)
    ax.set_yticks(range(n_classes)); ax.set_yticklabels(class_names)
    for i in range(n_classes):
        for j in range(n_classes):
            val = cm[i, j]
            ax.text(j, i, str(val), ha="center", va="center",
                    color="white" if val > cm.max() * 0.5 else "black", fontweight="bold", fontsize=11)
    ax.set_title(f"B. Matriz de Confusion Test (Acc = {metrics['accuracy']*100:.2f}%)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Prediccion"); ax.set_ylabel("Clase Real")

    # Panel C: Importancia espectral total (SHAP / Integrated Gradients)
    ax = axes[1, 0]
    ax.semilogx(freqs_hz / 1e3, imp_norm * 100.0, color="#0f766e", lw=2.0)
    ax.fill_between(freqs_hz / 1e3, 0, imp_norm * 100.0, where=mask_sub100, color="#0f766e", alpha=0.25,
                    label=f"Banda biologica <100 kHz ({share_sub100:.1f}%)")
    ax.fill_between(freqs_hz / 1e3, 0, imp_norm * 100.0, where=~mask_sub100, color="#b91c1c", alpha=0.20,
                    label=f"Alta frecuencia >=100 kHz ({share_hi100:.1f}%)")
    ax.axvline(100.0, color="#b91c1c", ls="--", lw=1.3)
    ax.set_title(f"C. Importancia Espectral ({attr_res['method']})", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Frecuencia (kHz)"); ax.set_ylabel("Peso relativo (%)")
    ax.grid(True, which="both", ls="--", alpha=0.3); ax.legend(fontsize=8.5)

    # Panel D: Desglose de importancia por canal de entrada
    ax = axes[1, 1]
    chan_colors = ["#0f766e", "#d97706", "#1d4ed8", "#7c3aed"]
    tot_sum = max(float(imp_per_freq_chan.sum()), 1e-12)
    for c_idx, cname in enumerate(feat_names):
        c_curve = 100.0 * imp_per_freq_chan[:, c_idx] / tot_sum
        ax.semilogx(freqs_hz / 1e3, c_curve, lw=1.7, color=chan_colors[c_idx % len(chan_colors)],
                    label=f"{cname} ({c_curve.sum():.1f}%)")
    ax.axvline(100.0, color="#b91c1c", ls="--", lw=1.1, alpha=0.7)
    ax.set_title("D. Contribucion Espectral por Canal de Entrada", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Frecuencia (kHz)"); ax.set_ylabel("Peso relativo (%)")
    ax.grid(True, which="both", ls="--", alpha=0.3); ax.legend(fontsize=8.5)

    fig.suptitle(f"BiSweep-GRU [{loss_mode.upper()}] + Explicabilidad Espectral — {npz_path.name}", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = out_dir / "fig_bisweep_gru_resultados_y_shap.png"
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)

    print(f"Artefactos guardados en: {out_dir}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Entrena BiSweep-GRU + SHAP espectral sobre dataset DRT .npz")
    parser.add_argument("--npz", type=Path, required=True, help="Ruta al dataset .npz (3000 muestras)")
    parser.add_argument("--out-dir", type=Path, default=Path("resultados_bisweep_gru_drt"))
    parser.add_argument("--features", choices=["mag_phase", "mag_phase_re_im", "raw_mag_phase"], default="mag_phase_re_im")
    parser.add_argument("--cal-mode", choices=["none", "afe_only", "afe_plus_rc_nom"], default="none")
    parser.add_argument("--r-contact-nom", type=float, default=7000.0)
    parser.add_argument("--loss-mode", choices=["ce", "coral"], default="ce", help="ce=Softmax estandar, coral=Ordinal CORAL")
    parser.add_argument("--hidden-dim", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_and_evaluate(
        args.npz, args.out_dir, args.features, args.cal_mode, args.r_contact_nom, args.loss_mode,
        args.hidden_dim, args.epochs, args.batch_size, args.lr, args.patience, args.seed,
    )


if __name__ == "__main__":
    main()
