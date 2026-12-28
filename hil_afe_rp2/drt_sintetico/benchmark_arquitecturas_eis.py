"""
Benchmark Multi-Arquitectura para Espectroscopia de Bioimpedancia (EIS) — Proyecto CIAICO
=========================================================================================
Compara en igualdad exacta de condiciones (mismo split seed=42, mismo scaler solo-train,
mismo conjunto de test de 600 muestras) 9 familias de modelos sobre C0/C1/C2 (o YAKE):

  1. BiSweep-GRU (8+8)       [Referencia actual CIAICO, ~995 params]
  2. BiSweep-GRU (16+16)     [Prueba de capacidad recurrente, ~3.2k params]
  3. BiSweep-LSTM (8+8)      [Celda LSTM bidireccional, ~1.3k params]
  4. TCN-1D Ligera           [Conv1D dilatada iso-parametros (~1.1k params), sin lazo recurrente]
  5. ResConv1D Multi-Escala  [Conv1D residual + dilataciones 1,2,4,8 + Avg/MaxPool, ~3.6k params]
  6. Hibrida CNN+BiGRU       [Conv1D Stem (stride 2 -> 50 pasos) + BiGRU(8+8), ~1.6k params]
  7. ResMLP Espectral        [Mezcla global directa entre todas las frecuencias, estilo ANN-PE]
  8. Mini-Transformer 1D     [Patch-Attention sobre 10 bandas de frecuencia, 2 cabezas]
  9. RBF-Kernel LS-SVM       [Referencia clasica no neuronal en NumPy/SciPy]

Ademas calcula la **cota teorica de Bayes (QDA Gaussiana)** sobre los parametros DRT ocultos
reales si el `.npz` los incluye, para distinguir el limite intrinseco de solape de los datos
frente al margen real de mejora de la arquitectura neuronal.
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
from torch.utils.data import DataLoader, TensorDataset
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
# 1. Definicion de las arquitecturas candidatas (todas agnosticas a K y F)
# ==============================================================================
class BiSweepLSTM(nn.Module):
    def __init__(self, n_features: int, n_classes: int, hidden_dim: int = 8, dropout: float = 0.25):
        super().__init__()
        self.fwd = nn.LSTM(n_features, hidden_dim, batch_first=True)
        self.bwd = nn.LSTM(n_features, hidden_dim, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim, 16),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(16, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hf, _) = self.fwd(x)
        _, (hb, _) = self.bwd(torch.flip(x, dims=[1]))
        return self.head(torch.cat([hf[-1], hb[-1]], dim=-1))


class CompactTCN1D(nn.Module):
    """Conv1D dilatada ultra-ligera (~1.1k params, presupuesto comparable a BiSweep-GRU 8+8)."""
    def __init__(self, n_features: int, n_classes: int, channels: int = 10, dropout: float = 0.20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_features, channels, kernel_size=5, padding=2, dilation=1),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=4, dilation=4),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=8, dilation=8),
            nn.BatchNorm1d(channels),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(2 * channels, 16),
            nn.GELU(),
            nn.Linear(16, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, F, C] -> [B, C, F]
        h = self.net(x.transpose(1, 2))
        feat = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return self.head(feat)


class ResBlock1D(nn.Module):
    def __init__(self, ch: int, dilation: int):
        super().__init__()
        self.conv1 = nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(ch)
        self.conv2 = nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(ch)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.act(x + h)


class MultiScaleResConv1D(nn.Module):
    """CNN 1D residual multi-escala (captura picos beta1/beta2 y pendientes locales en log-f)."""
    def __init__(self, n_features: int, n_classes: int, ch: int = 16, dropout: float = 0.25):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_features, ch, kernel_size=5, padding=2),
            nn.BatchNorm1d(ch),
            nn.GELU(),
        )
        self.b1 = ResBlock1D(ch, dilation=1)
        self.b2 = ResBlock1D(ch, dilation=2)
        self.b3 = ResBlock1D(ch, dilation=4)
        self.b4 = ResBlock1D(ch, dilation=8)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(2 * ch, 16),
            nn.GELU(),
            nn.Linear(16, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x.transpose(1, 2))
        h = self.b4(self.b3(self.b2(self.b1(h))))
        feat = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return self.head(feat)


class HybridCNNBiGRU(nn.Module):
    """Conv1D Stem (reduce 100 -> 50 pasos extrayendo derivadas) + BiSweep-GRU(8+8)."""
    def __init__(self, n_features: int, n_classes: int, conv_ch: int = 12, hidden_dim: int = 8, dropout: float = 0.25):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_features, conv_ch, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(conv_ch),
            nn.GELU(),
        )
        self.fwd = nn.GRU(conv_ch, hidden_dim, batch_first=True)
        self.bwd = nn.GRU(conv_ch, hidden_dim, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim, 16),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(16, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x.transpose(1, 2)).transpose(1, 2)  # [B, 50, conv_ch]
        _, hf = self.fwd(h)
        _, hb = self.bwd(torch.flip(h, dims=[1]))
        return self.head(torch.cat([hf[-1], hb[-1]], dim=-1))


class SpectralResMLP(nn.Module):
    """
    MLP residual sobre espectro submuestreado a 25 frecuencias + resumen de pendientes.
    100% paralelizable en estilo ANN-PE (sin recurrencia).
    """
    def __init__(self, n_features: int, n_classes: int, n_bins: int = 25, hidden: int = 32, dropout: float = 0.25):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(n_bins)
        in_dim = n_features * n_bins
        self.fc_in = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res1 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.act = nn.GELU()
        self.out = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B, F, C] -> [B, C, 25] -> [B, 25*C]
        p = self.pool(x.transpose(1, 2)).reshape(x.size(0), -1)
        h = self.fc_in(p)
        h = self.act(h + self.res1(h))
        return self.out(h)


class PatchTransformer1D(nn.Module):
    """Mini-Transformer 1D: divide las 100 frecuencias en 10 parches espectrales de 10 puntos."""
    def __init__(self, n_features: int, n_classes: int, d_model: int = 24, nhead: int = 4, n_layers: int = 2, dropout: float = 0.20):
        super().__init__()
        self.patch_conv = nn.Conv1d(n_features, d_model, kernel_size=10, stride=10)  # 100 -> 10 tokens
        self.pos_emb = nn.Parameter(torch.randn(1, 10, d_model) * 0.05)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=2 * d_model,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tok = self.patch_conv(x.transpose(1, 2)).transpose(1, 2) + self.pos_emb  # [B, 10, d]
        h = self.norm(self.encoder(tok))
        return self.head(h.mean(dim=1))


# ==============================================================================
# 2. Clasificador clasico RBF-Kernel LS-SVM (puro NumPy) + Cota Bayes sobre DRT
# ==============================================================================
def eval_rbf_kernel_lssvm(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    X_te: np.ndarray, y_te: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Kernel Ridge / LS-SVM RBF multiclase seleccionando (gamma, reg) SOLO en validacion."""
    t0 = time.perf_counter()
    # Promediar en 25 bandas (100 features) para representacion compacta y estable
    def feat_flat(X: np.ndarray) -> np.ndarray:
        N, F, C = X.shape
        Xr = X.reshape(N, 25, F // 25, C).mean(axis=2)
        return Xr.reshape(N, -1).astype(np.float64)

    Ftr, Fva, Fte = feat_flat(X_tr), feat_flat(X_va), feat_flat(X_te)
    # Matriz de distancias cuadraticas
    def sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        aa = np.sum(A * A, axis=1, keepdims=True)
        bb = np.sum(B * B, axis=1, keepdims=True).T
        return np.maximum(aa + bb - 2.0 * (A @ B.T), 0.0)

    D_tr = sqdist(Ftr, Ftr)
    D_va = sqdist(Fva, Ftr)
    D_te = sqdist(Fte, Ftr)
    med_d = float(np.median(D_tr[D_tr > 0]))
    K_cls = len(class_names)
    Y_oh = np.eye(K_cls, dtype=np.float64)[y_tr]

    best_va_acc = -1.0
    best_cfg = None
    best_alpha = None
    for g_mult in (0.1, 0.3, 1.0, 3.0, 10.0):
        gamma = g_mult / max(med_d, 1e-6)
        Ktr = np.exp(-gamma * D_tr)
        Kva = np.exp(-gamma * D_va)
        for lam in (1e-4, 1e-3, 1e-2, 1e-1):
            A = Ktr + lam * np.eye(len(Ftr))
            alpha = np.linalg.solve(A, Y_oh)
            va_pred = (Kva @ alpha).argmax(axis=1)
            va_acc = float(np.mean(va_pred == y_va))
            if va_acc > best_va_acc:
                best_va_acc = va_acc
                best_cfg = (gamma, lam)
                best_alpha = alpha

    gamma, lam = best_cfg
    te_pred = (np.exp(-gamma * D_te) @ best_alpha).argmax(axis=1)
    dt = time.perf_counter() - t0
    met = compute_classification_metrics(y_te, te_pred, class_names)
    return {
        "name": "RBF-Kernel LS-SVM",
        "family": "Kernel clasico (ARM)",
        "n_params": int(len(Ftr) * K_cls),
        "train_time_s": round(dt, 2),
        "val_acc_pct": round(best_va_acc * 100.0, 2),
        "test_metrics": met,
        "fpga_note": "No FPGA (O(N_sv) en ARM Cortex-A9)",
        "preds": te_pred,
    }


def eval_bayes_oracle_on_true_drt(npz_path: Path, idx_tr: np.ndarray, idx_te: np.ndarray, class_names: list[str]) -> dict[str, Any] | None:
    """Si el .npz guarda parametros biofisicos DRT verdaderos, calcula la cota QDA Gaussiana (techo Bayes)."""
    d = np.load(npz_path, allow_pickle=True)
    cand_keys = [k for k in ("R_inf", "dR_beta1", "fc_beta1", "alpha_beta1", "dR_beta2", "fc_beta2", "dR_alpha") if k in d]
    if len(cand_keys) < 3:
        return None
    feats = []
    for k in cand_keys:
        arr = d[k].astype(np.float64)
        if k in ("R_inf", "dR_beta1", "fc_beta1", "dR_beta2", "fc_beta2", "dR_alpha"):
            arr = np.log10(np.maximum(arr, 1.0))
        feats.append(arr)
    F = np.stack(feats, axis=1)
    y = d["class_id"].astype(np.int64)
    Ftr, ytr = F[idx_tr], y[idx_tr]
    Fte, yte = F[idx_te], y[idx_te]

    # QDA Gaussiana exacta (discriminante cuadratico de Bayes)
    log_probs = []
    for c in range(len(class_names)):
        Fc = Ftr[ytr == c]
        mu = Fc.mean(axis=0)
        cov = np.cov(Fc, rowvar=False) + 1e-6 * np.eye(F.shape[1])
        sign, logdet = np.linalg.slogdet(cov)
        inv_cov = np.linalg.inv(cov)
        diff = Fte - mu[None, :]
        mahal = np.sum((diff @ inv_cov) * diff, axis=1)
        log_probs.append(-0.5 * (logdet + mahal))
    preds = np.stack(log_probs, axis=1).argmax(axis=1)
    met = compute_classification_metrics(yte, preds, class_names)
    return {"keys_used": cand_keys, "metrics": met}


# ==============================================================================
# 3. Entrenamiento homogeneo para todas las redes neuronales PyTorch
# ==============================================================================
def train_torch_candidate(
    name: str,
    family: str,
    fpga_note: str,
    model: nn.Module,
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    X_te: np.ndarray, y_te: np.ndarray,
    r_sp_te: np.ndarray,
    class_names: list[str],
    epochs: int = 120,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    patience: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    loader = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)), batch_size=batch_size, shuffle=True)
    va_x, va_y = torch.tensor(X_va), torch.tensor(y_va)
    te_x = torch.tensor(X_te)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    crit = nn.CrossEntropyLoss()

    best_va_loss = float("inf")
    best_va_acc = 0.0
    best_state = None
    no_imp = 0

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        for bx, by in loader:
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(va_x)
            va_loss = float(crit(va_logits, va_y).item())
            va_acc = float((va_logits.argmax(dim=1) == va_y).float().mean().item())

        if va_loss < best_va_loss - 1e-4:
            best_va_loss = va_loss
            best_va_acc = va_acc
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

    t_inf0 = time.perf_counter()
    with torch.no_grad():
        te_logits = model(te_x)
    dt_inf_ms = (time.perf_counter() - t_inf0) * 1000.0 / len(X_te)
    te_pred = te_logits.argmax(dim=1).numpy()
    met = compute_classification_metrics(y_te, te_pred, class_names)

    # Delta por contacto R_sp
    delta_rsp = 0.0
    if np.any(r_sp_te > 0):
        q25, q75 = np.percentile(r_sp_te, [25, 75])
        delta_rsp = float(np.mean(te_pred[r_sp_te >= q75] == y_te[r_sp_te >= q75]) - np.mean(te_pred[r_sp_te <= q25] == y_te[r_sp_te <= q25])) * 100.0

    cm = np.array(met["confusion_matrix"])
    severe_ext = int(cm[0, -1] + cm[-1, 0]) if len(class_names) >= 3 else int(cm[0, 1] + cm[1, 0])
    ext_lbl = f"{class_names[0]}<->{class_names[-1]}"
    col2_acc = None
    if len(class_names) == 5:
        y2_t = (y_te >= 2).astype(np.int64)
        y2_p = (te_pred >= 2).astype(np.int64)
        col2_acc = round(float(np.mean(y2_t == y2_p)) * 100.0, 2)
    extra_col = f" | 2cl={col2_acc:5.2f}%" if col2_acc is not None else ""
    print(
        f"  {name:24s} | Params={n_params:5d} | Acc={met['accuracy']*100:6.2f}% | "
        f"F1={met['macro_f1']*100:6.2f}% | QWK={met['qwk']:.4f} | Ext({ext_lbl})={severe_ext:3d}"
        f"{extra_col} | dRsp={delta_rsp:+5.2f}% | {dt_train:5.1f}s (ep={ep:3d})",
        flush=True,
    )
    return {
        "name": name,
        "family": family,
        "fpga_note": fpga_note,
        "n_params": n_params,
        "epochs_run": ep,
        "train_time_s": round(dt_train, 2),
        "inf_ms_per_sample_cpu": round(dt_inf_ms, 4),
        "val_acc_pct": round(best_va_acc * 100.0, 2),
        "severe_extreme_errors": severe_ext,
        "collapsed_2class_acc_pct": col2_acc,
        "delta_acc_rsp_pct": round(delta_rsp, 2),
        "test_metrics": met,
    }


def run_benchmark(
    npz_path: Path,
    out_dir: Path,
    tag: str,
    seed: int = 42,
    epochs: int = 120,
    batch_size: int = 64,
    lr: float = 1.5e-3,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_drt_npz(npz_path, feature_mode="mag_phase_re_im", cal_mode="none")
    X, y, class_names = ds["X"], ds["y"], ds["class_names"]
    n_feat, n_cls = X.shape[-1], len(class_names)

    idx_tr, idx_va, idx_te = stratified_train_val_test_split(y, val_ratio=0.20, test_ratio=0.20, seed=seed)
    X_tr, X_va, X_te, _, _ = standardize_sequences(X[idx_tr], X[idx_va], X[idx_te])
    y_tr, y_va, y_te = y[idx_tr], y[idx_va], y[idx_te]
    r_sp_te = ds["meta"]["R_sp"][idx_te]

    print("=" * 104, flush=True)
    print(f"BENCHMARK MULTI-ARQUITECTURA EIS — Escenario: {tag} (N_test={len(y_te)}, Clases={class_names})", flush=True)
    print("=" * 104, flush=True)

    # Cota teorica de Bayes sobre parametros DRT reales (si disponibles)
    oracle = eval_bayes_oracle_on_true_drt(npz_path, idx_tr, idx_te, class_names)
    if oracle is not None:
        om = oracle["metrics"]
        ocm = np.array(om["confusion_matrix"])
        print(
            f"  [TECHO BAYES DRT PURO]   | QDA sobre {len(oracle['keys_used'])} params ocultos | "
            f"Acc={om['accuracy']*100:6.2f}% | F1={om['macro_f1']*100:6.2f}% | QWK={om['qwk']:.4f} | "
            f"Ext={int(ocm[0,-1]+ocm[-1,0])}",
            flush=True,
        )

    candidates = [
        ("BiSweep-GRU (8+8) [Ref]", "Recurrente", "Ya sintetizada Q8.8 (30 ciclos/frec)",
         build_torch_bisweep_gru(n_feat, n_cls, hidden_dim=8, loss_mode="ce")),
        ("BiSweep-GRU (16+16)", "Recurrente", "4x MACs respecto a 8+8 (facil Q8.8)",
         build_torch_bisweep_gru(n_feat, n_cls, hidden_dim=16, loss_mode="ce")),
        ("BiSweep-LSTM (8+8)", "Recurrente", "+33% pesos y estado c_t extra vs GRU",
         BiSweepLSTM(n_feat, n_cls, hidden_dim=8)),
        ("TCN-1D Ligera (iso-p)", "Convolucional 1D", "FIR dilatado puro, SIN lazo h_{t-1}",
         CompactTCN1D(n_feat, n_cls, channels=10)),
        ("ResConv1D Multi-Escala", "Convolucional 1D", "Conv1D residual HLS (mas BRAM/DSP)",
         MultiScaleResConv1D(n_feat, n_cls, ch=16)),
        ("Hibrida CNN+BiGRU", "Hibrida CNN+RNN", "Conv1D stride-2 (50 pasos) + GRU 8+8",
         HybridCNNBiGRU(n_feat, n_cls, conv_ch=12, hidden_dim=8)),
        ("ResMLP Espectral", "MLP Global", "100% compatible ANN-PE (sin recurrencia)",
         SpectralResMLP(n_feat, n_cls, n_bins=25, hidden=32)),
        ("Mini-Transformer 1D", "Atencion", "Softmax QK^T costosa en Zynq-7020",
         PatchTransformer1D(n_feat, n_cls, d_model=24, nhead=4, n_layers=2)),
    ]

    results = []
    for name, fam, fpga_note, model in candidates:
        torch.manual_seed(seed)
        res = train_torch_candidate(
            name, fam, fpga_note, model,
            X_tr, y_tr, X_va, y_va, X_te, y_te, r_sp_te, class_names,
            epochs=epochs, batch_size=batch_size, lr=lr, seed=seed,
        )
        results.append(res)

    # Referencia clasica RBF-Kernel LS-SVM
    lssvm = eval_rbf_kernel_lssvm(X_tr, y_tr, X_va, y_va, X_te, y_te, class_names)
    cm_svm = np.array(lssvm["test_metrics"]["confusion_matrix"])
    lssvm["severe_extreme_errors"] = int(cm_svm[0, -1] + cm_svm[-1, 0]) if len(class_names) >= 3 else int(cm_svm[0, 1] + cm_svm[1, 0])
    te_pred_svm = lssvm.pop("preds", None)
    lssvm["collapsed_2class_acc_pct"] = (
        round(float(np.mean((y_te >= 2) == (te_pred_svm >= 2))) * 100.0, 2)
        if len(class_names) == 5 and te_pred_svm is not None
        else None
    )
    ext_lbl = f"{class_names[0]}<->{class_names[-1]}"
    extra_col = f" | 2cl={lssvm['collapsed_2class_acc_pct']:5.2f}%" if lssvm["collapsed_2class_acc_pct"] is not None else ""
    print(
        f"  {lssvm['name']:24s} | Params={lssvm['n_params']:5d} | Acc={lssvm['test_metrics']['accuracy']*100:6.2f}% | "
        f"F1={lssvm['test_metrics']['macro_f1']*100:6.2f}% | QWK={lssvm['test_metrics']['qwk']:.4f} | "
        f"Ext({ext_lbl})={lssvm['severe_extreme_errors']:3d}{extra_col} | {lssvm['train_time_s']:5.1f}s",
        flush=True,
    )
    results.append(lssvm)

    # Figura comparativa 1x2: Precision vs Parametros (Pareto) y Barras comparativas + Cota Bayes
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=200)
    names_plot = [r["name"] for r in results]
    accs_plot = [r["test_metrics"]["accuracy"] * 100.0 for r in results]
    qwks_plot = [r["test_metrics"]["qwk"] * 100.0 for r in results]
    params_plot = [r["n_params"] for r in results]
    colors_fam = {
        "Recurrente": "#0f766e",
        "Convolucional 1D": "#1d4ed8",
        "Hibrida CNN+RNN": "#7c3aed",
        "MLP Global": "#d97706",
        "Atencion": "#be123c",
        "Kernel clasico (ARM)": "#475569",
    }
    bar_cols = [colors_fam.get(r["family"], "#334155") for r in results]

    ax = axes[0]
    y_pos = np.arange(len(names_plot))
    ax.barh(y_pos, accs_plot, color=bar_cols, alpha=0.88, height=0.62)
    for idx_b, val in enumerate(accs_plot):
        ax.text(val + 0.25, idx_b, f"{val:.2f}%", va="center", fontsize=8.5, fontweight="bold")
    if oracle is not None:
        oacc = oracle["metrics"]["accuracy"] * 100.0
        ax.axvline(oacc, color="#111827", ls="--", lw=1.6, label=f"Cota Bayes DRT puro ({oacc:.2f}%)")
        ax.legend(loc="lower right", fontsize=8.5)
    ax.set_yticks(y_pos); ax.set_yticklabels(names_plot, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(max(0, min(accs_plot) - 6.0), min(102.0, max(accs_plot) + 4.5))
    ax.set_xlabel("Test Accuracy (%)"); ax.set_title(f"A. Accuracy en Test ({tag}, N={len(y_te)})", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3)

    ax = axes[1]
    for r in results:
        c = colors_fam.get(r["family"], "#334155")
        ax.scatter(r["n_params"], r["test_metrics"]["accuracy"] * 100.0, s=95, color=c, edgecolors="black", lw=0.7, zorder=3)
        ax.annotate(
            r["name"].replace(" [Ref]", ""),
            (r["n_params"], r["test_metrics"]["accuracy"] * 100.0),
            textcoords="offset points", xytext=(5, 4), fontsize=7.8,
        )
    if oracle is not None:
        ax.axhline(oracle["metrics"]["accuracy"] * 100.0, color="#111827", ls="--", lw=1.4, label="Cota Bayes DRT puro")
        ax.legend(loc="lower right", fontsize=8.2)
    ax.set_xscale("log")
    ax.set_xlabel("Numero de parametros (escala log)"); ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("B. Frontera Pareto: Precision vs Complejidad HW", fontsize=10.5, fontweight="bold")
    ax.grid(True, which="both", ls="--", alpha=0.3)

    fig.suptitle(f"Benchmark Multi-Arquitectura EIS ({'/'.join(class_names)}) — {tag}", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig_path = out_dir / f"fig_benchmark_arquitecturas_{tag}.png"
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)

    payload = {
        "tag": tag,
        "dataset": str(npz_path),
        "class_names": class_names,
        "bayes_oracle_true_drt": oracle,
        "models": results,
        "figure": str(fig_path),
    }
    json_path = out_dir / f"resumen_benchmark_arquitecturas_{tag}.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Guardado: {json_path.name} y {fig_path.name}\n", flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser(description="Benchmark multi-arquitectura EIS sobre C0/C1/C2 o YAKE")
    parser.add_argument("--npz", type=Path, help="Dataset .npz concreto (si se omite, evalua calibrado_ale y v0_4p)")
    parser.add_argument("--tag", type=str, default="custom")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results" / "benchmark_arquitecturas")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    res_root = Path(__file__).resolve().parent / "results"
    if args.npz:
        run_benchmark(
            args.npz, args.out_dir, args.tag,
            seed=args.seed, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        )
    else:
        for tag in ("calibrado_ale", "v0_4p"):
            run_benchmark(
                res_root / tag / "dataset_drt_c0_c1_c2_3000m_100f.npz",
                args.out_dir,
                tag=tag,
                seed=args.seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
            )


if __name__ == "__main__":
    main()
