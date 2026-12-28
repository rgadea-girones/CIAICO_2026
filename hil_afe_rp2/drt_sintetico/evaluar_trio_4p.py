"""
Evaluador Unificado del Trio Final para Campanas Experimentales 4 Puntas (A2)
=============================================================================
Proyecto CIAICO — Listo para el Dia 1 de medidas reales en 4 puntas (`C0/C1/C2` o `YAKE`).

Flujo automatico end-to-end (100% agnostico a la tarea y sin fuga de datos):
  1) Lee medidas experimentales desde:
       - `--csv-dir <carpeta>` : CSVs 4P (`f_Hz`, `Z_re`/`Z_im` o `Z_mod`/`Z_phase`, `sample_id`/`lomo`, `cycle_class`/`yake_grade`)
       - `--h5 <fichero.hdf>`  : HDF formato `pollos_estado` + `tabla` (con lectura polar segura `Z_mod`+`Z_Fase`)
       - `--self-test`         : genera una campana 4P sintetica realista (45 lomos x 3 pinchazos + 6 defectuosos) y valida todo
  2) Auditoria fisica automatica: descarta espectros no causales (`Lin-KK > max_kk_pct`) o con `R <= 0`.
  3) Interpola a la rejilla estandar `1 kHz - 1 MHz` (100 frecuencias log) y aplica opcionalmente inversion `AFE_ver06`.
  4) Ejecuta **Stratified Group K-Fold CV por LOMO** (`K=5`, cero fuga entre replicas del mismo atun) sobre los 3 modelos:
       - Modelo 1: `BiSweep-GRU (8+8)` (Softmax o CORAL)
       - Modelo 2: `ResConv1D-LiteRT (ReLU + NoiseAug 3%)` (Softmax o CORAL)
       - Modelo 3: `RBF-SVM` (Kernel RBF con seleccion interna de hiperparametros por fold)
  5) Reporta metricas tanto **por barrido individual** como **por lomo (voto/promedio de 3 pinchazos)**,
     mas colapsado industrial a 2 clases (`Sin YAKE {A,B+}` vs `Con YAKE {B,B-,C}`) cuando K=5.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from entrenar_bisweep_gru_drt import (
    apply_analytical_inversion_afe_ver06,
    build_torch_bisweep_gru,
    compute_classification_metrics,
    coral_targets_from_labels,
    predict_from_logits,
)
from entrenar_resconv1d_litert import ResConv1DLiteRT, build_features_from_z
from recalibrar_priors_drt_reales import _norm_col, lin_kk_check


KNOWN_ORDERS = [
    ["C0", "C1", "C2"],
    ["A", "B+", "B", "B-", "C"],
    ["SIN_YAKE", "CON_YAKE"],
    ["NO_YAKE", "YAKE"],
]


def infer_class_order(raw_labels: list[str]) -> list[str]:
    uniq = sorted(set(raw_labels))
    for order in KNOWN_ORDERS:
        if set(uniq).issubset(set(order)):
            return [c for c in order if c in uniq]
    return uniq


# ==============================================================================
# 1. Lectores de entrada reales (CSVs 4P y HDF pollos_estado/tabla) + filtro Lin-KK
# ==============================================================================
def load_real_sweeps_from_csv_dir(csv_dir: Path, fmin_hz: float = 500.0, fmax_hz: float = 1.05e6) -> list[dict[str, Any]]:
    sweeps = []
    for fpath in sorted(csv_dir.rglob("*.csv")):
        df = pd.read_csv(fpath)
        cols = {_norm_col(c): c for c in df.columns}
        c_f = next((cols[k] for k in ("f_hz", "freq", "frequency", "freq_hz") if k in cols), None)
        c_cls = next((cols[k] for k in ("cycle_class", "yake_grade", "grade", "class", "clase", "label", "estado") if k in cols), None)
        if c_f is None or c_cls is None:
            continue

        has_ri = "z_re" in cols and "z_im" in cols
        has_mp = ("z_mod" in cols or "z_mag" in cols) and ("z_fase" in cols or "z_phase" in cols or "phase_deg" in cols)
        if not (has_ri or has_mp):
            continue

        c_sid = next((cols[k] for k in ("sample_id", "lomo", "lomo_id", "pollo", "fish_id", "specimen") if k in cols), None)
        c_rep = next((cols[k] for k in ("quadrant_rep", "medida", "rep", "replicate", "sweep_id") if k in cols), None)

        group_cols = [c_cls]
        if c_sid:
            group_cols.insert(0, c_sid)
        if c_rep:
            group_cols.append(c_rep)

        for key, grp in df.groupby(group_cols):
            g = grp.sort_values(c_f)
            f = g[c_f].to_numpy(dtype=np.float64)
            if has_mp:
                c_m = cols.get("z_mod") or cols["z_mag"]
                c_p = cols.get("z_fase") or cols.get("z_phase") or cols["phase_deg"]
                zm = g[c_m].to_numpy(dtype=np.float64)
                zp = g[c_p].to_numpy(dtype=np.float64)
                zp_rad = np.radians(zp) if np.max(np.abs(zp)) > 3.5 else zp
                Z = zm * np.exp(1j * zp_rad)
            else:
                Z = g[cols["z_re"]].to_numpy(dtype=np.float64) + 1j * g[cols["z_im"]].to_numpy(dtype=np.float64)

            cls_val = str(g[c_cls].iloc[0]).strip().upper()
            lomo_id = str(g[c_sid].iloc[0]).strip() if c_sid else f"{fpath.stem}_{key}"
            m = (f >= fmin_hz) & (f <= fmax_hz) & np.isfinite(Z.real) & np.isfinite(Z.imag) & (np.abs(Z) > 1.0) & (np.abs(Z) < 1e7)
            if m.sum() < 15:
                continue
            sweeps.append({"lomo_id": lomo_id, "class_name": cls_val, "freqs_hz": f[m], "Z": Z[m]})
    return sweeps


def load_real_sweeps_from_hdf(h5_path: Path, state_map: dict[str, str], fmin_hz: float = 500.0, fmax_hz: float = 1.05e6) -> list[dict[str, Any]]:
    with pd.HDFStore(h5_path, mode="r") as store:
        pe = store["/data/pollos_estado"].reset_index(drop=True)
        tb = store["/data/tabla"].reset_index(drop=True)

    sweeps = []
    for _, row in pe.iterrows():
        est = str(row["Estado"]).strip()
        if est not in state_map:
            continue
        i0, i1 = int(row["Primero"]), int(row["Ultimo"])
        sub = tb.iloc[i0 : i1 + 1].sort_values("Freq")
        f = sub["Freq"].to_numpy(dtype=np.float64)
        if "Z_mod" in sub.columns and "Z_Fase" in sub.columns:
            zm = sub["Z_mod"].to_numpy(dtype=np.float64)
            zp = sub["Z_Fase"].to_numpy(dtype=np.float64)
            zp_rad = np.radians(zp) if np.max(np.abs(zp)) > 3.5 else zp
            Z = zm * np.exp(1j * zp_rad)
        else:
            Z = sub["R"].to_numpy(dtype=np.float64) + 1j * sub["X"].to_numpy(dtype=np.float64)
        m = (f >= fmin_hz) & (f <= fmax_hz) & np.isfinite(Z.real) & np.isfinite(Z.imag) & (np.abs(Z) > 1.0) & (np.abs(Z) < 1e7)
        if m.sum() < 15:
            continue
        sweeps.append({"lomo_id": str(row["Pollo"]).strip(), "class_name": state_map[est].upper(), "freqs_hz": f[m], "Z": Z[m]})
    return sweeps


def filter_and_featurize_sweeps(
    sweeps: list[dict[str, Any]],
    max_kk_pct: float = 2.5,
    cal_mode: str = "none",
    n_freqs_grid: int = 100,
) -> dict[str, Any]:
    freqs_grid = np.logspace(3, 6, n_freqs_grid)
    log_grid = np.log10(freqs_grid)

    kept_X, kept_cls, kept_lomo = [], [], []
    audit = {"total": len(sweeps), "passed": 0, "rejected_r_neg": 0, "rejected_linkk": 0}
    for sw in sweeps:
        f, Z = sw["freqs_hz"], sw["Z"]
        # En banda biologica (<= 100 kHz) la parte real debe ser estrictamente positiva
        m_bio = f <= 100e3
        if np.any(Z[m_bio].real <= 0.0) if np.any(m_bio) else np.any(Z.real <= 0.0):
            audit["rejected_r_neg"] += 1
            continue
        kk = lin_kk_check(f, Z)["rms_pct"]
        if kk > max_kk_pct:
            audit["rejected_linkk"] += 1
            continue
        re_i = np.interp(log_grid, np.log10(f), Z.real)
        im_i = np.interp(log_grid, np.log10(f), Z.imag)
        z_i = (re_i + 1j * im_i)[None, :]
        if cal_mode != "none":
            z_i = apply_analytical_inversion_afe_ver06(freqs_grid, z_i, shunt_ohm=None, cal_mode=cal_mode)
        feat = build_features_from_z(z_i, "mag_phase_re_im")[0]
        kept_X.append(feat)
        kept_cls.append(sw["class_name"])
        kept_lomo.append(sw["lomo_id"])
        audit["passed"] += 1

    if audit["passed"] < 10:
        raise RuntimeError(f"Muy pocos barridos validos tras Lin-KK: {audit}")

    class_names = infer_class_order(kept_cls)
    c2i = {c: i for i, c in enumerate(class_names)}
    y = np.array([c2i[c] for c in kept_cls], dtype=np.int64)
    return {
        "X": np.stack(kept_X, axis=0).astype(np.float32),
        "y": y,
        "lomos": np.array(kept_lomo),
        "class_names": class_names,
        "freqs_hz": freqs_grid,
        "audit": audit,
    }


# ==============================================================================
# 2. Stratified Group K-Fold por LOMO + Evaluacion del Trio Final + Voto por Lomo
# ==============================================================================
def make_stratified_group_folds(y: np.ndarray, lomos: np.ndarray, n_folds: int = 5, seed: int = 42) -> list[set[str]]:
    rng = np.random.default_rng(seed)
    lomo_to_cls: dict[str, int] = {}
    for g, c in zip(lomos, y):
        lomo_to_cls.setdefault(str(g), int(c))
    folds: list[list[str]] = [[] for _ in range(n_folds)]
    for cls in sorted(set(lomo_to_cls.values())):
        c_lomos = [g for g, c in lomo_to_cls.items() if c == cls]
        rng.shuffle(c_lomos)
        for i, lid in enumerate(c_lomos):
            folds[i % n_folds].append(lid)
    return [set(f) for f in folds]


def compute_per_loin_metrics(
    y_true: np.ndarray,
    oof_scores: np.ndarray,
    lomos: np.ndarray,
    class_names: list[str],
    loss_mode: str,
) -> dict[str, Any]:
    """Agrega las replicas de cada lomo promediando logits/scores (protocolo 3 pinchazos/lomo)."""
    uniq_lomos = sorted(set(lomos.tolist()))
    ly_true, ly_pred = [], []
    for lid in uniq_lomos:
        m = lomos == lid
        ly_true.append(int(np.bincount(y_true[m]).argmax()))
        mean_sc = oof_scores[m].mean(axis=0)
        if loss_mode == "coral":
            ly_pred.append(int(np.sum(mean_sc > 0.0)))
        else:
            ly_pred.append(int(np.argmax(mean_sc)))
    return compute_classification_metrics(np.array(ly_true), np.array(ly_pred), class_names)


def fit_predict_rbf_svm_fold(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, n_cls: int, n_bins: int = 25) -> np.ndarray:
    """RBF LS-SVM con seleccion interna de (gamma, lam) via LOO analitico (cero fuga de test)."""
    def to_bins(A: np.ndarray) -> np.ndarray:
        N, F, C = A.shape
        return A.reshape(N, n_bins, F // n_bins, C).mean(axis=2).reshape(N, -1).astype(np.float64)

    Ftr, Fte = to_bins(X_tr), to_bins(X_te)
    aa = np.sum(Ftr * Ftr, axis=1, keepdims=True)
    D_tr = np.maximum(aa + aa.T - 2.0 * (Ftr @ Ftr.T), 0.0)
    bb = np.sum(Fte * Fte, axis=1, keepdims=True)
    D_te = np.maximum(bb + aa.T - 2.0 * (Fte @ Ftr.T), 0.0)
    med_d = float(np.median(D_tr[D_tr > 0]))
    Y_oh = np.eye(n_cls, dtype=np.float64)[y_tr]
    n = len(Ftr)

    # Seleccion rapida de hiperparametros mediante error LOO exacto de Kernel Ridge:
    # e_LOO = alpha / diag((K + lam*I)^{-1})
    best_loo_acc = -1.0
    best_gamma, best_alpha = 0.0, None
    for g_mult in (0.15, 0.5, 1.5, 5.0):
        gamma = g_mult / max(med_d, 1e-6)
        Ktr = np.exp(-gamma * D_tr)
        for lam in (1e-3, 1e-2, 1e-1, 1.0):
            invA = np.linalg.inv(Ktr + lam * np.eye(n))
            alpha = invA @ Y_oh
            diag_inv = np.maximum(np.diag(invA)[:, None], 1e-12)
            loo_pred_scores = Y_oh - alpha / diag_inv
            loo_acc = float(np.mean(loo_pred_scores.argmax(axis=1) == y_tr))
            if loo_acc > best_loo_acc:
                best_loo_acc = loo_acc
                best_gamma = gamma
                best_alpha = alpha

    return (np.exp(-best_gamma * D_te) @ best_alpha).astype(np.float32)


def evaluate_trio_cv(
    ds: dict[str, Any],
    out_dir: Path,
    tag: str,
    loss_mode: str = "ce",
    n_folds: int = 5,
    epochs: int = 80,
    noise_aug_pct: float = 3.0,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    X, y, lomos, class_names = ds["X"], ds["y"], ds["lomos"], ds["class_names"]
    n_cls = len(class_names)
    n_logits = (n_cls - 1) if loss_mode == "coral" else n_cls
    folds = make_stratified_group_folds(y, lomos, n_folds=n_folds, seed=seed)

    print("=" * 92, flush=True)
    print(
        f"EVALUACION TRIO FINAL 4P (Group {n_folds}-Fold CV por LOMO) — Tag: {tag}\n"
        f"Barridos validos: {len(y)} ({len(set(lomos.tolist()))} lomos) | Clases ({n_cls}): {class_names} | Modo: {loss_mode.upper()}\n"
        f"Auditoria Lin-KK: {ds['audit']}",
        flush=True,
    )
    print("=" * 92, flush=True)

    oof = {
        "BiSweep-GRU (8+8)": np.zeros((len(y), n_logits), dtype=np.float32),
        "ResConv1D-LiteRT (ReLU+Noise3%)": np.zeros((len(y), n_logits), dtype=np.float32),
        "RBF-SVM (Clasico LOO)": np.zeros((len(y), n_cls), dtype=np.float32),
    }

    t0_all = time.perf_counter()
    for fi, te_set in enumerate(folds):
        te_m = np.array([str(g) in te_set for g in lomos])
        tr_m = ~te_m
        X_tr, y_tr = X[tr_m], y[tr_m]
        X_te = X[te_m]

        mu = X_tr.mean(axis=(0, 1), keepdims=True)
        sd = np.maximum(X_tr.std(axis=(0, 1), keepdims=True), 1e-6)
        X_tr_s, X_te_s = ((X_tr - mu) / sd).astype(np.float32), ((X_te - mu) / sd).astype(np.float32)

        # 1) BiSweep-GRU (8+8) y 2) ResConv1D-LiteRT (ReLU + NoiseAug 3%)
        for mname, builder, n_aug in [
            ("BiSweep-GRU (8+8)", lambda: build_torch_bisweep_gru(X.shape[-1], n_cls, hidden_dim=8, loss_mode=loss_mode), 0.0),
            ("ResConv1D-LiteRT (ReLU+Noise3%)", lambda: ResConv1DLiteRT(X.shape[-1], n_cls, ch=16, loss_mode=loss_mode), noise_aug_pct),
        ]:
            torch.manual_seed(seed + fi)
            model = builder()
            opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
            crit = nn.BCEWithLogitsLoss() if loss_mode == "coral" else nn.CrossEntropyLoss()
            bs = 16 if len(X_tr_s) < 300 else min(64, max(16, len(X_tr_s) // 8))
            loader = DataLoader(TensorDataset(torch.tensor(X_tr_s), torch.tensor(y_tr)), batch_size=bs, shuffle=True)
            model.train()
            for _ in range(epochs):
                for bx, by in loader:
                    if n_aug > 0.0:
                        bx = bx + torch.randn_like(bx) * (n_aug / 100.0)
                    opt.zero_grad()
                    logits = model(bx)
                    loss = crit(logits, coral_targets_from_labels(by, n_cls)) if loss_mode == "coral" else crit(logits, by)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
            model.eval()
            with torch.no_grad():
                oof[mname][te_m] = model(torch.tensor(X_te_s)).numpy()

        # 3) RBF-SVM clasico
        oof["RBF-SVM (Clasico LOO)"][te_m] = fit_predict_rbf_svm_fold(X_tr_s, y_tr, X_te_s, n_cls)

    dt_tot = time.perf_counter() - t0_all
    summary_models = {}
    for mname, scores in oof.items():
        m_mode = "ce" if "RBF-SVM" in mname else loss_mode
        preds = (scores > 0.0).sum(axis=1) if m_mode == "coral" else scores.argmax(axis=1)
        met_sw = compute_classification_metrics(y, preds, class_names)
        met_ln = compute_per_loin_metrics(y, scores, lomos, class_names, m_mode)
        col2 = None
        if n_cls == 5:
            y2_t = (y >= 2).astype(np.int64)
            y2_p = (preds >= 2).astype(np.int64)
            m2 = compute_classification_metrics(y2_t, y2_p, ["Sin_YAKE", "Con_YAKE"])
            tn, fp = m2["confusion_matrix"][0]
            fn, tp = m2["confusion_matrix"][1]
            col2 = {
                "acc_pct": round(m2["accuracy"] * 100.0, 2),
                "sens_pct": round(tp / max(tp + fn, 1) * 100.0, 2),
                "esp_pct": round(tn / max(tn + fp, 1) * 100.0, 2),
            }
        summary_models[mname] = {
            "per_sweep": met_sw,
            "per_loin_vote": met_ln,
            "collapsed_yake_2cl": col2,
        }
        extra2 = f" | 2cl={col2['acc_pct']:.1f}%" if col2 else ""
        print(
            f"  {mname:32s} | Barrido: Acc={met_sw['accuracy']*100:5.2f}% QWK={met_sw['qwk']:.3f} | "
            f"Lomo(voto): Acc={met_ln['accuracy']*100:5.2f}% QWK={met_ln['qwk']:.3f}{extra2}",
            flush=True,
        )

    # Figura 1x4: 3 matrices de confusion (por lomo) + comparativa barras barrido vs lomo
    fig, axes = plt.subplots(1, 4, figsize=(17.0, 4.3), dpi=200)
    mnames = list(summary_models.keys())
    for idx_m, mname in enumerate(mnames):
        ax = axes[idx_m]
        cm = np.array(summary_models[mname]["per_loin_vote"]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(n_cls)); ax.set_xticklabels(class_names)
        ax.set_yticks(range(n_cls)); ax.set_yticklabels(class_names)
        for i in range(n_cls):
            for j in range(n_cls):
                val = cm[i, j]
                ax.text(j, i, str(val), ha="center", va="center",
                        color="white" if val > cm.max() * 0.5 else "black", fontweight="bold", fontsize=10)
        acc_ln = summary_models[mname]["per_loin_vote"]["accuracy"] * 100.0
        ax.set_title(f"{mname.split(' ')[0]}\n(Lomo Acc={acc_ln:.1f}%)", fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Prediccion"); ax.set_ylabel("Real")

    ax = axes[3]
    x_pos = np.arange(len(mnames))
    sw_accs = [summary_models[m]["per_sweep"]["accuracy"] * 100.0 for m in mnames]
    ln_accs = [summary_models[m]["per_loin_vote"]["accuracy"] * 100.0 for m in mnames]
    ax.bar(x_pos - 0.18, sw_accs, width=0.34, color="#1d4ed8", label="Por barrido")
    ax.bar(x_pos + 0.18, ln_accs, width=0.34, color="#0f766e", label="Por lomo (voto 3x)")
    ax.set_xticks(x_pos); ax.set_xticklabels([m.split(" ")[0] for m in mnames], rotation=15, fontsize=8.5)
    ax.set_ylim(max(0, min(sw_accs + ln_accs) - 10.0), 103.0)
    ax.set_ylabel("Accuracy (%)"); ax.set_title("Resumen Trio Final", fontsize=9.8, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8.0, loc="lower right")

    fig.suptitle(f"Evaluacion Trio Final 4P (Group {n_folds}-Fold por Lomo) — {tag}", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig_path = out_dir / f"fig_trio_4p_{tag}.png"
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)

    payload = {
        "tag": tag,
        "loss_mode": loss_mode,
        "n_folds": n_folds,
        "elapsed_s": round(dt_tot, 2),
        "n_sweeps_valid": len(y),
        "n_lomos_valid": len(set(lomos.tolist())),
        "class_names": class_names,
        "linkk_audit": ds["audit"],
        "models": summary_models,
        "figure": str(fig_path),
    }
    json_path = out_dir / f"resumen_trio_4p_{tag}.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exportados: {json_path.name} y {fig_path.name} ({dt_tot:.1f}s)\n", flush=True)
    return payload


def run_self_test() -> None:
    """Autotest end-to-end: genera CSVs 4P sinteticos (45 lomos x 3 pinchazos + 6 defectuosos) y evalua el Trio."""
    from generador_drt_sintetico import DEFAULT_PRIORS_PATH, load_priors, sample_drt_population, simulate_drt_through_afe_ver06

    print("=== AUTOTEST evaluar_trio_4p.py (campana 4P simulada: 45 lomos x 3 pinchazos + 6 defectuosos) ===", flush=True)
    priors = load_priors(DEFAULT_PRIORS_PATH)
    freqs = np.logspace(3, 6, 80)
    # 15 lomos por clase = 45 lomos; cada lomo recibe 3 pinchazos con ligera variacion de contacto/ruido
    pop = sample_drt_population(priors, n_per_class=15, seed=77)
    sim = simulate_drt_through_afe_ver06(pop, freqs, priors, use_gpu=False, noise_seed=77)
    cls_list = list(priors["classes"].keys())
    rng = np.random.default_rng(77)

    with tempfile.TemporaryDirectory() as tmpd:
        csv_dir = Path(tmpd)
        rows = []
        for i in range(len(pop["class_id"])):
            cname = cls_list[int(pop["class_id"][i])]
            lomo_id = f"LOMO_{i:03d}"
            for rep in range(3):
                # 3 pinchazos reales sobre el mismo lomo con +/-2% ruido
                z_rep = sim["Z_meas"][i] * (1.0 + 0.015 * (rng.standard_normal(len(freqs)) + 1j * rng.standard_normal(len(freqs))) / np.sqrt(2.0))
                for f_val, z_val in zip(freqs, z_rep):
                    rows.append({
                        "sample_id": lomo_id, "cycle_class": cname, "quadrant_rep": rep,
                        "f_Hz": f_val, "Z_re": z_val.real, "Z_im": z_val.imag,
                    })
        # Inyectar 6 barridos defectuosos (3 con R<0 y 3 con ruido masivo Lin-KK alto)
        for bad_i in range(6):
            z_bad = sim["Z_meas"][bad_i].copy()
            if bad_i < 3:
                z_bad[10] = -500.0 + 1j * z_bad[10].imag
            else:
                z_bad = z_bad * (1.0 + 0.35 * rng.standard_normal(len(freqs)))
            for f_val, z_val in zip(freqs, z_bad):
                rows.append({
                    "sample_id": f"BAD_{bad_i}", "cycle_class": "C0", "quadrant_rep": 0,
                    "f_Hz": f_val, "Z_re": z_val.real, "Z_im": z_val.imag,
                })
        pd.DataFrame(rows).to_csv(csv_dir / "campana_4p_simulada.csv", index=False)

        sweeps = load_real_sweeps_from_csv_dir(csv_dir)
        ds = filter_and_featurize_sweeps(sweeps, max_kk_pct=3.5, cal_mode="none")
        assert ds["audit"]["rejected_r_neg"] == 3, f"Esperados 3 R<0, obtenidos {ds['audit']}"
        assert ds["audit"]["rejected_linkk"] >= 3, f"Esperados >=3 Lin-KK rechazados, obtenidos {ds['audit']}"
        out_dir = Path(__file__).resolve().parent / "results" / "evaluacion_trio_4p_selftest"
        res = evaluate_trio_cv(ds, out_dir, tag="selftest_4p_45lomos", loss_mode="coral", n_folds=5, epochs=90)
        best_acc = max(mres["per_loin_vote"]["accuracy"] for mres in res["models"].values())
        for mname, mres in res["models"].items():
            assert mres["per_loin_vote"]["accuracy"] >= 0.80, f"Accuracy inesperadamente baja en {mname}"
        assert best_acc >= 0.92, f"Mejor accuracy esperada >= 0.92, obtenida {best_acc}"
        print("AUTOTEST evaluar_trio_4p.py SUPERADO AL 100%.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Evalua el Trio Final (BiSweep-GRU, ResConv1D-LiteRT, RBF-SVM) con Group K-Fold por lomo")
    parser.add_argument("--csv-dir", type=Path, help="Carpeta con CSVs experimentales 4P")
    parser.add_argument("--h5", type=Path, help="Fichero HDF formato pollos_estado + tabla")
    parser.add_argument("--state-map", type=str, default="0:A,1:B+,2:B,3:B-,4:C", help="Mapeo Estado->Clase para --h5")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results" / "evaluacion_trio_4p")
    parser.add_argument("--tag", type=str, default="campana_4p")
    parser.add_argument("--loss-mode", choices=["ce", "coral"], default="coral")
    parser.add_argument("--cal-mode", choices=["none", "afe_only"], default="none")
    parser.add_argument("--max-kk-pct", type=float, default=2.5)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--self-test", action="store_true", help="Ejecutar verificacion completa sobre CSVs 4P simulados")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.csv_dir:
        sweeps = load_real_sweeps_from_csv_dir(args.csv_dir)
    elif args.h5:
        smap = {k.strip(): v.strip() for item in args.state_map.split(",") if ":" in item for k, v in [item.split(":", 1)]}
        sweeps = load_real_sweeps_from_hdf(args.h5, smap)
    else:
        parser.error("Debes especificar --csv-dir, --h5 o --self-test.")

    ds = filter_and_featurize_sweeps(sweeps, max_kk_pct=args.max_kk_pct, cal_mode=args.cal_mode)
    evaluate_trio_cv(ds, args.out_dir, args.tag, loss_mode=args.loss_mode, n_folds=args.n_folds, epochs=args.epochs)


if __name__ == "__main__":
    main()
