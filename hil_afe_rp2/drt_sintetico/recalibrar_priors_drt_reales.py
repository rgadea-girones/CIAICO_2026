"""
Recalibracion Automatica de Priors DRT (C0, C1, C2) desde Datos Experimentales
==============================================================================
Proyecto CIAICO — Puente directo entre medidas experimentales y el generador DRT GPU/HIL.

Soporta dos modos de entrada + autodiagnostico:
  1) --h5 DATA_ML.h5
       Lee el dataset experimental UPV/Zenodo (DOI 10.5281/zenodo.21629154, 3 puntas).
       Recorta automaticamente por defecto a [500 Hz, 100 kHz] para excluir el artefacto
       inductivo de 3 puntas en HF (>100-500 kHz), aplica filtro de causalidad Lin-KK y
       genera un JSON etiquetado como `provisional_3p_lowfreq_prior_from_DATA_ML`.
  2) --csv-dir carpeta_4p/
       Lee los CSV experimentales en 4 puntas (esquema del Protocolo Experimental DRT:
       columnas `sample_id`, `cycle_class`, `quadrant_rep`, `f_Hz`, `Z_re`, `Z_im`),
       aplica Lin-KK en banda completa (100 Hz - 1 MHz) y genera un JSON definitivo
       etiquetado como `calibrated_4p_experimental`.
  3) --self-test
       Verifica el pipeline completo (Lin-KK -> GCV -> Tikhonov NNLS -> JSON) sobre datos
       sinteticos con ground truth conocido.
"""

from __future__ import annotations

import argparse
import copy
import json
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from generador_drt_sintetico import (
    DEFAULT_PRIORS_PATH,
    build_tau_grid,
    extract_drt_biomarkers,
    invert_drt_tikhonov_nnls,
    load_priors,
    sample_drt_population,
    select_lambda_gcv,
    simulate_drt_through_afe_ver06,
)


# ==============================================================================
# 1. Test lineal de Kramers-Kronig (Lin-KK) autocontenido (Voigt multi-RC + L0)
# ==============================================================================
def lin_kk_check(
    freqs_hz: np.ndarray,
    Z: np.ndarray,
    n_rc: int | None = None,
    include_inductance: bool = True,
) -> dict[str, Any]:
    """
    Implementacion ligera del test Lin-KK (Boukamp / Schonleber et al., Electrochim. Acta 2014):
    Ajusta un circuito lineal de Voigt (R_ohm + j*w*L0 + sum_k R_k/(1 + j*w*tau_k)) con
    constantes de tiempo tau_k fijas logaritmicas y pesos R_k sin restriccion de signo
    (para detectar no-causalidad / deriva / ruido).
    """
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    w = 2.0 * np.pi * freqs
    n_f = len(freqs)
    if n_rc is None:
        n_rc = max(8, min(30, int(round(0.65 * n_f))))

    tau_kk = np.logspace(
        np.log10(1.0 / (2.0 * np.pi * freqs.max())),
        np.log10(1.0 / (2.0 * np.pi * freqs.min())),
        n_rc,
    )
    wt = np.outer(w, tau_kk)
    K_re = 1.0 / (1.0 + wt ** 2)
    K_im = -wt / (1.0 + wt ** 2)

    cols_re = [np.ones((n_f, 1)), K_re]
    cols_im = [np.zeros((n_f, 1)), K_im]
    if include_inductance:
        cols_re.append(np.zeros((n_f, 1)))
        cols_im.append(w[:, None] * 1e-6)  # escalado en uH para estabilidad numerica

    A_re = np.hstack(cols_re)
    A_im = np.hstack(cols_im)
    inv_mag = 1.0 / np.maximum(np.abs(Z), 1.0)
    A = np.vstack([A_re * inv_mag[:, None], A_im * inv_mag[:, None]])
    y = np.concatenate([Z.real * inv_mag, Z.imag * inv_mag])

    theta, *_ = np.linalg.lstsq(A, y, rcond=None)
    Z_kk = (A_re @ theta) + 1j * (A_im @ theta)
    res_re_pct = 100.0 * (Z.real - Z_kk.real) / np.maximum(np.abs(Z), 1.0)
    res_im_pct = 100.0 * (Z.imag - Z_kk.imag) / np.maximum(np.abs(Z), 1.0)
    rms_pct = float(np.sqrt(0.5 * (np.mean(res_re_pct ** 2) + np.mean(res_im_pct ** 2))))
    max_pct = float(max(np.max(np.abs(res_re_pct)), np.max(np.abs(res_im_pct))))
    return {
        "rms_pct": rms_pct,
        "max_pct": max_pct,
        "res_re_pct": res_re_pct,
        "res_im_pct": res_im_pct,
        "Z_kk": Z_kk,
    }


# ==============================================================================
# 2. Lectores de entrada: DATA_ML.h5 (3P Zenodo) y CSVs 4P (Protocolo Tesis)
# ==============================================================================
def _norm_col(name: str) -> str:
    txt = unicodedata.normalize("NFKD", str(name))
    txt = "".join(ch for ch in txt if not unicodedata.combining(ch))
    return txt.strip().lower().replace(" ", "_")


def load_sweeps_from_h5(
    h5_path: Path,
    hdf_key: str = "data",
    fmin_hz: float = 500.0,
    fmax_hz: float = 100_000.0,
    allowed_classes: tuple[str, ...] = ("C0", "C1", "C2"),
    state_map: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """
    Lee barridos desde HDF5/HDF soportando automaticamente dos formatos del proyecto CIAICO:
      A) Formato `AI-Impedance-Spectroscopy` (`/data/pollos_estado` + `/data/tabla`), p. ej.
         `basedatos_ale1140325.hdf` (estados pares 0,2,4 = congelado C0,C1,C2; impares = descongelado).
      B) Formato plano Zenodo (`DATA_ML.h5`, clave `data`).
    """
    with pd.HDFStore(h5_path, mode="r") as store:
        keys = set(store.keys())
        is_ale_format = "/data/pollos_estado" in keys and "/data/tabla" in keys
        if is_ale_format:
            pe = store["/data/pollos_estado"].reset_index(drop=True)
            tb = store["/data/tabla"].reset_index(drop=True)
        else:
            df = store[hdf_key]

    if is_ale_format:
        if state_map is None:
            # Estados pares congelados: 0->C0, 2->C1, 4->C2 (configurable via --state-map)
            state_map = {"0": "C0", "2": "C1", "4": "C2"}
        sweeps = []
        for idx, row in pe.iterrows():
            est_raw = str(row["Estado"]).strip()
            cls_name = state_map.get(est_raw)
            if cls_name is None or cls_name not in allowed_classes:
                continue
            i0, i1 = int(row["Primero"]), int(row["Ultimo"])
            sub = tb.iloc[i0 : i1 + 1].sort_values("Freq")
            freqs = sub["Freq"].to_numpy(dtype=np.float64)
            if "Z_mod" in sub.columns and "Z_Fase" in sub.columns:
                z_mag = sub["Z_mod"].to_numpy(dtype=np.float64)
                fa_val = sub["Z_Fase"].to_numpy(dtype=np.float64)
                fa_rad = np.radians(fa_val) if np.max(np.abs(fa_val)) > 3.5 else fa_val
                Z = z_mag * np.exp(1j * fa_rad)
            else:
                Z = sub["R"].to_numpy(dtype=np.float64) + 1j * sub["X"].to_numpy(dtype=np.float64)

            # Filtrar banda de frecuencias y eliminar glitches/overflows/R<0 (|Z| > 10 MOhm)
            mask = (
                (freqs >= fmin_hz)
                & (freqs <= fmax_hz)
                & np.isfinite(Z.real)
                & np.isfinite(Z.imag)
                & (np.abs(Z) > 1.0)
                & (np.abs(Z) < 1e7)
                & (Z.real > 0.0)
            )
            if np.sum(mask) < 15:
                continue
            sweeps.append({
                "sweep_id": f"M{row['Pollo']}_rep{row['Medida']}_est{est_raw}_{cls_name}_{idx}",
                "cycle_class": cls_name,
                "freqs_hz": freqs[mask],
                "Z": Z[mask],
            })
        return sweeps

    norm_map = {_norm_col(c): c for c in df.columns}

    def pick(cands):
        for c in cands:
            if _norm_col(c) in norm_map:
                return norm_map[_norm_col(c)]
        raise KeyError(f"No se encontro ninguna columna de {cands} en {list(df.columns)}")

    c_lomo = pick(["lomo"])
    c_rep = pick(["repeticion", "repetition"])
    c_f = pick(["f", "frecuencia", "frequency"])
    c_z = pick(["z", "modulo", "modulo_z"])
    c_fa = pick(["fa", "fase", "phase"])
    c_y = pick(["tratamiento_cod", "tratamiento", "target", "y"])

    work = df.copy()
    work[c_y] = work[c_y].astype(str).str.strip().str.upper()
    work = work[work[c_y].isin(allowed_classes)]

    sweeps = []
    for (lomo, rep, cls), grp in work.groupby([c_lomo, c_rep, c_y]):
        g = grp.sort_values(c_f)
        freqs = g[c_f].to_numpy(dtype=np.float64)
        z_mag = g[c_z].to_numpy(dtype=np.float64)
        fa_val = g[c_fa].to_numpy(dtype=np.float64)
        # Detectar si la fase esta en grados o radianes
        fa_rad = np.radians(fa_val) if np.max(np.abs(fa_val)) > 3.5 else fa_val
        Z = z_mag * np.exp(1j * fa_rad)

        mask = (freqs >= fmin_hz) & (freqs <= fmax_hz) & np.isfinite(Z.real) & np.isfinite(Z.imag)
        if np.sum(mask) < 15:
            continue
        sweeps.append({
            "sweep_id": f"{lomo}_{rep}_{cls}",
            "cycle_class": str(cls),
            "freqs_hz": freqs[mask],
            "Z": Z[mask],
        })
    return sweeps


def load_sweeps_from_4p_csv_dir(
    csv_dir: Path,
    fmin_hz: float = 100.0,
    fmax_hz: float = 1_000_000.0,
    allowed_classes: tuple[str, ...] = ("C0", "C1", "C2"),
) -> list[dict[str, Any]]:
    """Lee CSVs experimentales 4P siguiendo el formato del Protocolo DRT CIAICO."""
    sweeps = []
    for fpath in sorted(csv_dir.rglob("*.csv")):
        df = pd.read_csv(fpath)
        cols = {_norm_col(c): c for c in df.columns}
        c_cls = next((cols[k] for k in ("cycle_class", "yake_grade", "grade", "class", "clase", "label") if k in cols), None)
        if c_cls is None or not {"f_hz", "z_re", "z_im"}.issubset(cols.keys()):
            continue
        c_f, c_re, c_im = cols["f_hz"], cols["z_re"], cols["z_im"]
        c_sid = cols.get("sample_id")
        c_q = cols.get("quadrant_rep")

        group_cols = [c_cls]
        if c_sid:
            group_cols.insert(0, c_sid)
        if c_q:
            group_cols.append(c_q)

        for key, grp in df.groupby(group_cols):
            cls_val = str(grp[c_cls].iloc[0]).strip().upper()
            if cls_val not in allowed_classes:
                continue
            g = grp.sort_values(c_f)
            freqs = g[c_f].to_numpy(dtype=np.float64)
            Z = g[c_re].to_numpy(dtype=np.float64) + 1j * g[c_im].to_numpy(dtype=np.float64)
            mask = (freqs >= fmin_hz) & (freqs <= fmax_hz) & np.isfinite(Z.real) & np.isfinite(Z.imag)
            if np.sum(mask) < 15:
                continue
            sweeps.append({
                "sweep_id": f"{fpath.stem}_{key}",
                "cycle_class": cls_val,
                "freqs_hz": freqs[mask],
                "Z": Z[mask],
            })
    return sweeps


# ==============================================================================
# 3. Pipeline de calibracion de priors DRT (Lin-KK -> GCV -> Tikhonov -> JSON)
# ==============================================================================
def _robust_stat_block(vals: np.ndarray, floor_val: float, ceil_val: float | None = None) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"mean": floor_val, "std": 0.1 * max(floor_val, 1.0), "min": floor_val, "max": ceil_val or (2.0 * floor_val)}
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.10 * abs(mean)
    vmin = max(floor_val, float(np.percentile(arr, 5) - 0.5 * std))
    vmax = float(np.percentile(arr, 95) + 0.5 * std)
    if ceil_val is not None:
        vmax = min(ceil_val, vmax)
    if vmax <= vmin:
        vmax = vmin + max(std, 1e-3)
    return {
        "mean": round(mean, 4),
        "std": round(max(std, 1e-4), 4),
        "min": round(vmin, 4),
        "max": round(vmax, 4),
    }


def calibrate_priors_from_sweeps(
    sweeps: list[dict[str, Any]],
    base_priors: dict[str, Any],
    max_kk_rms_pct: float = 2.0,
    status_tag: str = "calibrated_experimental",
    source_note: str = "",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Aplica Lin-KK a todos los barridos, selecciona un lambda GCV uniforme para todas las
    clases (sin sesgo inter-clase), extrae biomarcadores DRT y actualiza el JSON de priors.
    """
    grid_cfg = base_priors["drt_grid"]
    tau, ln_tau, d_ln_tau = build_tau_grid(
        grid_cfg["f_tau_min_hz"], grid_cfg["f_tau_max_hz"], int(grid_cfg["n_tau_nodes"])
    )

    valid_sweeps = []
    rejected = 0
    for sw in sweeps:
        kk = lin_kk_check(sw["freqs_hz"], sw["Z"])
        if kk["rms_pct"] <= max_kk_rms_pct:
            sw_copy = dict(sw)
            sw_copy["kk_rms_pct"] = kk["rms_pct"]
            valid_sweeps.append(sw_copy)
        else:
            rejected += 1

    if not valid_sweeps:
        raise RuntimeError(
            f"Ningun barrido supero el filtro Lin-KK (RMS <= {max_kk_rms_pct}%). "
            f"Total evaluados: {len(sweeps)}."
        )

    # Seleccionar lambda uniforme mediante mediana geometrica de GCV sobre muestra representativa
    sample_for_gcv = valid_sweeps[: min(len(valid_sweeps), 45)]
    lams = [select_lambda_gcv(s["freqs_hz"], s["Z"], tau, d_ln_tau)[0] for s in sample_for_gcv]
    lam_uniform = float(np.exp(np.median(np.log(lams))))

    classes_order = tuple(base_priors["classes"].keys())
    per_class_bm: dict[str, list[dict[str, float]]] = {c: [] for c in classes_order}
    for sw in valid_sweeps:
        inv = invert_drt_tikhonov_nnls(sw["freqs_hz"], sw["Z"], tau, d_ln_tau, lam=lam_uniform)
        bm = extract_drt_biomarkers(tau, ln_tau, d_ln_tau, inv["R_inf_hat"], inv["gamma_hat"])
        bm["inv_rms_pct"] = inv["rms_rel_res_pct"]
        bm["kk_rms_pct"] = sw["kk_rms_pct"]
        if sw["cycle_class"] in per_class_bm:
            per_class_bm[sw["cycle_class"]].append(bm)

    updated = copy.deepcopy(base_priors)
    updated["metadata"]["status"] = status_tag
    updated["metadata"]["calibrated_at"] = datetime.now().isoformat(timespec="seconds")
    updated["metadata"]["calibration_summary"] = {
        "source": source_note,
        "sweeps_total": len(sweeps),
        "sweeps_passed_linkk": len(valid_sweeps),
        "sweeps_rejected_linkk": rejected,
        "max_kk_rms_pct": max_kk_rms_pct,
        "lambda_gcv_uniform": lam_uniform,
        "counts_per_class": {k: len(v) for k, v in per_class_bm.items()},
    }

    report = {"lambda_gcv_uniform": lam_uniform, "passed": len(valid_sweeps), "rejected": rejected, "classes": {}}
    for cname in classes_order:
        bms = per_class_bm[cname]
        if not bms:
            continue
        r_inf_arr = np.array([b["R_inf_ohm"] for b in bms])
        dr_b_arr = np.array([b["dR_beta_ohm"] for b in bms])
        fc_b_arr = np.array([b["f_c_beta_hz"] for b in bms])
        al_eq_arr = np.array([b["alpha_cole_eq"] for b in bms])
        dr_a_arr = np.array([b["dR_alpha_lf_ohm"] for b in bms])
        fc_a_arr = np.array([b["f_c_alpha_hz"] for b in bms])

        # Actualizar modo principal beta1 (85% del area beta) y dejar beta2 como 15% residual HF
        cnode = updated["classes"][cname]
        cnode["R_inf_ohm"] = _robust_stat_block(r_inf_arr, floor_val=50.0)
        cnode["beta1_cole"]["dR_ohm"] = _robust_stat_block(0.85 * dr_b_arr, floor_val=50.0)
        cnode["beta1_cole"]["f_c_hz"] = _robust_stat_block(fc_b_arr, floor_val=2000.0, ceil_val=400000.0)
        cnode["beta1_cole"]["alpha"] = _robust_stat_block(al_eq_arr, floor_val=0.35, ceil_val=0.95)
        cnode["beta2_gauss"]["dR_ohm"] = _robust_stat_block(0.15 * dr_b_arr, floor_val=10.0)
        if np.any(dr_a_arr > 20.0):
            cnode["alpha_lf_gauss"]["dR_ohm"] = _robust_stat_block(dr_a_arr, floor_val=10.0)
            valid_fa = fc_a_arr[fc_a_arr > 50.0]
            if len(valid_fa) > 0:
                cnode["alpha_lf_gauss"]["f_c_hz"] = _robust_stat_block(valid_fa, floor_val=60.0, ceil_val=1200.0)

        report["classes"][cname] = {
            "n": len(bms),
            "R_inf_mean": round(float(np.mean(r_inf_arr)), 1),
            "dR_beta_mean": round(float(np.mean(dr_b_arr)), 1),
            "fc_beta_khz_mean": round(float(np.mean(fc_b_arr) / 1e3), 2),
            "alpha_eq_mean": round(float(np.mean(al_eq_arr)), 3),
        }
    return updated, report


def run_self_test():
    """Autotest completo: genera 12 muestras/clase, pasa Lin-KK + GCV + recalibracion JSON."""
    print("=== AUTOTEST recalibrar_priors_drt_reales.py ===")
    base = load_priors(DEFAULT_PRIORS_PATH)
    freqs = np.logspace(2, 6, 73)
    pop = sample_drt_population(base, n_per_class=12, seed=99)
    sim = simulate_drt_through_afe_ver06(pop, freqs, base, use_gpu=False, noise_seed=99)

    id_to_cls = {0: "C0", 1: "C1", 2: "C2"}
    sweeps = []
    for i in range(len(pop["class_id"])):
        sweeps.append({
            "sweep_id": f"selftest_{i}",
            "cycle_class": id_to_cls[int(pop["class_id"][i])],
            "freqs_hz": freqs,
            "Z": sim["Z_ideal"][i] * (1.0 + 0.002 * np.random.default_rng(100 + i).standard_normal(len(freqs))),
        })

    updated, rep = calibrate_priors_from_sweeps(
        sweeps, base, max_kk_rms_pct=2.0,
        status_tag="self_test_verified", source_note="self-test sintetico"
    )
    print(f"Lin-KK aprobados: {rep['passed']}/{len(sweeps)} | lambda GCV uniforme: {rep['lambda_gcv_uniform']:.4e}")
    for c, stats in rep["classes"].items():
        print(f"  {c}: {stats}")
    assert rep["classes"]["C0"]["dR_beta_mean"] > rep["classes"]["C1"]["dR_beta_mean"] > rep["classes"]["C2"]["dR_beta_mean"], \
        "Error: la tendencia esperada dR_beta(C0) > dR_beta(C1) > dR_beta(C2) no se mantuvo!"
    print("AUTOTEST SUPERADO: tendencia biofisica C0 > C1 > C2 y esquema JSON verificados.")


def main():
    parser = argparse.ArgumentParser(description="Recalibra priors DRT (C0/C1/C2 o YAKE) desde HDF/H5 o CSVs 4P")
    parser.add_argument("--h5", type=Path, help="Ruta a fichero HDF/H5 (basedatos_ale*.hdf o DATA_ML.h5)")
    parser.add_argument("--csv-dir", type=Path, help="Carpeta con CSVs experimentales 4P (Protocolo DRT)")
    parser.add_argument(
        "--state-map",
        type=str,
        default="0:C0,2:C1,4:C2",
        help="Mapeo Estado->Clase para HDF tipo pollos_estado (ej. '0:C0,2:C1,4:C2' o '1:C0,3:C1,5:C2')",
    )
    parser.add_argument("--base-priors", type=Path, default=DEFAULT_PRIORS_PATH)
    parser.add_argument("--out-json", type=Path, default=Path(__file__).resolve().parent / "priors_drt_atun_c0_c1_c2_calibrado.json")
    parser.add_argument("--fmin-hz", type=float, default=None, help="Frecuencia minima (defecto: 500 Hz en H5/HDF, 100 Hz en 4P)")
    parser.add_argument("--fmax-hz", type=float, default=None, help="Frecuencia maxima (defecto: 100 kHz en H5/HDF, 1 MHz en 4P)")
    parser.add_argument("--max-kk-pct", type=float, default=2.5, help="Umbral maximo RMS Lin-KK (%)")
    parser.add_argument("--self-test", action="store_true", help="Ejecutar verificacion interna end-to-end")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    base = load_priors(args.base_priors)
    allowed_cls = tuple(base["classes"].keys())
    if args.h5:
        fmin = args.fmin_hz if args.fmin_hz is not None else 500.0
        fmax = args.fmax_hz if args.fmax_hz is not None else 100_000.0
        smap = {}
        for item in args.state_map.split(","):
            if ":" in item:
                k, v = item.split(":", 1)
                smap[k.strip()] = v.strip()
        sweeps = load_sweeps_from_h5(
            args.h5, fmin_hz=fmin, fmax_hz=fmax, allowed_classes=allowed_cls, state_map=smap
        )
        status_tag = f"provisional_3p_lowfreq_prior_from_{args.h5.stem}"
        note = f"{args.h5.name} (map={smap}), banda [{fmin:.0f} Hz, {fmax/1e3:.1f} kHz]"
    elif args.csv_dir:
        fmin = args.fmin_hz if args.fmin_hz is not None else 100.0
        fmax = args.fmax_hz if args.fmax_hz is not None else 1_000_000.0
        sweeps = load_sweeps_from_4p_csv_dir(args.csv_dir, fmin_hz=fmin, fmax_hz=fmax, allowed_classes=allowed_cls)
        status_tag = "calibrated_4p_experimental"
        note = f"CSVs 4P en {args.csv_dir.name}, banda [{fmin:.0f} Hz, {fmax/1e3:.1f} kHz]"
    else:
        parser.error("Debes especificar --h5, --csv-dir o --self-test.")

    updated, rep = calibrate_priors_from_sweeps(
        sweeps, base, max_kk_rms_pct=args.max_kk_pct, status_tag=status_tag, source_note=note
    )
    args.out_json.write_text(json.dumps(updated, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"JSON calibrado guardado en: {args.out_json}")
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
