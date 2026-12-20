"""
Generador Sintetico DRT para Atun Congelado (C0, C1, C2) — CPU NumPy y GPU PyTorch
==================================================================================
Proyecto CIAICO (EIS 4P + AFE_ver06 + DRT + Emulador HIL 16 polos en Red Pitaya)

Capacidades principales:
  1) Modelo generativo DRT desacoplado por JSON de priors (`priors_drt_atun_c0_c1_c2.json`):
       - Modo principal beta1: DRT analitica cerrada Fuoss-Kirkwood (Cole-Cole exacto con
         factor de depresion alpha -> ensanchamiento natural de gamma(ln tau) al degradarse).
       - Modo secundario beta2: proceso interfacial cristales de hielo/matriz (Lagos-Soto 2026).
       - Modo alfa (<1 kHz): cola de difusion extracelular e interfaz.
  2) Evaluacion vectorizada en CPU (NumPy) o GPU (PyTorch CUDA) acoplando el espectro DRT
     exacto al modelo discreto Tustin @ 125 MSPS de AFE_ver06 + autoshunt + contactos 4P
     asimetricos + ruido equivalente 14 bits.
  3) Compresion exacta a 16 polos para el Emulador HIL (Fase 2, RP#2 Zynq-7020):
       - Proyeccion NNLS del DRT continuo sobre 16 polos logaritmicos.
       - Descomposicion exacta de Foster en serie con R_loop (raices reales garantizadas via
         brentq acotado, precision de maquina) -> banco de 16 celdas Operador Delta COMPARTIDO
         entre Canal V y Canal I (solo 16 DSP48E1 = 7.3% de la Zynq-7020!).
       - Cuantizacion 18 bits (mantisa + shift DSP48E1) y verificacion de error vs DRT continuo.
  4) Validacion de inversion DRT (Tikhonov L2 + NNLS + seleccion automatica de lambda por GCV)
     con ground truth conocido gamma_true(ln tau).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import brentq, lsq_linear

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_PRIORS_PATH = Path(__file__).resolve().parent / "priors_drt_atun_c0_c1_c2.json"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "results"


# ==============================================================================
# 1. Utilidades matematicas DRT: Fuoss-Kirkwood (Cole-Cole exacto) y Gaussiana
# ==============================================================================
def build_tau_grid(f_min_hz: float, f_max_hz: float, n_nodes: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Construye malla logaritmica uniforme en ln(tau), ordenada de tau_min a tau_max."""
    tau_min = 1.0 / (2.0 * np.pi * f_max_hz)
    tau_max = 1.0 / (2.0 * np.pi * f_min_hz)
    ln_tau = np.linspace(np.log(tau_min), np.log(tau_max), n_nodes, dtype=np.float64)
    tau = np.exp(ln_tau)
    d_ln_tau = float(ln_tau[1] - ln_tau[0])
    return tau, ln_tau, d_ln_tau


def fuoss_kirkwood_drt(
    ln_tau: np.ndarray,
    dR_ohm: np.ndarray | float,
    f_c_hz: np.ndarray | float,
    alpha: np.ndarray | float,
) -> np.ndarray:
    """
    DRT analitica exacta de un elemento Cole-Cole Z(w) = dR / (1 + (j*w*tau_0)^alpha):
        gamma(ln tau) = (dR / (2*pi)) * sin((1 - alpha)*pi)
                        / [cosh(alpha * (ln tau - ln tau_0)) - cos((1 - alpha)*pi)]
    Soporta evaluacion escalar (shape [M]) o vectorizada por lotes (shape [N, M]).
    """
    ln_tau_arr = np.asarray(ln_tau, dtype=np.float64)
    dR = np.asarray(dR_ohm, dtype=np.float64)
    f_c = np.asarray(f_c_hz, dtype=np.float64)
    a = np.clip(np.asarray(alpha, dtype=np.float64), 0.15, 0.995)

    ln_tau0 = np.log(1.0 / (2.0 * np.pi * f_c))
    if dR.ndim == 1:
        diff = ln_tau_arr[None, :] - ln_tau0[:, None]
        a_b = a[:, None]
        dR_b = dR[:, None]
    else:
        diff = ln_tau_arr - ln_tau0
        a_b = a
        dR_b = dR

    sin_term = np.sin((1.0 - a_b) * np.pi)
    cos_term = np.cos((1.0 - a_b) * np.pi)
    arg = np.clip(a_b * diff, -40.0, 40.0)
    denom = np.maximum(np.cosh(arg) - cos_term, 1e-12)
    return (dR_b / (2.0 * np.pi)) * (sin_term / denom)


def gaussian_logtau_drt(
    ln_tau: np.ndarray,
    d_ln_tau: float,
    dR_ohm: np.ndarray | float,
    f_c_hz: np.ndarray | float,
    sigma_ln: np.ndarray | float,
) -> np.ndarray:
    """Pico Gaussiano en ln(tau) normalizado para que sum(gamma * d_ln_tau) == dR_ohm."""
    ln_tau_arr = np.asarray(ln_tau, dtype=np.float64)
    dR = np.asarray(dR_ohm, dtype=np.float64)
    f_c = np.asarray(f_c_hz, dtype=np.float64)
    sig = np.maximum(np.asarray(sigma_ln, dtype=np.float64), 0.05)

    ln_tau0 = np.log(1.0 / (2.0 * np.pi * f_c))
    if dR.ndim == 1:
        raw = np.exp(-0.5 * ((ln_tau_arr[None, :] - ln_tau0[:, None]) / sig[:, None]) ** 2)
        area = np.maximum(np.sum(raw, axis=1, keepdims=True) * d_ln_tau, 1e-12)
        return raw * (dR[:, None] / area)
    else:
        raw = np.exp(-0.5 * ((ln_tau_arr - ln_tau0) / sig) ** 2)
        area = max(float(np.sum(raw) * d_ln_tau), 1e-12)
        return raw * (dR / area)


def _sample_trunc_normal(rng: np.random.Generator, spec: dict[str, float], n: int) -> np.ndarray:
    vals = rng.normal(spec["mean"], spec["std"], size=n)
    return np.clip(vals, spec["min"], spec["max"])


# ==============================================================================
# 2. Muestreo de parametros DRT y generacion vectorizada (CPU NumPy / GPU CUDA)
# ==============================================================================
def load_priors(path: Path = DEFAULT_PRIORS_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sample_drt_population(
    priors: dict[str, Any],
    n_per_class: int,
    seed: int = 2026,
    classes_order: tuple[str, ...] | None = None,
) -> dict[str, np.ndarray]:
    """
    Muestrea `n_per_class` realizaciones biofisicas por clase (agnóstico al problema:
    C0/C1/C2, NO_YAKE/YAKE, o cualquier numero K de clases definidas en el JSON de priors),
    generando los espectros DRT verdaderos gamma_true(ln tau) y contactos 4P asimetricos.
    """
    rng = np.random.default_rng(seed)
    if classes_order is None:
        classes_order = tuple(priors["classes"].keys())
    grid_cfg = priors["drt_grid"]
    tau, ln_tau, d_ln_tau = build_tau_grid(
        grid_cfg["f_tau_min_hz"], grid_cfg["f_tau_max_hz"], int(grid_cfg["n_tau_nodes"])
    )
    M = len(tau)
    n_total = n_per_class * len(classes_order)

    class_id = np.zeros(n_total, dtype=np.int64)
    R_inf = np.zeros(n_total, dtype=np.float64)
    b1_dR = np.zeros(n_total, dtype=np.float64)
    b1_fc = np.zeros(n_total, dtype=np.float64)
    b1_alpha = np.zeros(n_total, dtype=np.float64)
    b2_dR = np.zeros(n_total, dtype=np.float64)
    b2_fc = np.zeros(n_total, dtype=np.float64)
    b2_sig = np.zeros(n_total, dtype=np.float64)
    al_dR = np.zeros(n_total, dtype=np.float64)
    al_fc = np.zeros(n_total, dtype=np.float64)
    al_sig = np.zeros(n_total, dtype=np.float64)
    gamma_true = np.zeros((n_total, M), dtype=np.float64)

    for k_idx, cname in enumerate(classes_order):
        cspec = priors["classes"][cname]
        s0 = k_idx * n_per_class
        s1 = s0 + n_per_class

        class_id[s0:s1] = int(cspec["class_id"])
        R_inf[s0:s1] = _sample_trunc_normal(rng, cspec["R_inf_ohm"], n_per_class)

        b1 = cspec["beta1_cole"]
        b1_dR[s0:s1] = _sample_trunc_normal(rng, b1["dR_ohm"], n_per_class)
        b1_fc[s0:s1] = _sample_trunc_normal(rng, b1["f_c_hz"], n_per_class)
        b1_alpha[s0:s1] = _sample_trunc_normal(rng, b1["alpha"], n_per_class)

        b2 = cspec["beta2_gauss"]
        b2_dR[s0:s1] = _sample_trunc_normal(rng, b2["dR_ohm"], n_per_class)
        b2_fc[s0:s1] = _sample_trunc_normal(rng, b2["f_c_hz"], n_per_class)
        b2_sig[s0:s1] = _sample_trunc_normal(rng, b2["sigma_ln"], n_per_class)

        al = cspec["alpha_lf_gauss"]
        al_dR[s0:s1] = _sample_trunc_normal(rng, al["dR_ohm"], n_per_class)
        al_fc[s0:s1] = _sample_trunc_normal(rng, al["f_c_hz"], n_per_class)
        al_sig[s0:s1] = _sample_trunc_normal(rng, al["sigma_ln"], n_per_class)

        g_b1 = fuoss_kirkwood_drt(ln_tau, b1_dR[s0:s1], b1_fc[s0:s1], b1_alpha[s0:s1])
        g_b2 = gaussian_logtau_drt(ln_tau, d_ln_tau, b2_dR[s0:s1], b2_fc[s0:s1], b2_sig[s0:s1])
        g_al = gaussian_logtau_drt(ln_tau, d_ln_tau, al_dR[s0:s1], al_fc[s0:s1], al_sig[s0:s1])
        gamma_true[s0:s1] = g_b1 + g_b2 + g_al

    c4 = priors["contacts_4p"]
    R_fp = 10.0 ** rng.uniform(c4["r_force_log10_min"], c4["r_force_log10_max"], size=n_total)
    R_fn = R_fp * rng.uniform(c4["asymmetry_min"], c4["asymmetry_max"], size=n_total)
    R_sp = 10.0 ** rng.uniform(c4["r_sense_log10_min"], c4["r_sense_log10_max"], size=n_total)
    R_sn = R_sp * rng.uniform(c4["asymmetry_min"], c4["asymmetry_max"], size=n_total)

    return {
        "tau": tau,
        "ln_tau": ln_tau,
        "d_ln_tau": np.array([d_ln_tau], dtype=np.float64),
        "class_id": class_id,
        "R_inf": R_inf,
        "gamma_true": gamma_true,
        "weights_true": gamma_true * d_ln_tau,
        "b1_dR": b1_dR,
        "b1_fc": b1_fc,
        "b1_alpha": b1_alpha,
        "b2_dR": b2_dR,
        "b2_fc": b2_fc,
        "b2_sig": b2_sig,
        "al_dR": al_dR,
        "al_fc": al_fc,
        "al_sig": al_sig,
        "R_fp": R_fp,
        "R_fn": R_fn,
        "R_sp": R_sp,
        "R_sn": R_sn,
    }


def simulate_drt_through_afe_ver06(
    pop: dict[str, np.ndarray],
    freqs_hz: np.ndarray,
    priors: dict[str, Any],
    use_gpu: bool = False,
    noise_seed: int = 2026,
) -> dict[str, Any]:
    """
    Acopla un lote de N espectros DRT (weights_true [N, M] + R_inf [N]) al modelo
    discreto Tustin @ 125 MSPS de AFE_ver06 + autoshunt + contactos 4P + ruido 14b.
    Soporta backend CPU (NumPy BLAS) y GPU (PyTorch CUDA float64).
    """
    afe = priors["afe_ver06"]
    fs = float(priors["hil_16poles"]["fs_hz"])
    ts = 1.0 / fs

    tau = pop["tau"]               # [M]
    p_modes = 1.0 / tau            # [M] rad/s
    weights = pop["weights_true"]  # [N, M] Ohm
    R_inf = pop["R_inf"]           # [N]
    R_fp, R_fn = pop["R_fp"], pop["R_fn"]
    R_sp, R_sn = pop["R_sp"], pop["R_sn"]

    w = 2.0 * np.pi * np.asarray(freqs_hz, dtype=np.float64)  # [F]
    z_inv = np.exp(-1j * w * ts)                              # [F]

    # Kernel modal continuo y Tustin [M, F] (independiente de la muestra -> GEMM rapidisimo!)
    alpha_m = (2.0 * p_modes * ts) / (2.0 + p_modes * ts)     # [M]
    H_tustin_MF = (
        0.5 * alpha_m[:, None] * (1.0 + z_inv[None, :])
        / (1.0 - (1.0 - alpha_m[:, None]) * z_inv[None, :])
    )  # [M, F] complex128
    H_cont_MF = 1.0 / (1.0 + 1j * np.outer(tau, w))           # [M, F] complex128

    r_in_tia = float(afe["r_in_tia_ohm"])
    r_sw_on = float(afe["r_sw_on_ohm"])
    c_s = float(afe["c_u8_off_f"]) + float(afe["c_in_ina_f"])
    c_tz = float(afe["c_tz_total_f"])
    tau_rc = float(afe["r_rc_ohm"]) * float(afe["c_rc_f"])
    tau_ina = 1.0 / (2.0 * np.pi * float(afe["f_p_ina_gd_hz"]))
    tau_844 = 1.0 / (2.0 * np.pi * float(afe["f_p_ad844_hz"]))
    noise_std = float(afe["equiv_rel_noise_std"])

    def tustin_lp(p_val, zinv_val):
        a = (2.0 * p_val * ts) / (2.0 + p_val * ts)
        return (0.5 * a * (1.0 + zinv_val)) / (1.0 - (1.0 - a) * zinv_val)

    p_ina = 1.0 / (tau_rc + tau_ina)
    p_844 = 1.0 / (tau_rc + tau_844)
    H_ina_F = tustin_lp(p_ina, z_inv)  # [F]
    H_844_F = tustin_lp(p_844, z_inv)  # [F]

    if use_gpu:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Se solicito use_gpu=True pero CUDA no esta disponible.")
        dev = torch.device("cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        W_t = torch.tensor(weights, dtype=torch.float64, device=dev)
        Rinf_t = torch.tensor(R_inf, dtype=torch.float64, device=dev)[:, None]
        H_tu_re = torch.tensor(H_tustin_MF.real, dtype=torch.float64, device=dev)
        H_tu_im = torch.tensor(H_tustin_MF.imag, dtype=torch.float64, device=dev)
        H_co_re = torch.tensor(H_cont_MF.real, dtype=torch.float64, device=dev)
        H_co_im = torch.tensor(H_cont_MF.imag, dtype=torch.float64, device=dev)

        # Producto matricial puro [N, M] @ [M, F] en CUDA
        Z_ideal = torch.complex(Rinf_t + W_t @ H_co_re, W_t @ H_co_im)
        Z_drt_tu = torch.complex(Rinf_t + W_t @ H_tu_re, W_t @ H_tu_im)

        z_abs = torch.abs(Z_ideal)
        r_sh = torch.where(
            z_abs > 8000.0, 2000.0,
            torch.where(
                z_abs > 3000.0, 1000.0,
                torch.where(z_abs > 1200.0, 500.0, 100.0),
            ),
        )
        r_sh_eff = r_sh + r_sw_on

        rfp_t = torch.tensor(R_fp, dtype=torch.float64, device=dev)[:, None]
        rfn_t = torch.tensor(R_fn, dtype=torch.float64, device=dev)[:, None]
        rsp_t = torch.tensor(R_sp, dtype=torch.float64, device=dev)[:, None]
        rsn_t = torch.tensor(R_sn, dtype=torch.float64, device=dev)[:, None]
        zinv_t = torch.tensor(z_inv, dtype=torch.complex128, device=dev)[None, :]
        hina_t = torch.tensor(H_ina_F, dtype=torch.complex128, device=dev)[None, :]
        h844_t = torch.tensor(H_844_F, dtype=torch.complex128, device=dev)[None, :]

        r_loop = rfp_t + rfn_t + r_in_tia
        H_tej_v = Z_drt_tu / (r_loop + Z_drt_tu)
        H_tej_i = -r_sh_eff / (r_loop + Z_drt_tu)

        r_th_hf = 1.0 / (1.0 / rfp_t + 2.0 / Rinf_t)
        p_sense = 1.0 / (c_s * (0.5 * (rsp_t + rsn_t) + r_th_hf))
        p_tz = 1.0 / (r_sh_eff * c_tz)

        H_v = H_tej_v * tustin_lp(p_sense, zinv_t) * hina_t
        H_i = H_tej_i * tustin_lp(p_tz, zinv_t) * h844_t
        Z_afe = -r_sh_eff * (H_v / H_i)

        gen = torch.Generator(device=dev).manual_seed(noise_seed)
        n_scale = noise_std * torch.abs(Z_afe)
        Z_meas = Z_afe + n_scale * torch.complex(
            torch.randn(Z_afe.shape, generator=gen, device=dev, dtype=torch.float64),
            torch.randn(Z_afe.shape, generator=gen, device=dev, dtype=torch.float64),
        )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return {
            "Z_meas": Z_meas.cpu().numpy(),
            "Z_afe_clean": Z_afe.cpu().numpy(),
            "Z_ideal": Z_ideal.cpu().numpy(),
            "shunt_ohm": r_sh.cpu().numpy(),
            "elapsed_s": dt,
            "backend": "GPU_CUDA",
        }
    else:
        t0 = time.perf_counter()
        Z_ideal = R_inf[:, None] + (weights @ H_cont_MF)
        Z_drt_tu = R_inf[:, None] + (weights @ H_tustin_MF)

        z_abs = np.abs(Z_ideal)
        r_sh = np.where(
            z_abs > 8000.0, 2000.0,
            np.where(
                z_abs > 3000.0, 1000.0,
                np.where(z_abs > 1200.0, 500.0, 100.0),
            ),
        )
        r_sh_eff = r_sh + r_sw_on

        r_loop = (R_fp + R_fn + r_in_tia)[:, None]
        H_tej_v = Z_drt_tu / (r_loop + Z_drt_tu)
        H_tej_i = -r_sh_eff / (r_loop + Z_drt_tu)

        r_th_hf = 1.0 / (1.0 / R_fp[:, None] + 2.0 / R_inf[:, None])
        p_sense = 1.0 / (c_s * (0.5 * (R_sp[:, None] + R_sn[:, None]) + r_th_hf))
        p_tz = 1.0 / (r_sh_eff * c_tz)

        H_v = H_tej_v * tustin_lp(p_sense, z_inv[None, :]) * H_ina_F[None, :]
        H_i = H_tej_i * tustin_lp(p_tz, z_inv[None, :]) * H_844_F[None, :]
        Z_afe = -r_sh_eff * (H_v / H_i)

        rng_n = np.random.default_rng(noise_seed)
        n_scale = noise_std * np.abs(Z_afe)
        Z_meas = Z_afe + n_scale * (
            rng_n.standard_normal(Z_afe.shape) + 1j * rng_n.standard_normal(Z_afe.shape)
        )
        dt = time.perf_counter() - t0
        return {
            "Z_meas": Z_meas,
            "Z_afe_clean": Z_afe,
            "Z_ideal": Z_ideal,
            "shunt_ohm": r_sh,
            "elapsed_s": dt,
            "backend": "CPU_NUMPY",
        }


# ==============================================================================
# 3. Compresion a 16 polos HIL + Banco Operador Delta compartido (DSP48E1)
# ==============================================================================
def quantize_delta_coeff_dsp48(alpha_k: float, coeff_bits: int = 18) -> tuple[int, int, float]:
    """Codifica alpha_k como mantisa entera de 18 bits con signo + shift binario."""
    max_int = (1 << (coeff_bits - 1)) - 1
    if alpha_k <= 0.0:
        return 0, 0, 0.0
    shift = int(math.floor(math.log2(max_int / alpha_k)))
    m_alpha = int(round(alpha_k * (1 << shift)))
    if m_alpha > max_int:
        m_alpha >>= 1
        shift -= 1
    alpha_q = m_alpha / float(1 << shift)
    return m_alpha, shift, alpha_q


def compress_drt_to_16_poles(
    freqs_fit: np.ndarray,
    Z_target: np.ndarray,
    n_poles: int = 16,
    f_pole_min_hz: float = 120.0,
    f_pole_max_hz: float = 1.2e6,
) -> dict[str, Any]:
    """
    Proyecta cualquier impedancia DRT (incluidos arcos Cole-Cole deprimidos alpha < 1 y
    espectros bimodales beta1+beta2) sobre una base fija de `n_poles` polos logaritmicos
    mediante NNLS ponderado por 1/|Z| (error relativo uniforme en toda la banda).
    """
    f_poles = np.logspace(np.log10(f_pole_min_hz), np.log10(f_pole_max_hz), n_poles)
    q_poles = 2.0 * np.pi * f_poles      # [P] rad/s
    tau_poles = 1.0 / q_poles            # [P] s
    w = 2.0 * np.pi * freqs_fit          # [F]

    wt = np.outer(w, tau_poles)
    K_re = 1.0 / (1.0 + wt ** 2)
    K_im = -wt / (1.0 + wt ** 2)

    A_re = np.hstack([np.ones((len(freqs_fit), 1)), K_re])
    A_im = np.hstack([np.zeros((len(freqs_fit), 1)), K_im])

    inv_mag = 1.0 / np.maximum(np.abs(Z_target), 1.0)
    A = np.vstack([A_re * inv_mag[:, None], A_im * inv_mag[:, None]])
    y = np.concatenate([Z_target.real * inv_mag, Z_target.imag * inv_mag])

    res = lsq_linear(A, y, bounds=(0.0, np.inf))
    r_inf_16 = float(res.x[0])
    w_16 = res.x[1:].astype(np.float64)

    Z_16 = r_inf_16 + (K_re + 1j * K_im) @ w_16
    err_mag_pct = float(np.max(np.abs(np.abs(Z_16) / np.abs(Z_target) - 1.0)) * 100.0)
    err_pha_deg = float(np.max(np.abs(np.degrees(np.angle(Z_16 / Z_target)))))
    return {
        "r_inf_ohm": r_inf_16,
        "f_poles_hz": f_poles,
        "q_poles_rad_s": q_poles,
        "weights_ohm": w_16,
        "Z_16": Z_16,
        "max_err_mag_pct": err_mag_pct,
        "max_err_pha_deg": err_pha_deg,
    }


def foster_series_rloop_to_shared_delta_bank(
    r_inf_ohm: float,
    q_poles_rad_s: np.ndarray,
    weights_ohm: np.ndarray,
    r_loop_ohm: float,
    fs_hz: float = 125e6,
    coeff_bits: int = 18,
) -> dict[str, Any]:
    """
    Teorema de reactancia de Foster aplicado al Emulador HIL (RP#2):
    Dado Z_16(s) = R_inf + sum_k w_k*q_k / (s + q_k) en serie con R_loop:
        F(s) = (R_loop + R_inf) + sum_k w_k*q_k / (s + q_k)
    Todos los polos de 1/F(s) son estrictamente reales negativos (-p_m), intercalados
    exactamente en cada intervalo (q_m, q_{m+1}) y (q_M, sigma_max).
    Hallando cada p_m con brentq 1D (precision ~1e-15 sin polinomios mal condicionados):
        1/F(s) = 1/R_tot_inf - sum_m c_m / (1 + s/p_m),   con c_m > 0!
    Resultado clave para FPGA: los 16 integradores Operador Delta x_m[n] son 100%
    COMPARTIDOS entre Canal V y Canal I:
        H_tej_V(s) = R_inf/R_tot_inf + R_loop   * sum_m c_m / (1 + s/p_m)
        H_tej_I(s) = -R_sh/R_tot_inf + R_sh_eff * sum_m c_m / (1 + s/p_m)
    """
    mask = weights_ohm > 1e-6
    q_act = np.asarray(q_poles_rad_s[mask], dtype=np.float64)
    w_act = np.asarray(weights_ohm[mask], dtype=np.float64)
    order = np.argsort(q_act)
    q_act = q_act[order]
    w_act = w_act[order]
    M_act = len(q_act)

    r_tot_inf = float(r_loop_ohm + r_inf_ohm)
    wq = w_act * q_act

    def F_neg(sigma: float) -> float:
        return r_tot_inf + float(np.sum(wq / (q_act - sigma)))

    p_cl = np.zeros(M_act, dtype=np.float64)
    c_cl = np.zeros(M_act, dtype=np.float64)

    for m in range(M_act):
        lo_q = q_act[m]
        if m < M_act - 1:
            hi_q = q_act[m + 1]
            eps = 1e-12 * (hi_q - lo_q)
            a, b = lo_q + eps, hi_q - eps
        else:
            # Cota superior rigurosa garantizando F(-b) > 0
            span = float(np.sum(wq)) / r_tot_inf
            a = lo_q * (1.0 + 1e-12)
            b = lo_q + 1.5 * span + 1.0
            while F_neg(b) <= 0.0:
                b = lo_q + 2.0 * (b - lo_q)
        pm = float(brentq(F_neg, a, b, xtol=1e-14, rtol=1e-13, maxiter=200))
        p_cl[m] = pm
        # F'(-pm) = -sum(w_k * q_k / (q_k - pm)^2) < 0  =>  c_m = 1 / (pm * |F'(-pm)|)
        df_abs = float(np.sum(wq / ((q_act - pm) ** 2)))
        c_cl[m] = 1.0 / (pm * df_abs)

    # Cuantizacion DSP48E1 (18 bits) para Operador Delta a 125 MSPS
    ts = 1.0 / fs_hz
    g_scale = float(1 << (coeff_bits - 2))  # Q2.16 (todas las ganancias |g| < 1!)
    modes_fpga = []
    for pm, cm in zip(p_cl, c_cl):
        alpha = (2.0 * pm * ts) / (2.0 + pm * ts)
        m_a, sh, alpha_q = quantize_delta_coeff_dsp48(alpha, coeff_bits=coeff_bits)
        g_v_m = r_loop_ohm * cm
        g_v_q = round(g_v_m * g_scale) / g_scale
        modes_fpga.append({
            "p_rad_s": pm,
            "f_p_hz": pm / (2.0 * np.pi),
            "c_m_siemens": cm,
            "alpha_exact": alpha,
            "m_alpha_18b": m_a,
            "shift": sh,
            "alpha_q": alpha_q,
            "g_v_exact": g_v_m,
            "g_v_q18": g_v_q,
        })

    return {
        "n_active_cells": M_act,
        "r_loop_ohm": float(r_loop_ohm),
        "r_inf_ohm": float(r_inf_ohm),
        "r_tot_inf_ohm": r_tot_inf,
        "d0_v": float(r_inf_ohm / r_tot_inf),
        "d0_i_per_rsh": float(-1.0 / r_tot_inf),
        "modes": modes_fpga,
    }


def eval_shared_delta_bank_freq(
    bank: dict[str, Any],
    freqs_hz: np.ndarray,
    r_sh_eff: float,
    fs_hz: float = 125e6,
    quantized: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evalua en frecuencia el banco compartido de <=16 celdas Operador Delta (exacto o 18b)."""
    ts = 1.0 / fs_hz
    w = 2.0 * np.pi * freqs_hz
    z_inv = np.exp(-1j * w * ts)
    r_loop = bank["r_loop_ohm"]

    g_scale = float(1 << 16)
    d0_v = round(bank["d0_v"] * g_scale) / g_scale if quantized else bank["d0_v"]
    d0_i = round((-r_sh_eff / bank["r_tot_inf_ohm"]) * g_scale) / g_scale if quantized else (-r_sh_eff / bank["r_tot_inf_ohm"])

    hv = np.full(len(freqs_hz), d0_v, dtype=np.complex128)
    hi = np.full(len(freqs_hz), d0_i, dtype=np.complex128)

    for m in bank["modes"]:
        a = m["alpha_q"] if quantized else m["alpha_exact"]
        h_lp = (0.5 * a * (1.0 + z_inv)) / (1.0 - (1.0 - a) * z_inv)
        gv = m["g_v_q18"] if quantized else m["g_v_exact"]
        gi_raw = r_sh_eff * m["c_m_siemens"]
        gi = round(gi_raw * g_scale) / g_scale if quantized else gi_raw
        hv += gv * h_lp
        hi += gi * h_lp

    z_rec = -r_sh_eff * (hv / hi)
    return hv, hi, z_rec


# ==============================================================================
# 4. Inversion DRT (Tikhonov L2 + positividad NNLS + GCV) y Biomarcadores
# ==============================================================================
def build_drt_design_matrices(freqs_hz: np.ndarray, tau: np.ndarray, d_ln_tau: float):
    w = 2.0 * np.pi * freqs_hz
    wt = np.outer(w, tau)
    K_re = (1.0 / (1.0 + wt ** 2)) * d_ln_tau
    K_im = (-wt / (1.0 + wt ** 2)) * d_ln_tau
    A_re = np.hstack([np.ones((len(freqs_hz), 1)), K_re])
    A_im = np.hstack([np.zeros((len(freqs_hz), 1)), K_im])
    A_full = np.vstack([A_re, A_im])

    M = len(tau)
    L2 = np.zeros((M - 2, M + 1), dtype=np.float64)
    for i in range(M - 2):
        L2[i, i + 1] = 1.0
        L2[i, i + 2] = -2.0
        L2[i, i + 3] = 1.0
    return A_full, K_re, K_im, L2


def invert_drt_tikhonov_nnls(
    freqs_hz: np.ndarray,
    Z_meas: np.ndarray,
    tau: np.ndarray,
    d_ln_tau: float,
    lam: float = 0.05,
    weight_by_mag: bool = True,
) -> dict[str, Any]:
    """Inversion DRT convexa: min_{theta >= 0} ||W(A theta - y)||^2 + lam ||L2 theta||^2."""
    A_full, K_re, K_im, L2 = build_drt_design_matrices(freqs_hz, tau, d_ln_tau)
    y_vec = np.concatenate([Z_meas.real, Z_meas.imag])

    if weight_by_mag:
        w_row = np.concatenate([1.0 / np.maximum(np.abs(Z_meas), 1.0)] * 2)
        Aw = A_full * w_row[:, None]
        yw = y_vec * w_row
        # Escalar L2 al orden de magnitud de Aw para que lam sea adimensional e invariante a |Z|
        scale_L = float(np.linalg.norm(Aw, ord="fro") / max(np.linalg.norm(L2, ord="fro"), 1e-12))
    else:
        Aw, yw, scale_L = A_full, y_vec, 1.0

    A_reg = np.vstack([Aw, math.sqrt(lam) * scale_L * L2])
    y_reg = np.concatenate([yw, np.zeros(L2.shape[0])])
    res = lsq_linear(A_reg, y_reg, bounds=(0.0, np.inf))
    x_hat = res.x
    R_inf_hat = float(x_hat[0])
    gamma_hat = x_hat[1:]
    Z_fit = R_inf_hat + (K_re + 1j * K_im) @ gamma_hat

    rel_res_re = (Z_meas.real - Z_fit.real) / np.maximum(np.abs(Z_meas), 1.0)
    rel_res_im = (Z_meas.imag - Z_fit.imag) / np.maximum(np.abs(Z_meas), 1.0)
    return {
        "R_inf_hat": R_inf_hat,
        "gamma_hat": gamma_hat,
        "Z_fit": Z_fit,
        "rel_res_re_pct": 100.0 * rel_res_re,
        "rel_res_im_pct": 100.0 * rel_res_im,
        "rms_rel_res_pct": float(100.0 * np.sqrt(0.5 * (np.mean(rel_res_re ** 2) + np.mean(rel_res_im ** 2)))),
    }


def select_lambda_gcv(
    freqs_hz: np.ndarray,
    Z_meas: np.ndarray,
    tau: np.ndarray,
    d_ln_tau: float,
    lam_grid: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Seleccion objetiva de regularizacion lambda mediante GCV (Generalized Cross-Validation)
    sobre la formulacion linealizada ponderada, evitando ajuste manual sesgado entre clases.
    """
    if lam_grid is None:
        lam_grid = np.logspace(-3, 0, 19)
    A_full, _, _, L2 = build_drt_design_matrices(freqs_hz, tau, d_ln_tau)
    y_vec = np.concatenate([Z_meas.real, Z_meas.imag])
    w_row = np.concatenate([1.0 / np.maximum(np.abs(Z_meas), 1.0)] * 2)
    Aw = A_full * w_row[:, None]
    yw = y_vec * w_row
    scale_L = float(np.linalg.norm(Aw, ord="fro") / max(np.linalg.norm(L2, ord="fro"), 1e-12))
    Lw = scale_L * L2

    n_obs = Aw.shape[0]
    AtA = Aw.T @ Aw
    LtL = Lw.T @ Lw
    Aty = Aw.T @ yw

    scores = np.zeros(len(lam_grid), dtype=np.float64)
    for idx, lam in enumerate(lam_grid):
        M_mat = AtA + lam * LtL + 1e-12 * np.eye(AtA.shape[0])
        M_inv = np.linalg.inv(M_mat)
        theta = M_inv @ Aty
        resid = yw - Aw @ theta
        tr_H = float(np.trace(Aw @ M_inv @ Aw.T))
        denom = max((1.0 - tr_H / n_obs) ** 2, 1e-12)
        scores[idx] = float(np.mean(resid ** 2)) / denom

    best_lam = float(lam_grid[int(np.argmin(scores))])
    return best_lam, lam_grid, scores


def extract_drt_biomarkers(
    tau: np.ndarray,
    ln_tau: np.ndarray,
    d_ln_tau: float,
    R_inf_ohm: float,
    gamma: np.ndarray,
) -> dict[str, float]:
    """Extrae los biomarcadores DRT del protocolo CIAICO: R_inf, dR_beta, f_c_beta, sigma_beta, dR_alpha."""
    f_tau = 1.0 / (2.0 * np.pi * tau)
    mask_beta = (f_tau >= 2.0e3) & (f_tau <= 5.0e5)
    mask_alpha = f_tau < 1.5e3

    g_b = gamma[mask_beta]
    ln_b = ln_tau[mask_beta]
    dR_beta = float(np.sum(g_b) * d_ln_tau)
    if dR_beta > 1e-6:
        mu_ln_b = float(np.sum(g_b * ln_b) * d_ln_tau / dR_beta)
        var_ln_b = float(np.sum(g_b * (ln_b - mu_ln_b) ** 2) * d_ln_tau / dR_beta)
        sigma_beta = float(np.sqrt(max(var_ln_b, 1e-6)))
        f_c_beta = float(1.0 / (2.0 * np.pi * np.exp(mu_ln_b)))
    else:
        sigma_beta = 0.0
        f_c_beta = 0.0

    g_a = gamma[mask_alpha]
    ln_a = ln_tau[mask_alpha]
    dR_alpha = float(np.sum(g_a) * d_ln_tau)
    if dR_alpha > 1e-6:
        mu_ln_a = float(np.sum(g_a * ln_a) * d_ln_tau / dR_alpha)
        f_c_alpha = float(1.0 / (2.0 * np.pi * np.exp(mu_ln_a)))
    else:
        f_c_alpha = 0.0

    # Equivalencia aproximada Cole-Cole alpha desde anchura sigma_beta (calibracion empirica Fuoss-Kirkwood)
    # Para Fuoss-Kirkwood: sigma_ln aumenta monotonamente al bajar alpha (alpha=0.85->~0.75, 0.55->~1.55)
    alpha_eq = float(np.clip(1.08 - 0.34 * sigma_beta, 0.35, 0.95))

    return {
        "R_inf_ohm": float(R_inf_ohm),
        "dR_beta_ohm": dR_beta,
        "f_c_beta_hz": f_c_beta,
        "sigma_beta_ln": sigma_beta,
        "alpha_cole_eq": alpha_eq,
        "dR_alpha_lf_ohm": dR_alpha,
        "f_c_alpha_hz": f_c_alpha,
    }


# ==============================================================================
# 5. Ejecucion completa CLI: genera dataset, valida 16 polos HIL + GCV + figuras
# ==============================================================================
def run_full_pipeline(
    priors_path: Path = DEFAULT_PRIORS_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    n_per_class: int = 100,
    n_freqs: int = 100,
    use_gpu: bool = False,
    seed: int = 2026,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    priors = load_priors(priors_path)
    classes_order = tuple(priors["classes"].keys())
    n_classes = len(classes_order)
    task_name = str(priors["metadata"].get("task_name", "drt")).strip()
    freqs = np.logspace(3, 6, n_freqs)  # 1 kHz - 1 MHz (banda CIAICO 4P)
    freqs_drt_full = np.logspace(2, 6, 81)  # 100 Hz - 1 MHz para validar DRT con pico alfa

    print("=" * 76)
    print(f"Generador Sintetico DRT CIAICO — Tarea: {task_name} | Priors: {priors_path.name}")
    print(f"Estado de priors : {priors['metadata'].get('status', 'desconocido')}")
    print(f"Clases ({n_classes})       : {', '.join(classes_order)}")
    print(f"Muestras         : {n_per_class} x {n_classes} clases = {n_classes * n_per_class} muestras")
    print("=" * 76)

    # 1) Muestrear poblacion y simular a traves de AFE_ver06 (CPU o GPU)
    pop = sample_drt_population(priors, n_per_class=n_per_class, seed=seed, classes_order=classes_order)
    sim = simulate_drt_through_afe_ver06(pop, freqs, priors, use_gpu=use_gpu, noise_seed=seed)
    print(
        f"[Dataset DRT -> AFE_ver06] {n_classes * n_per_class} muestras x {n_freqs} frec en "
        f"{sim['elapsed_s']*1e3:.2f} ms ({sim['backend']})"
    )

    # 2) Validacion de compresion a 16 polos HIL (banco compartido DSP48E1) para prototipos de cada clase
    hil_cfg = priors["hil_16poles"]
    tau, ln_tau, d_ln_tau = pop["tau"], pop["ln_tau"], float(pop["d_ln_tau"][0])
    f_tau = 1.0 / (2.0 * np.pi * tau)

    hil_export: dict[str, Any] = {
        "metadata": {
            "task_name": task_name,
            "classes": list(classes_order),
            "priors_status": priors["metadata"].get("status", "unknown"),
            "fs_hz": hil_cfg["fs_hz"],
            "n_poles_max": hil_cfg["n_poles"],
            "coeff_bits": hil_cfg["coeff_bits"],
            "architecture": "Shared-State Foster Operator Delta Bank (Canal V y Canal I comparten <=16 DSP48E1)",
        },
        "classes": {},
    }

    proto_data = {}
    print("\n=== VALIDACION HIL 16 POLOS (Operador Delta 18 bits compartido V+I @ 125 MHz) ===")
    for cname in classes_order:
        cid = int(priors["classes"][cname]["class_id"])
        idx_c = np.where(pop["class_id"] == cid)[0]
        # Prototipo medio de cada clase
        gamma_mean = np.mean(pop["gamma_true"][idx_c], axis=0)
        r_inf_mean = float(np.mean(pop["R_inf"][idx_c]))
        w_full = 2.0 * np.pi * freqs_drt_full
        Z_proto_exact = r_inf_mean + (gamma_mean * d_ln_tau) @ (1.0 / (1.0 + 1j * np.outer(tau, w_full)))

        comp = compress_drt_to_16_poles(
            freqs_drt_full, Z_proto_exact,
            n_poles=int(hil_cfg["n_poles"]),
            f_pole_min_hz=float(hil_cfg["f_pole_min_hz"]),
            f_pole_max_hz=float(hil_cfg["f_pole_max_hz"]),
        )
        # Contacto nominal 4P (R_fp=500, R_fn=500, R_in_TIA=50 -> R_loop = 1050 Ohm)
        bank = foster_series_rloop_to_shared_delta_bank(
            comp["r_inf_ohm"], comp["q_poles_rad_s"], comp["weights_ohm"],
            r_loop_ohm=1050.0, fs_hz=float(hil_cfg["fs_hz"]), coeff_bits=int(hil_cfg["coeff_bits"]),
        )
        _, _, Z_bank_q18 = eval_shared_delta_bank_freq(
            bank, freqs_drt_full, r_sh_eff=1007.5, fs_hz=float(hil_cfg["fs_hz"]), quantized=True
        )
        err_q18_mag = float(np.max(np.abs(np.abs(Z_bank_q18) / np.abs(Z_proto_exact) - 1.0)) * 100.0)
        err_q18_pha = float(np.max(np.abs(np.degrees(np.angle(Z_bank_q18 / Z_proto_exact)))))
        print(
            f"  {cname}: {bank['n_active_cells']:2d}/16 celdas activas | "
            f"16p continuo err_max = {comp['max_err_mag_pct']:.4f}%, {comp['max_err_pha_deg']:.4f} deg | "
            f"FPGA Delta 18b err_max = {err_q18_mag:.4f}%, {err_q18_pha:.4f} deg"
        )
        hil_export["classes"][cname] = {
            "n_active_cells": bank["n_active_cells"],
            "max_err_16p_cont_mag_pct": round(comp["max_err_mag_pct"], 5),
            "max_err_fpga_q18_mag_pct": round(err_q18_mag, 5),
            "max_err_fpga_q18_pha_deg": round(err_q18_pha, 5),
            "r_loop_nominal_ohm": bank["r_loop_ohm"],
            "r_inf_16p_ohm": round(bank["r_inf_ohm"], 4),
            "d0_v": bank["d0_v"],
            "d0_i_per_rsh": bank["d0_i_per_rsh"],
            "modes_dsp48": bank["modes"],
        }
        proto_data[cname] = {
            "gamma_true": gamma_mean,
            "r_inf_true": r_inf_mean,
            "Z_exact": Z_proto_exact,
            "Z_bank_q18": Z_bank_q18,
            "comp": comp,
        }

    # 3) Validacion de inversion DRT con lambda uniforme seleccionado por GCV
    print("\n=== VALIDACION DE INVERSION DRT (Tikhonov L2 + NNLS + lambda GCV uniforme) ===")
    rng_inv = np.random.default_rng(seed + 7)
    lam_cands = []
    Z_noisy_protos = {}
    for cname in classes_order:
        z_ex = proto_data[cname]["Z_exact"]
        z_no = z_ex + 0.0025 * np.abs(z_ex) * (
            rng_inv.standard_normal(len(z_ex)) + 1j * rng_inv.standard_normal(len(z_ex))
        )
        Z_noisy_protos[cname] = z_no
        lam_opt, _, _ = select_lambda_gcv(freqs_drt_full, z_no, tau, d_ln_tau)
        lam_cands.append(lam_opt)
    lam_uniform = float(np.exp(np.mean(np.log(lam_cands))))  # media geometrica uniforme para todas las clases
    print(f"  lambda GCV por clase: {[round(x, 6) for x in lam_cands]} -> lambda uniforme = {lam_uniform:.5g}")

    for cname in classes_order:
        inv = invert_drt_tikhonov_nnls(freqs_drt_full, Z_noisy_protos[cname], tau, d_ln_tau, lam=lam_uniform)
        bm_true = extract_drt_biomarkers(tau, ln_tau, d_ln_tau, proto_data[cname]["r_inf_true"], proto_data[cname]["gamma_true"])
        bm_hat = extract_drt_biomarkers(tau, ln_tau, d_ln_tau, inv["R_inf_hat"], inv["gamma_hat"])
        proto_data[cname]["inv"] = inv
        proto_data[cname]["bm_true"] = bm_true
        proto_data[cname]["bm_hat"] = bm_hat
        print(
            f"  {cname}: R_inf {bm_true['R_inf_ohm']:.0f}->{bm_hat['R_inf_ohm']:.0f} Ohm | "
            f"dR_beta {bm_true['dR_beta_ohm']:.0f}->{bm_hat['dR_beta_ohm']:.0f} Ohm | "
            f"fc_beta {bm_true['f_c_beta_hz']/1e3:.1f}->{bm_hat['f_c_beta_hz']/1e3:.1f} kHz | "
            f"RMS res = {inv['rms_rel_res_pct']:.3f}%"
        )

    # 4) Guardar NPZ, JSON de coeficientes 16 polos HIL y figuras de diagnostico
    npz_path = out_dir / f"dataset_drt_{task_name}_{n_classes * n_per_class}m_{n_freqs}f.npz"
    np.savez_compressed(
        npz_path,
        freqs_hz=freqs,
        tau_s=tau,
        d_ln_tau=pop["d_ln_tau"],
        class_names=np.array(classes_order),
        class_id=pop["class_id"],
        Z_meas_re=sim["Z_meas"].real.astype(np.float32),
        Z_meas_im=sim["Z_meas"].imag.astype(np.float32),
        Z_mag=np.abs(sim["Z_meas"]).astype(np.float32),
        Z_phase_deg=np.degrees(np.angle(sim["Z_meas"])).astype(np.float32),
        Z_ideal_re=sim["Z_ideal"].real.astype(np.float32),
        Z_ideal_im=sim["Z_ideal"].imag.astype(np.float32),
        shunt_ohm=sim["shunt_ohm"].astype(np.float32),
        R_inf=pop["R_inf"].astype(np.float32),
        gamma_true=pop["gamma_true"].astype(np.float32),
        b1_dR=pop["b1_dR"].astype(np.float32),
        b1_fc=pop["b1_fc"].astype(np.float32),
        b1_alpha=pop["b1_alpha"].astype(np.float32),
        b2_dR=pop["b2_dR"].astype(np.float32),
        b2_fc=pop["b2_fc"].astype(np.float32),
        R_fp=pop["R_fp"].astype(np.float32),
        R_sp=pop["R_sp"].astype(np.float32),
    )
    hil_json_path = out_dir / f"hil_16poles_coeffs_{task_name}.json"
    hil_json_path.write_text(json.dumps(hil_export, indent=2, ensure_ascii=False), encoding="utf-8")

    # Figura resumen 2x2 (Nyquist dataset, Bode Fase, DRT true vs Tikhonov, Error HIL 16p Q18)
    palette = ["#0f766e", "#d97706", "#b91c1c", "#1d4ed8", "#7c3aed", "#059669"]
    colors = {cname: palette[idx % len(palette)] for idx, cname in enumerate(classes_order)}
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), dpi=220)

    # Panel 1: Nyquist nube sintetica AFE_ver06
    ax = axes[0, 0]
    for cname in classes_order:
        cid = int(priors["classes"][cname]["class_id"])
        idxs = np.where(pop["class_id"] == cid)[0][:25]
        for k, ii in enumerate(idxs):
            lbl = cname if k == 0 else None
            ax.plot(sim["Z_meas"][ii].real / 1e3, -sim["Z_meas"][ii].imag / 1e3,
                    color=colors[cname], alpha=0.35, lw=1.0, label=lbl)
    ax.set_title("A. Dataset Sintetico DRT -> AFE_ver06 4P (Nyquist 1 kHz-1 MHz)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("R (kOhm)"); ax.set_ylabel("-X (kOhm)"); ax.grid(True, ls="--", alpha=0.35); ax.legend()

    # Panel 2: Fase Bode
    ax = axes[0, 1]
    for cname in classes_order:
        cid = int(priors["classes"][cname]["class_id"])
        idxs = np.where(pop["class_id"] == cid)[0]
        ph = np.degrees(np.angle(sim["Z_meas"][idxs]))
        med = np.median(ph, axis=0)
        p10, p90 = np.percentile(ph, [10, 90], axis=0)
        ax.semilogx(freqs / 1e3, med, color=colors[cname], lw=2.0, label=f"{cname} (mediana)")
        ax.fill_between(freqs / 1e3, p10, p90, color=colors[cname], alpha=0.16)
    ax.set_title("B. Fase Cruda AFE_ver06 (P10-P90, Autoshunt + Contactos 4P)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Frecuencia (kHz)"); ax.set_ylabel("Fase (deg)"); ax.grid(True, which="both", ls="--", alpha=0.35); ax.legend()

    # Panel 3: DRT verdadero vs recuperado (Tikhonov GCV uniforme)
    ax = axes[1, 0]
    for cname in classes_order:
        ax.semilogx(f_tau / 1e3, proto_data[cname]["gamma_true"] / 1e3, "--", color=colors[cname], lw=1.4,
                    label=f"{cname} true (FK+b2+a)")
        ax.semilogx(f_tau / 1e3, proto_data[cname]["inv"]["gamma_hat"] / 1e3, "-", color=colors[cname], lw=2.0,
                    label=f"{cname} Tikhonov GCV")
    ax.set_title(f"C. Inversion DRT (lambda GCV uniforme = {lam_uniform:.2e})", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Frecuencia caracteristica f_c = 1/(2*pi*tau) (kHz)")
    ax.set_ylabel("gamma(ln tau) (kOhm)")
    ax.set_xlim(0.08, 1200)
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(ncol=2, fontsize=7.8)

    # Panel 4: Error relativo del Emulador HIL 16 polos compartido (Delta 18b @ 125 MSPS)
    ax = axes[1, 1]
    for cname in classes_order:
        z_ex = proto_data[cname]["Z_exact"]
        z_q = proto_data[cname]["Z_bank_q18"]
        err_m = np.abs(np.abs(z_q) / np.abs(z_ex) - 1.0) * 100.0
        ax.semilogx(freqs_drt_full / 1e3, err_m, color=colors[cname], lw=1.9,
                    label=f"{cname} (max {np.max(err_m):.3f}%)")
    ax.axhline(0.5, color="gray", ls=":", lw=1.2, label="Objetivo HIL < 0.5%")
    ax.set_title("D. Error HIL 16 Polos Compartido (Delta 18b @ 125 MHz)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Frecuencia (kHz)"); ax.set_ylabel("Error |Z| (%)")
    ax.grid(True, which="both", ls="--", alpha=0.35); ax.legend()

    fig.suptitle(
        f"Generador Sintetico DRT [{task_name}] — Priors: {priors['metadata'].get('status', '')}",
        fontsize=12, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = out_dir / f"fig_drt_sintetico_{task_name}_validacion_hil_y_gcv.png"
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)

    print(f"\nExportados:\n  - {npz_path}\n  - {hil_json_path}\n  - {fig_path}")
    return {"npz_path": str(npz_path), "hil_json_path": str(hil_json_path), "fig_path": str(fig_path), "elapsed_s": sim["elapsed_s"]}


def main():
    parser = argparse.ArgumentParser(description="Generador sintetico DRT C0/C1/C2 para CIAICO (CPU/GPU + HIL 16 polos)")
    parser.add_argument("--priors", type=Path, default=DEFAULT_PRIORS_PATH, help="Ruta al JSON de priors DRT")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Directorio de salida")
    parser.add_argument("--n-per-class", type=int, default=100, help="Muestras por clase (C0, C1, C2)")
    parser.add_argument("--n-freqs", type=int, default=100, help="Numero de frecuencias (1 kHz - 1 MHz)")
    parser.add_argument("--gpu", action="store_true", help="Usar PyTorch CUDA si esta disponible")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    run_full_pipeline(args.priors, args.out_dir, args.n_per_class, args.n_freqs, args.gpu, args.seed)


if __name__ == "__main__":
    main()
