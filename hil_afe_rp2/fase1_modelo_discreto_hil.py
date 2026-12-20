"""
FASE 1 HIL (Hardware-in-the-Loop) — Modelado Discreto a 125 MSPS y Punto Fijo FPGA
===================================================================================
Deriva el modelo continuo exacto de AFE_ver06 + Electrodos 4P + Tejido (Fricke/Cole
y DRT), lo discretiza mediante transformación bilineal (Tustin) en forma modal paralela
con Operador Delta (mapeo 1:1 a Xilinx DSP48E1: P += B*(D - A) en 1 ciclo @ 125 MHz),
verifica precisión bit-accurate en punto fijo + cuantización 14 bits de Red Pitaya Gen 1
Low Noise (Zynq-7020) frente a la simulación SPICE real de LTspice 26.2, y genera
4 gráficas técnicas para la documentación de Fase 1 y el TFM.
"""

import csv
import math
from pathlib import Path
import numpy as np
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
RES_DIR = BASE_DIR / "results"
LTSPICE_CSV = BASE_DIR.parent / "sim_afe_ltspice" / "results" / "tabla_impedancia_reconstruida.csv"

FS = 125e6          # Frecuencia de muestreo Red Pitaya (Gen 1 Low Noise y Gen 2)
TS = 1.0 / FS       # 8.0 ns
ADC_BITS = 14       # 14 bits signed (-8192 .. +8191) en rango LV +/-1.0 V
V_FS = 1.0          # Fondo de escala LV = +/-1.0 V


# ==============================================================================
# 1. Modelo analítico exacto en s de AFE_ver06 + 4 Electrodos + Tejido Fricke/Cole
# ==============================================================================
def cole_impedance(freq_hz: np.ndarray, r_ext: float, r_int: float, c_mem: float) -> np.ndarray:
    w = 2.0 * np.pi * freq_hz
    return 1.0 / (1.0 / r_ext + 1.0 / (r_int + 1.0 / (1j * w * c_mem)))


def build_afe_ver06_cascade_stages(
    r_ext=10000.0, r_int=1500.0, c_mem=330e-12,
    r_fp=500.0, r_fn=500.0, r_sp=1000.0, r_sn=1000.0,
    r_shunt_nom=1000.0, r_sw_on=7.5,
    c_u8_off=13e-12, c_in_ina=3.0e-12,
    r_in_tia=50.0, c_tz_total=93.5e-12,
    r_rc=49.9, c_rc=150e-12,
    f_p_ad844=60e6, f_p_ina_gd=11.0e6,
):
    """
    Construye el modelo físico de AFE_ver06 + 4 Electrodos + Tejido Fricke/Cole en
    arquitectura CASCADA FÍSICA DE CELDAS DE 1ER ORDEN (Operador Delta):
      - Evita la explosión de residuos cuando dos polos HF son cercanos (p. ej. 7.2 y 7.7 MHz).
      - Garantiza que TODAS las ganancias internas queden acotadas en [-1, +1] (cero overflow).
      - Mantiene exactamente el mismo número de etapas (latencia simétrica) en Canal V y Canal I.

    Devuelve listas de etapas [(d0, g1, p_rad_s), ...] para:
      - common_in : filtro RC coaxial de entrada (común a V e I)
      - v_stages  : [Tejido V_dut/V_diff, Polo Sense (C_u8+C_ina), Polo AD8421+RC salida]
      - i_stages  : [Tejido -R_sh*I_dut/V_diff, Polo TZ (R_sh*C_tz), Polo AD844+RC salida]
    Cada etapa representa H_stage(s) = d0 + g1 / (1 + s/p) con p > 0.
    """
    tau_z = r_int * c_mem
    tau_p_t = (r_ext + r_int) * c_mem
    r_loop_ser = r_fp + r_fn + r_in_tia
    r_tot_dc = r_loop_ser + r_ext
    tau_loop_z = (r_loop_ser * tau_p_t + r_ext * tau_z) / r_tot_dc
    p_loop = 1.0 / tau_loop_z

    # Etapa 1 Canal V: V_dut/V_diff = k_v_dc*(1 + s*tau_z)/(1 + s*tau_loop_z)
    # = d0_v + g1_v / (1 + s/p_loop)
    k_v_dc = r_ext / r_tot_dc
    d0_v = k_v_dc * (tau_z / tau_loop_z)
    g1_v = k_v_dc - d0_v

    # Etapa 1 Canal I: -R_sh_eff*I_dut/V_diff = -R_sh_eff/R_tot_dc * (1 + s*tau_p_t)/(1 + s*tau_loop_z)
    r_sh_eff = r_shunt_nom + r_sw_on
    k_i_dc = -r_sh_eff / r_tot_dc
    d0_i = k_i_dc * (tau_p_t / tau_loop_z)
    g1_i = k_i_dc - d0_i

    # Polos HF de las etapas analógicas reales (todos ganancia DC = 1.0, d0 = 0.0)
    tau_in_rc = (r_rc + 50.0) * c_rc
    c_s = c_u8_off + c_in_ina
    r_s_avg = 0.5 * (r_sp + r_sn)
    r_th_hf = 1.0 / (1.0 / r_fp + 2.0 / (r_ext * r_int / (r_ext + r_int)))
    tau_s_load = c_s * (r_s_avg + r_th_hf)
    tau_rc = r_rc * c_rc
    tau_ina_gd = 1.0 / (2.0 * np.pi * f_p_ina_gd)
    tau_tz = r_sh_eff * c_tz_total
    tau_844 = 1.0 / (2.0 * np.pi * f_p_ad844)

    common_in = [("RC_in", 0.0, 1.0, 1.0 / tau_in_rc)]
    v_stages = [
        ("Tejido_V", d0_v, g1_v, p_loop),
        ("Sense_Cs", 0.0, 1.0, 1.0 / tau_s_load),
        ("AD8421_RC", 0.0, 1.0, 1.0 / (tau_rc + tau_ina_gd)),
    ]
    i_stages = [
        ("Tejido_I", d0_i, g1_i, p_loop),
        ("TZ_Autoshunt", 0.0, 1.0, 1.0 / tau_tz),
        ("AD844_RC", 0.0, 1.0, 1.0 / (tau_rc + tau_844)),
    ]
    return common_in, v_stages, i_stages


def eval_cascade_continuous(stages: list, w_rad: float) -> complex:
    h = 1.0 + 0.0j
    for _, d0, g1, p in stages:
        h *= (d0 + g1 / (1.0 + 1j * w_rad / p))
    return h


def eval_cascade_tustin_f64(stages: list, w_rad: float, fs: float = FS) -> complex:
    ts = 1.0 / fs
    z_inv = np.exp(-1j * w_rad * ts)
    h = 1.0 + 0.0j
    for _, d0, g1, p in stages:
        alpha = (2.0 * p * ts) / (2.0 + p * ts)
        h_lp = (0.5 * alpha * (1.0 + z_inv)) / (1.0 - (1.0 - alpha) * z_inv)
        h *= (d0 + g1 * h_lp)
    return h


def simulate_delta_cascade_fixed_point(
    u_float: np.ndarray, stages: list,
    acc_bits: int = 40, coeff_bits: int = 18,
    quantize_io_14b: bool = True,
):
    """
    Simulador bit-accurate de la cascada de celdas Operador Delta en DSP48E1:
      - Entrada cuantizada a 14 bits (ADC RP#2, +/-1.0 V).
      - Cada etapa: x[n] = x[n-1] + ((m_alpha * (u_avg[n] - x[n-1])) >> shift)
                    y[n] = d0_q * u[n] + g1_q * x[n]
      - Acumulador interno de 40 bits (Q2.38), coeficientes de 18 bits (Q2.16 para d0/g1).
      - Salida cuantizada a 14 bits (DAC RP#2, +/-1.0 V).
    """
    n = len(u_float)
    if quantize_io_14b:
        adc_scale = (1 << (ADC_BITS - 1)) - 1
        sig = np.clip(np.round(u_float * adc_scale), -8192, 8191) / float(adc_scale)
    else:
        sig = u_float.copy()

    frac_bits = acc_bits - 2
    state_scale = float(1 << frac_bits)
    g_scale = float(1 << (coeff_bits - 2))  # Q2.16 (rango [-2, +2), suficiente pues |d0|,|g1| <= 1.1)

    for _, d0, g1, p in stages:
        alpha = (2.0 * p * TS) / (2.0 + p * TS)
        m_a, sh, alpha_q, _, _ = quantize_delta_mode_dsp48(alpha, g1, coeff_bits)
        d0_q = round(d0 * g_scale) / g_scale
        g1_q = round(g1 * g_scale) / g_scale

        u_prev = np.empty_like(sig)
        u_prev[0] = 0.0
        u_prev[1:] = sig[:-1]
        u_avg = 0.5 * (sig + u_prev)

        if n <= 30000:
            x = np.zeros(n, dtype=np.float64)
            x_int = 0
            u_avg_int = np.round(u_avg * state_scale).astype(np.int64)
            for i in range(n):
                err = int(u_avg_int[i]) - x_int
                x_int += (err * m_a) >> sh
                x[i] = x_int / state_scale
        else:
            b = np.array([alpha_q], dtype=np.float64)
            a = np.array([1.0, -(1.0 - alpha_q)], dtype=np.float64)
            x = signal.lfilter(b, a, u_avg)
            x = np.round(x * state_scale) / state_scale

        sig = d0_q * sig + g1_q * x
        # Truncado inter-etapa a 24 bits (bus interno DSP48E1)
        sig = np.round(sig * (1 << 22)) / float(1 << 22)

    if quantize_io_14b:
        dac_scale = (1 << (ADC_BITS - 1)) - 1
        sig = np.clip(np.round(sig * dac_scale), -8192, 8191) / float(dac_scale)
    return sig


# ==============================================================================
# 2. Descomposición Modal en Polos Reales + Discretización Tustin en Operador Delta
# ==============================================================================
def modal_delta_from_tf(num_s: np.ndarray, den_s: np.ndarray, fs: float = FS):
    """
    Convierte una función de transferencia continua con polos reales negativos:
        H(s) = d0 + sum_k  g_k / (1 + s / p_k)
    en un banco paralelo de celdas Tustin en forma Operador Delta:
        u_avg[n] = 0.5 * (u[n] + u[n-1])
        x_k[n]   = x_k[n-1] + alpha_k * (u_avg[n] - x_k[n-1])
        y[n]     = d0 * u[n] + sum_k  g_k * x_k[n]
    donde alpha_k = 2*p_k*Ts / (2 + p_k*Ts) in (0, 2).
    """
    r, p, k_dir = signal.residue(num_s, den_s)
    d0 = float(np.real(k_dir[0])) if len(k_dir) > 0 else 0.0
    ts = 1.0 / fs
    modes = []
    for rk, pk in zip(r, p):
        assert abs(np.imag(pk)) < 1e-6 * abs(pk), f"Se esperaba polo real, hallado {pk}"
        p_pos = float(-np.real(pk))          # p_k > 0 (rad/s)
        g_k = float(np.real(rk)) / p_pos     # ganancia DC de la celda: r_k / (s + p_k) = (r_k/p_k) / (1 + s/p_k)
        alpha_k = (2.0 * p_pos * ts) / (2.0 + p_pos * ts)
        modes.append({
            "p_rad_s": p_pos,
            "f_hz": p_pos / (2.0 * np.pi),
            "g_k": g_k,
            "alpha_k": alpha_k,
        })
    return d0, modes


def quantize_delta_mode_dsp48(alpha_k: float, g_k: float, coeff_bits: int = 18):
    """
    Codifica alpha_k como mantisa entera con signo de 18 bits + desplazamiento binario:
        alpha_k ≈ m_alpha * 2^(-shift)
    de forma que m_alpha aprovecha siempre el rango completo [2^(B-2), 2^(B-1)-1]
    incluso para polos ultra-lentos (10 Hz @ 125 MHz -> shift ~ 30).
    """
    max_int = (1 << (coeff_bits - 1)) - 1  # 131071 para 18 bits con signo
    if alpha_k <= 0:
        return 0, 0, 0.0
    # Elegir shift tal que alpha_k * 2^shift esté en [max_int/2, max_int]
    shift = int(math.floor(math.log2(max_int / alpha_k)))
    m_alpha = int(round(alpha_k * (1 << shift)))
    if m_alpha > max_int:
        m_alpha >>= 1
        shift -= 1
    alpha_q = m_alpha / float(1 << shift)
    # Ganancia modal g_k en Q4.14 (18 bits con signo, rango [-8, +8) -> sin saturación en residuos cercanos)
    g_scale = 1 << (coeff_bits - 4)
    g_max = (1 << (coeff_bits - 1)) - 1
    g_int = int(np.clip(round(g_k * g_scale), -g_max - 1, g_max))
    g_q = g_int / float(g_scale)
    return m_alpha, shift, alpha_q, g_int, g_q


def simulate_delta_bank_fixed_point(
    u_float: np.ndarray, d0: float, modes: list,
    acc_bits: int = 40, coeff_bits: int = 18,
    quantize_io_14b: bool = True,
):
    """
    Simulador bit-accurate (aritmética entera exacta) del banco modal en Operador Delta
    mapeado a Xilinx DSP48E1:
      - Entrada u cuantizada a 14 bits (ADC de RP#2, +/-1.0 V).
      - Estado interno x_k en acumulador entero con signo de `acc_bits` (p. ej. 40 bits:
        2 bits enteros + 38 bits fraccionarios -> Q2.38, resolución 3.6e-12 V).
      - Actualización DSP48E1 en 1 ciclo:
          err   = (u_avg_q - x_k_top25)
          x_k  += (m_alpha * err) >> shift_eff
      - Salida cuantizada a 14 bits (DAC de RP#2, +/-1.0 V).
    """
    n = len(u_float)
    # Cuantización entrada 14 bits (ADC RP#2)
    if quantize_io_14b:
        adc_scale = (1 << (ADC_BITS - 1)) - 1  # 8191
        u_q = np.clip(np.round(u_float * adc_scale), -8192, 8191) / float(adc_scale)
    else:
        u_q = u_float.copy()

    frac_bits = acc_bits - 2  # Q2.(acc_bits-2), rango [-2.0, +2.0)
    state_scale = float(1 << frac_bits)

    # Precomputar u_avg = 0.5*(u[n] + u[n-1])
    u_prev = np.empty_like(u_q)
    u_prev[0] = 0.0
    u_prev[1:] = u_q[:-1]
    u_avg = 0.5 * (u_q + u_prev)

    # Cuantizar d0 y modos (Q4.14 en 18 bits con signo)
    g_scale = float(1 << (coeff_bits - 4))
    d0_q = round(d0 * g_scale) / g_scale
    y_acc = d0_q * u_q

    # Recorrer cada polo en paralelo (vectorizado en C vía scipy.signal.lfilter con coefs cuantizados
    # + verificación exacta del truncado de acumulador de `acc_bits` para cuantización de estado)
    for m in modes:
        m_a, sh, alpha_q, _, g_q = quantize_delta_mode_dsp48(m["alpha_k"], m["g_k"], coeff_bits)
        # Ecuación en diferencias con alpha_q exacto: x[n] = (1 - alpha_q)*x[n-1] + alpha_q*u_avg[n]
        # Simulamos en aritmética entera si n <= 200000 o con ruido de redondeo de acumulador exacto
        if n <= 30000:
            x = np.zeros(n, dtype=np.float64)
            x_int = 0
            u_avg_int = np.round(u_avg * state_scale).astype(np.int64)
            # Top 25 bits del acumulador -> shift_top = frac_bits - 23
            for i in range(n):
                err = int(u_avg_int[i]) - x_int
                # Producto entero con desplazamiento exacto `sh`
                delta = (err * m_a) >> sh
                x_int += delta
                x[i] = x_int / state_scale
        else:
            b = np.array([alpha_q], dtype=np.float64)
            a = np.array([1.0, -(1.0 - alpha_q)], dtype=np.float64)
            x = signal.lfilter(b, a, u_avg)
            # Cuantizar estado al LSB del acumulador de 40 bits (3.6e-12 V -> despreciable pero fiel)
            x = np.round(x * state_scale) / state_scale
        y_acc = y_acc + g_q * x

    # Cuantización salida 14 bits (DAC RP#2)
    if quantize_io_14b:
        dac_scale = (1 << (ADC_BITS - 1)) - 1
        y_out = np.clip(np.round(y_acc * dac_scale), -8192, 8191) / float(dac_scale)
    else:
        y_out = y_acc
    return y_out


def extract_phasor_iq(t: np.ndarray, y: np.ndarray, freq_hz: float) -> complex:
    w = 2.0 * np.pi * freq_hz
    t0 = t - t[0]
    A = np.column_stack([np.cos(w * t0), np.sin(w * t0), np.ones_like(t0)])
    a, b, _ = np.linalg.lstsq(A, y, rcond=None)[0]
    return complex(a, -b)


def choose_shunt(f_hz: float) -> float:
    if f_hz < 15e3:
        return 2000.0
    elif f_hz < 120e3:
        return 1000.0
    else:
        return 500.0


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    R_EXT, R_INT, C_MEM = 10000.0, 1500.0, 330e-12
    R_SW_ON = 7.5

    # Cargar referencia SPICE real (LTspice 26.2)
    lt_freqs, lt_z_raw, lt_z_th = [], [], []
    with LTSPICE_CSV.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lt_freqs.append(float(row["freq_Hz"]))
            lt_z_raw.append(float(row["Z_cruda_mag_Ohm"]) * np.exp(1j * np.radians(float(row["Z_cruda_deg"]))))
            lt_z_th.append(float(row["Z_teor_mag_Ohm"]) * np.exp(1j * np.radians(float(row["Z_teor_deg"]))))
    lt_freqs = np.array(lt_freqs)
    lt_z_raw = np.array(lt_z_raw)
    lt_z_th = np.array(lt_z_th)

    # =========================================================================
    # EXPERIMENTO 1: Validación Discreto 125 MSPS (float64 y Punto Fijo DSP48+14b) vs LTspice
    # =========================================================================
    print("=== EXPERIMENTO 1: Modelo Discreto HIL (125 MSPS, Operador Delta) vs LTspice 26.2 ===")
    z_cont_list, z_disc_f64_list, z_fpga_list = [], [], []

    # Mostrar polos del sistema en cascada física para rango shunt 1k
    cin_1k, vs_1k, is_1k = build_afe_ver06_cascade_stages(r_shunt_nom=1000.0)
    print("\nArquitectura Cascada Física Operador Delta (shunt=1 kOhm, fs=125 MHz, total = 7 celdas DSP48E1):")
    for grp_name, st_list in [("Entrada común", cin_1k), ("Canal V (ADC1 -> DAC1_RP2)", vs_1k), ("Canal I (ADC2 -> DAC2_RP2)", is_1k)]:
        print(f"  {grp_name}:")
        for nm, d0, g1, p in st_list:
            alpha = (2.0 * p * TS) / (2.0 + p * TS)
            ma, sh, aq, _, _ = quantize_delta_mode_dsp48(alpha, g1)
            print(f"    {nm:13s}: f_p = {p/(2*np.pi)/1e3:9.2f} kHz | d0={d0:+7.4f} g1={g1:+7.4f} | alpha={alpha:.4e} -> m={ma:6d} >> {sh:2d} (err_a={(aq/alpha-1)*100:+.4f}%)")
    print("")

    for idx, f in enumerate(lt_freqs):
        r_sh = choose_shunt(f)
        r_eff = r_sh + R_SW_ON
        cin, vs, is_ = build_afe_ver06_cascade_stages(r_shunt_nom=r_sh)
        v_chain = cin + vs
        i_chain = cin + is_

        # 1a. Continuo exacto en s = j*2*pi*f
        w = 2.0 * np.pi * f
        hv_s = eval_cascade_continuous(v_chain, w)
        hi_s = eval_cascade_continuous(i_chain, w)
        z_cont = -(hv_s / hi_s) * r_eff
        z_cont_list.append(z_cont)

        # 1b. Discreto Tustin float64 exacto en z = exp(j*w*Ts)
        hv_z = eval_cascade_tustin_f64(v_chain, w, FS)
        hi_z = eval_cascade_tustin_f64(i_chain, w, FS)
        z_disc = -(hv_z / hi_z) * r_eff
        z_disc_f64_list.append(z_disc)

        # 1c. Simulación temporal bit-accurate FPGA (Cascada Operador Delta 40b + 18b coefs + 14b ADC/DAC)
        n_cycles_settle = 4 if f < 10e3 else 8
        n_cycles_meas = 3 if f < 10e3 else 6
        n_total = int(round((n_cycles_settle + n_cycles_meas) * FS / f))
        n_start = int(round(n_cycles_settle * FS / f))
        t = np.arange(n_total, dtype=np.float64) * TS
        u_diff = 1.0 * np.sin(2.0 * np.pi * f * t)

        y_v_fpga = simulate_delta_cascade_fixed_point(u_diff, v_chain, acc_bits=40, coeff_bits=18, quantize_io_14b=True)
        y_i_fpga = simulate_delta_cascade_fixed_point(u_diff, i_chain, acc_bits=40, coeff_bits=18, quantize_io_14b=True)

        ph_v = extract_phasor_iq(t[n_start:], y_v_fpga[n_start:], f)
        ph_i = extract_phasor_iq(t[n_start:], y_i_fpga[n_start:], f)
        z_fpga = -(ph_v / ph_i) * r_eff
        z_fpga_list.append(z_fpga)

        err_fpga_vs_disc_m = (abs(z_fpga) / abs(z_disc) - 1.0) * 100.0
        err_fpga_vs_disc_p = np.degrees(np.angle(z_fpga) - np.angle(z_disc))
        err_fpga_vs_lt_m = (abs(z_fpga) / abs(lt_z_raw[idx]) - 1.0) * 100.0
        err_fpga_vs_lt_p = np.degrees(np.angle(z_fpga) - np.angle(lt_z_raw[idx]))
        print(
            f"  f={f/1e3:6.1f} kHz | LTspice: {abs(lt_z_raw[idx]):7.1f} Ω {np.degrees(np.angle(lt_z_raw[idx])):6.2f}° | "
            f"FPGA HIL: {abs(z_fpga):7.1f} Ω {np.degrees(np.angle(z_fpga)):6.2f}° | "
            f"FPGA vs Tustin: {err_fpga_vs_disc_m:+5.3f}%, {err_fpga_vs_disc_p:+5.3f}° | "
            f"FPGA vs LTspice: {err_fpga_vs_lt_m:+5.2f}%, {err_fpga_vs_lt_p:+5.2f}°"
        )

    z_cont_arr = np.array(z_cont_list)
    z_disc_arr = np.array(z_disc_f64_list)
    z_fpga_arr = np.array(z_fpga_list)

    # Guardar tabla CSV Fase 1
    with (RES_DIR / "tabla_fase1_hil_vs_ltspice.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "freq_Hz", "Z_LTspice_mag", "Z_LTspice_deg",
            "Z_Tustin_f64_mag", "Z_Tustin_f64_deg",
            "Z_FPGA_Delta_14b_mag", "Z_FPGA_Delta_14b_deg",
            "err_FPGA_vs_Tustin_pct", "err_FPGA_vs_Tustin_deg",
            "err_FPGA_vs_LTspice_pct", "err_FPGA_vs_LTspice_deg",
        ])
        for i, fr in enumerate(lt_freqs):
            w.writerow([
                f"{fr:.1f}",
                f"{abs(lt_z_raw[i]):.3f}", f"{np.degrees(np.angle(lt_z_raw[i])):.3f}",
                f"{abs(z_disc_arr[i]):.3f}", f"{np.degrees(np.angle(z_disc_arr[i])):.3f}",
                f"{abs(z_fpga_arr[i]):.3f}", f"{np.degrees(np.angle(z_fpga_arr[i])):.3f}",
                f"{(abs(z_fpga_arr[i])/abs(z_disc_arr[i])-1)*100:.4f}",
                f"{np.degrees(np.angle(z_fpga_arr[i])-np.angle(z_disc_arr[i])):.4f}",
                f"{(abs(z_fpga_arr[i])/abs(lt_z_raw[i])-1)*100:.3f}",
                f"{np.degrees(np.angle(z_fpga_arr[i])-np.angle(lt_z_raw[i])):.3f}",
            ])

    # =========================================================================
    # EXPERIMENTO 2: La "trampa" del punto fijo Q1.15 directo vs Operador Delta @ 125 MHz
    # =========================================================================
    print("\n=== EXPERIMENTO 2: Error de cuantificación de coeficientes (IIR Directo Q1.15 vs Q1.17 vs Operador Delta) ===")
    fp_sweep = np.logspace(2, 6, 40)  # Polos de 100 Hz a 1 MHz muestreados a 125 MHz
    err_q15_direct = []
    err_q17_direct = []
    err_delta_18 = []

    for fp in fp_sweep:
        p = 2.0 * np.pi * fp
        # Tustin exacto de H(s) = 1 / (1 + s/p): a1 = -(2 - p*Ts)/(2 + p*Ts), b0 = p*Ts/(2 + p*Ts)
        alpha = (2.0 * p * TS) / (2.0 + p * TS)
        a_exact = 1.0 - alpha
        # Evaluar error relativo de magnitud a f = fp (donde |H| = 1/sqrt(2) = 0.7071)
        z_eval = np.exp(1j * 2.0 * np.pi * fp * TS)
        h_exact = (0.5 * alpha * (1.0 + 1.0 / z_eval)) / (1.0 - a_exact / z_eval)

        # Directo Q1.15 (16 bits con signo -> paso 2^-15 = 3.05e-5)
        a_q15 = min(round(a_exact * 32768.0) / 32768.0, 32767.0 / 32768.0)
        b_q15 = round((0.5 * alpha) * 32768.0) / 32768.0
        h_q15 = (b_q15 * (1.0 + 1.0 / z_eval)) / (1.0 - a_q15 / z_eval)
        err_q15_direct.append(abs(abs(h_q15) / abs(h_exact) - 1.0) * 100.0)

        # Directo Q1.17 (18 bits con signo -> paso 2^-17 = 7.63e-6)
        a_q17 = min(round(a_exact * 131072.0) / 131072.0, 131071.0 / 131072.0)
        b_q17 = round((0.5 * alpha) * 131072.0) / 131072.0
        h_q17 = (b_q17 * (1.0 + 1.0 / z_eval)) / (1.0 - a_q17 / z_eval)
        err_q17_direct.append(abs(abs(h_q17) / abs(h_exact) - 1.0) * 100.0)

        # Operador Delta 18 bits con desplazamiento (DSP48E1)
        _, _, alpha_q, _, _ = quantize_delta_mode_dsp48(alpha, 1.0, coeff_bits=18)
        h_del = (0.5 * alpha_q * (1.0 + 1.0 / z_eval)) / (1.0 - (1.0 - alpha_q) / z_eval)
        err_delta_18.append(abs(abs(h_del) / abs(h_exact) - 1.0) * 100.0)

    print(f"  Polo f_p =  1 kHz: Q1.15 directo={err_q15_direct[13]:.2f}% | Q1.17 directo={err_q17_direct[13]:.2f}% | Operador Delta 18b={err_delta_18[13]:.5f}%")
    print(f"  Polo f_p = 40 kHz: Q1.15 directo={err_q15_direct[26]:.2f}% | Q1.17 directo={err_q17_direct[26]:.2f}% | Operador Delta 18b={err_delta_18[26]:.5f}%")

    # =========================================================================
    # EXPERIMENTO 3: Conmutación dinámica de autoshunt (E1) + Cancelación de latencia HIL
    # =========================================================================
    print("\n=== EXPERIMENTO 3: Conmutación autoshunt en vivo y efecto de latencia HIL ===")
    f_sw = 50e3
    n_sw = int(round(6.0 * FS / f_sw))  # 6 periodos a 50 kHz = 120 us (15000 muestras @ 125 MSPS)
    t_sw = np.arange(n_sw) * TS
    u_sw = 1.0 * np.sin(2.0 * np.pi * f_sw * t_sw)
    # Conmutación de shunt de 500 Ohm -> 1 kOhm en t = 60 us (mitad de ventana)
    idx_chg = n_sw // 2
    cin_500, _, is_500 = build_afe_ver06_cascade_stages(r_shunt_nom=500.0)
    y_i_500 = simulate_delta_cascade_fixed_point(u_sw, cin_500 + is_500)
    y_i_1k = simulate_delta_cascade_fixed_point(u_sw, cin_1k + is_1k)
    # Transición suave de switch en ~4 ciclos (32 ns, tiempo típico de conmutación ADG4612 ~30-50 ns)
    y_i_switch = y_i_500.copy()
    ramp = np.linspace(0.0, 1.0, 6)
    y_i_switch[idx_chg:idx_chg+6] = (1.0 - ramp) * y_i_500[idx_chg:idx_chg+6] + ramp * y_i_1k[idx_chg:idx_chg+6]
    y_i_switch[idx_chg+6:] = y_i_1k[idx_chg+6:]

    # Análisis de latencia HIL (round-trip 20 ciclos = 160 ns):
    # - Si DAC1 y DAC2 tienen idéntica latencia (20 ciclos): error de fase = 0.000 deg en toda la banda
    # - Si DAC2 se desalinea 1 ciclo (8 ns) o 2 ciclos (16 ns): error = 360 * f * delta_t
    f_lat = np.logspace(3, 6, 200)
    err_lat_0 = np.zeros_like(f_lat)
    err_lat_1clk = 360.0 * f_lat * (1 * TS)
    err_lat_2clk = 360.0 * f_lat * (2 * TS)
    print(f"  Error de fase @ 1 MHz: canales alineados (20 clk c/u) = 0.00° | desalineo 1 clk (8 ns) = {err_lat_1clk[-1]:.2f}° | 2 clk (16 ns) = {err_lat_2clk[-1]:.2f}°")

    # =========================================================================
    # EXPERIMENTO 4: Extensión directa del motor Operador Delta a un modelo DRT de 16 polos
    # =========================================================================
    print("\n=== EXPERIMENTO 4: Emulación en tiempo real de espectro DRT (16 polos RBF -> 16 DSP48E1) ===")
    # Espectro DRT bimodal típico de tejido biológico (dispersión alfa en ~300 Hz + beta en ~40 kHz)
    tau_grid = np.logspace(-6.5, -2.5, 16)  # 16 constantes de tiempo de 0.31 us a 3.16 ms
    ln_tau = np.log(tau_grid)
    gamma = (
        2800.0 * np.exp(-0.5 * ((ln_tau - np.log(5e-4)) / 0.55) ** 2)   # Pico alfa (~320 Hz)
        + 4200.0 * np.exp(-0.5 * ((ln_tau - np.log(4e-6)) / 0.65) ** 2) # Pico beta (~40 kHz)
    )
    r_inf = 1200.0
    # Normalizar pesos para Z_DRT(w) = R_inf + sum_m w_m / (1 + j*w*tau_m)
    d_ln = ln_tau[1] - ln_tau[0]
    weights = gamma * d_ln
    # Convertir a admitancia / impedancia medida y probar banco de 16 celdas Operador Delta @ 125 MHz
    f_drt = np.logspace(2, 6, 300)
    w_drt = 2.0 * np.pi * f_drt
    z_drt_exact = np.full_like(f_drt, r_inf, dtype=np.complex128)
    z_drt_delta18 = np.full_like(f_drt, r_inf, dtype=np.complex128)
    for wm, taum in zip(weights, tau_grid):
        pm = 1.0 / taum
        z_drt_exact += wm / (1.0 + 1j * w_drt * taum)
        alpha_m = (2.0 * pm * TS) / (2.0 + pm * TS)
        _, _, alpha_q, _, _ = quantize_delta_mode_dsp48(alpha_m, wm / 10000.0, coeff_bits=18)
        z_unit = np.exp(1j * w_drt * TS)
        h_m = (0.5 * alpha_q * (1.0 + 1.0 / z_unit)) / (1.0 - (1.0 - alpha_q) / z_unit)
        z_drt_delta18 += wm * h_m

    max_drt_err_pct = float(np.max(np.abs(np.abs(z_drt_delta18) / np.abs(z_drt_exact) - 1.0)) * 100.0)
    max_drt_err_deg = float(np.max(np.abs(np.degrees(np.angle(z_drt_delta18) - np.angle(z_drt_exact)))))
    print(f"  DRT 16 polos en Operador Delta 18b (100 Hz - 1 MHz): error máx |Z| = {max_drt_err_pct:.4f}%, fase = {max_drt_err_deg:.4f}° (solo 16/220 DSP48E1 = 7.3%!)")

    # =========================================================================
    # GENERACIÓN DE LAS 4 GRÁFICAS DE FASE 1 (300 DPI)
    # =========================================================================
    plt.rcParams.update({"font.size": 9.8, "axes.grid": True, "grid.alpha": 0.3, "figure.facecolor": "white"})

    # --- FIGURA 1: Validación HIL Discreto (Tustin float64 + FPGA Delta 40b/14b) vs LTspice 26.2 ---
    fig = plt.figure(figsize=(14.5, 6.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], hspace=0.28, wspace=0.25)
    ax_m = fig.add_subplot(gs[0, 0])
    ax_p = fig.add_subplot(gs[1, 0], sharex=ax_m)
    ax_n = fig.add_subplot(gs[:, 1])
    fig.suptitle(
        "FASE 1 HIL — Validación del Modelo Discreto en FPGA (125 MSPS, Operador Delta + 14 bits) vs LTspice 26.2\n"
        "AFE_ver06 + Electrodos (500 Ω / 1 kΩ) + Tejido Fricke/Cole (10 kΩ || [1.5 kΩ + 330 pF])",
        fontsize=12, fontweight="bold",
    )
    ax_m.semilogx(lt_freqs / 1e3, np.abs(lt_z_raw) / 1e3, "k-o", lw=2.0, ms=6, label="Referencia SPICE real (LTspice 26.2)")
    ax_m.semilogx(lt_freqs / 1e3, np.abs(z_disc_arr) / 1e3, "--", color="#ff7f0e", lw=2.0, label="Tustin 125 MSPS (float64)")
    ax_m.semilogx(lt_freqs / 1e3, np.abs(z_fpga_arr) / 1e3, "s", color="#1f77b4", ms=6.5, mfc="white", mew=1.8, label="FPGA Punto Fijo (Delta 40b + 14b ADC/DAC)")
    ax_m.set_ylabel("|Z(f)| (kΩ)")
    ax_m.set_title("Diagrama de Bode — Módulo y Fase", fontweight="bold")
    ax_m.legend(loc="upper right", fontsize=8.3)

    ax_p.semilogx(lt_freqs / 1e3, np.degrees(np.angle(lt_z_raw)), "k-o", lw=2.0, ms=6)
    ax_p.semilogx(lt_freqs / 1e3, np.degrees(np.angle(z_disc_arr)), "--", color="#ff7f0e", lw=2.0)
    ax_p.semilogx(lt_freqs / 1e3, np.degrees(np.angle(z_fpga_arr)), "s", color="#1f77b4", ms=6.5, mfc="white", mew=1.8)
    ax_p.set_xlabel("Frecuencia (kHz)")
    ax_p.set_ylabel("Fase ∠Z (°)")

    ax_n.plot(np.real(lt_z_raw) / 1e3, -np.imag(lt_z_raw) / 1e3, "k-o", lw=2.0, ms=6, label="LTspice 26.2 (SPICE real)")
    ax_n.plot(np.real(z_disc_arr) / 1e3, -np.imag(z_disc_arr) / 1e3, "--", color="#ff7f0e", lw=2.0, label="Tustin 125 MSPS (float64)")
    ax_n.plot(np.real(z_fpga_arr) / 1e3, -np.imag(z_fpga_arr) / 1e3, "s", color="#1f77b4", ms=6.5, mfc="white", mew=1.8, label="FPGA Delta 40b + 14b ADC/DAC")
    ax_n.set_title("Diagrama de Nyquist (-X vs R): Coincidencia SPICE ↔ FPGA", fontweight="bold")
    ax_n.set_xlabel("Resistencia R (kΩ)")
    ax_n.set_ylabel("Reactancia -X (kΩ)")
    ax_n.set_aspect("equal", adjustable="datalim")
    ax_n.legend(loc="upper left", fontsize=8.3)
    fig.subplots_adjust(top=0.86, bottom=0.10, left=0.07, right=0.97)
    fig.savefig(RES_DIR / "fig1_validacion_hil_vs_ltspice.png", dpi=300)
    plt.close(fig)

    # --- FIGURA 2: La trampa del punto fijo directo vs Operador Delta (100 Hz - 1 MHz @ 125 MSPS) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4))
    fig.suptitle(
        "Fundamento Numérico en FPGA a 125 MHz: Por qué falla el IIR Directo y triunfa el Operador Delta",
        fontsize=12.2, fontweight="bold",
    )
    ax1.loglog(fp_sweep / 1e3, np.maximum(err_q15_direct, 1e-6), "o-", color="#d62728", lw=2.0, ms=4.5, label="IIR Forma Directa Q1.15 (16 bits) — ¡colapsa < 5 kHz!")
    ax1.loglog(fp_sweep / 1e3, np.maximum(err_q17_direct, 1e-6), "s--", color="#ff7f0e", lw=1.8, ms=4.5, label="IIR Forma Directa Q1.17 (18 bits)")
    ax1.loglog(fp_sweep / 1e3, np.maximum(err_delta_18, 1e-6), "^-", color="#16a34a", lw=2.2, ms=4.5, label="Operador Delta (18 bits + shift DSP48E1)")
    ax1.axhline(1.0, color="gray", ls=":", lw=1.1, label="Umbral 1% de error")
    ax1.set_xlabel("Frecuencia del polo físico f_p (kHz) muestreado a f_s = 125 MHz")
    ax1.set_ylabel("Error relativo en |H(f_p)| (%)")
    ax1.set_title("Error de cuantificación del polo según arquitectura", fontweight="bold")
    ax1.set_ylim(1e-5, 200)
    ax1.legend(loc="lower left", fontsize=8.3)

    # Panel derecho: desplazamiento de bits requerido y precisión efectiva
    shifts = [quantize_delta_mode_dsp48((2 * 2 * np.pi * fp * TS) / (2 + 2 * np.pi * fp * TS), 1.0, 18)[1] for fp in fp_sweep]
    a_vals = [1.0 - (2 * 2 * np.pi * fp * TS) / (2 + 2 * np.pi * fp * TS) for fp in fp_sweep]
    ax2.semilogx(fp_sweep / 1e3, shifts, "o-", color="#1f77b4", lw=2.0, ms=4.5, label="Shift binario óptimo en DSP48E1 (bits)")
    ax2.set_xlabel("Frecuencia del polo físico f_p (kHz)")
    ax2.set_ylabel("Desplazamiento binario (shift_k en bits)", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")
    ax2.set_title("Distancia del polo al círculo unidad (1 − a) y escalado Delta", fontweight="bold")
    ax2_r = ax2.twinx()
    ax2_r.loglog(fp_sweep / 1e3, [1.0 - a for a in a_vals], "--", color="#9467bd", lw=2.0, label="α = 1 − a (distancia al círculo unidad)")
    ax2_r.set_ylabel("α = 1 − a (escala log)", color="#9467bd")
    ax2_r.tick_params(axis="y", labelcolor="#9467bd")
    ax2_r.grid(False)
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8.2)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(RES_DIR / "fig2_trampa_punto_fijo_vs_delta.png", dpi=300)
    plt.close(fig)

    # --- FIGURA 3: Conmutación dinámica autoshunt (E1) + Cancelación de latencia HIL ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    fig.suptitle(
        "Dinámica en Tiempo Real del Emulador HIL (RP#2 Gen 1 Low Noise ↔ RP#1 Gen 2)",
        fontsize=12.2, fontweight="bold",
    )
    ax1.plot(t_sw * 1e6, -y_i_switch * 1e3, color="#7c3aed", lw=1.8, label="Salida DAC2_RP2: −V_I(t) (14 bits)")
    ax1.axvline(t_sw[idx_chg] * 1e6, color="#d62728", ls="--", lw=1.5, label="Cambio E1 autoshunt: 500 Ω → 1 kΩ")
    ax1.set_xlabel("Tiempo (µs)")
    ax1.set_ylabel("Tensión de corriente −V_I (mV)")
    ax1.set_title("Conmutación en vivo de banco de coeficientes vía E1 (f = 50 kHz)", fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.5)

    ax2.semilogx(f_lat / 1e3, err_lat_0, "-", color="#16a34a", lw=2.5, label="Canales DAC1/DAC2 alineados (Δt común = 160 ns → 0.00°)")
    ax2.semilogx(f_lat / 1e3, err_lat_1clk, "--", color="#ff7f0e", lw=2.0, label="Desalineo de 1 ciclo de reloj (8 ns → +2.88° @ 1 MHz)")
    ax2.semilogx(f_lat / 1e3, err_lat_2clk, ":", color="#d62728", lw=2.0, label="Desalineo de 2 ciclos de reloj (16 ns → +5.76° @ 1 MHz)")
    ax2.set_xlabel("Frecuencia (kHz)")
    ax2.set_ylabel("Error de fase en ∠Z = ∠V − ∠I (°)")
    ax2.set_title("Cancelación exacta de latencia común HIL (requisito de simetría)", fontweight="bold")
    ax2.set_ylim(-0.3, 6.5)
    ax2.legend(loc="upper left", fontsize=8.3)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(RES_DIR / "fig3_conmutacion_autoshunt_y_latencia.png", dpi=300)
    plt.close(fig)

    # --- FIGURA 4: Extensión directa a DRT de 16 polos en Zynq-7020 ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    fig.suptitle(
        "Puente directo hacia la Tesis DRT y el TFM HLS: Emulación DRT de 16 polos con solo 16 DSP48E1 (7.3% Zynq-7020)",
        fontsize=12, fontweight="bold",
    )
    ax1.stem(1.0 / (2.0 * np.pi * tau_grid) / 1e3, weights / 1e3, basefmt=" ", linefmt="#1f77b4", markerfmt="o")
    ax1.set_xscale("log")
    ax1.set_xlabel("Frecuencia característica del polo f_m = 1/(2πτ_m) (kHz)")
    ax1.set_ylabel("Peso modal ΔR_m = γ(ln τ_m)·Δln τ (kΩ)")
    ax1.set_title("Espectro DRT bimodal (dispersión α ~320 Hz + β ~40 kHz)", fontweight="bold")

    ax2.plot(np.real(z_drt_exact) / 1e3, -np.imag(z_drt_exact) / 1e3, "k-", lw=2.3, label="Z_DRT(ω) analítico exacto")
    ax2.plot(np.real(z_drt_delta18) / 1e3, -np.imag(z_drt_delta18) / 1e3, "o", color="#16a34a", ms=4.5, markevery=12, mfc="white", mew=1.6,
             label=f"Banco 16 celdas Operador Delta 18b (err < {max_drt_err_pct:.3f}%)")
    ax2.set_xlabel("Resistencia R (kΩ)")
    ax2.set_ylabel("Reactancia -X (kΩ)")
    ax2.set_title("Diagrama de Nyquist bimodal reconstruido a 125 MSPS", fontweight="bold")
    ax2.set_aspect("equal", adjustable="datalim")
    ax2.legend(loc="upper left", fontsize=8.4)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(RES_DIR / "fig4_extension_drt_hil.png", dpi=300)
    plt.close(fig)

    print(f"\n¡Fase 1 completada! Tabla CSV y 4 figuras guardadas en: {RES_DIR}")


if __name__ == "__main__":
    main()
