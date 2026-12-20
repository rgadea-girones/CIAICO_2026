"""
Genera graficas detalladas de los espectros sinteticos DRT (C0, C1, C2)
a partir de los .npz de 3 000 muestras (`v0_4p` y `calibrado_ale`):
  - Panel A: Bode Modulo |Z(f)| (escala log-log, mediana + P10-P90 + trazas individuales)
  - Panel B: Bode Fase ∠Z(f) (Z_ideal tejido puro vs Z_meas AFE_ver06 crudo)
  - Panel C: Diagrama de Nyquist (-X vs R)
  - Panel D: Espectro DRT verdadero gamma(ln tau) (mediana + P10-P90)
En `calibrado_ale`, superpone ademas la mediana experimental real de `basedatos_ale1140325.hdf`
(Estados 0, 2, 4) para contraste visual directo.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
RES = BASE / "results"
HDF_ALE = BASE.parent / "basedatos_ale1140325.hdf"


def load_real_ale_medians():
    if not HDF_ALE.exists():
        return None
    with pd.HDFStore(HDF_ALE, mode="r") as st:
        pe = st["/data/pollos_estado"].reset_index(drop=True)
        tb = st["/data/tabla"].reset_index(drop=True)
    out = {}
    for est, cname in [("0", "C0"), ("2", "C1"), ("4", "C2")]:
        g = pe[pe["Estado"].astype(str).str.strip() == est]
        f_ref = None
        z_list = []
        for _, r in g.iterrows():
            sub = tb.iloc[int(r["Primero"]) : int(r["Ultimo"]) + 1].sort_values("Freq")
            f = sub["Freq"].to_numpy(float)
            Z = sub["R"].to_numpy(float) + 1j * sub["X"].to_numpy(float)
            m = (f >= 1e3) & (f <= 1e6)
            if f_ref is None:
                f_ref = f[m]
            if len(f[m]) == len(f_ref):
                z_list.append(Z[m])
        if z_list:
            z_arr = np.array(z_list)
            out[cname] = {
                "freqs": f_ref,
                "z_mag_med": np.nanmedian(np.abs(z_arr), axis=0),
                "z_pha_med": np.nanmedian(np.degrees(np.angle(z_arr)), axis=0),
                "z_re_med": np.nanmedian(z_arr.real, axis=0),
                "z_im_med": np.nanmedian(z_arr.imag, axis=0),
            }
    return out


def plot_dataset_spectra(npz_path: Path, out_png: Path, title: str, real_overlay=None):
    d = np.load(npz_path, allow_pickle=True)
    freqs = d["freqs_hz"]
    tau = d["tau_s"]
    f_tau = 1.0 / (2.0 * np.pi * tau)
    y = d["class_id"]
    cnames = [str(x) for x in d["class_names"].tolist()] if "class_names" in d else ["C0", "C1", "C2"]

    Z_meas = d["Z_meas_re"] + 1j * d["Z_meas_im"]
    Z_ideal = d["Z_ideal_re"] + 1j * d["Z_ideal_im"]
    gamma = d["gamma_true"]

    colors = {"C0": "#0f766e", "C1": "#d97706", "C2": "#b91c1c"}
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0), dpi=200)

    # Panel A: Bode Modulo |Z(f)|
    ax = axes[0, 0]
    for cid, cname in enumerate(cnames):
        c = colors.get(cname, "#1d4ed8")
        idx = np.where(y == cid)[0]
        mag_k = np.abs(Z_meas[idx]) / 1e3
        for ii in idx[:12]:
            ax.loglog(freqs / 1e3, np.abs(Z_meas[ii]) / 1e3, color=c, alpha=0.14, lw=0.8)
        med = np.median(mag_k, axis=0)
        p10, p90 = np.percentile(mag_k, [10, 90], axis=0)
        ax.loglog(freqs / 1e3, med, color=c, lw=2.3, label=f"{cname} sintetico (mediana)")
        ax.fill_between(freqs / 1e3, p10, p90, color=c, alpha=0.16)
        if real_overlay and cname in real_overlay:
            ro = real_overlay[cname]
            step = max(1, len(ro["freqs"]) // 22)
            ax.loglog(ro["freqs"][::step] / 1e3, ro["z_mag_med"][::step] / 1e3,
                      "o", color=c, ms=3.8, mec="black", mew=0.6, label=f"{cname} real HDF (med)")
    ax.set_title("A. Bode Modulo |Z(f)| — 3 000 muestras (P10-P90 + trazas)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Frecuencia (kHz)"); ax.set_ylabel("|Z| (kOhm)")
    ax.grid(True, which="both", ls="--", alpha=0.32)
    ax.legend(fontsize=7.8, ncol=2 if real_overlay else 1)

    # Panel B: Bode Fase (Z_ideal vs Z_meas AFE_ver06)
    ax = axes[0, 1]
    for cid, cname in enumerate(cnames):
        c = colors.get(cname, "#1d4ed8")
        idx = np.where(y == cid)[0]
        ph_m = np.degrees(np.angle(Z_meas[idx]))
        ph_i = np.degrees(np.angle(Z_ideal[idx]))
        med_m = np.median(ph_m, axis=0)
        p10_m, p90_m = np.percentile(ph_m, [10, 90], axis=0)
        med_i = np.median(ph_i, axis=0)
        ax.semilogx(freqs / 1e3, med_m, color=c, lw=2.2, label=f"{cname} AFE_ver06 crudo")
        ax.fill_between(freqs / 1e3, p10_m, p90_m, color=c, alpha=0.14)
        ax.semilogx(freqs / 1e3, med_i, "--", color=c, lw=1.6, label=f"{cname} tejido puro (ideal)")
    ax.axvline(100.0, color="#64748b", ls=":", lw=1.2)
    ax.set_title("B. Bode Fase: Tejido Puro vs AFE_ver06 Crudo (P10-P90)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Frecuencia (kHz)"); ax.set_ylabel("Fase (deg)")
    ax.grid(True, which="both", ls="--", alpha=0.32)
    ax.legend(fontsize=7.6, ncol=2)

    # Panel C: Diagrama de Nyquist (-X vs R) — tejido ideal limpio + muestras AFE
    ax = axes[1, 0]
    for cid, cname in enumerate(cnames):
        c = colors.get(cname, "#1d4ed8")
        idx = np.where(y == cid)[0]
        for ii in idx[:18]:
            ax.plot(Z_ideal[ii].real / 1e3, -Z_ideal[ii].imag / 1e3, color=c, alpha=0.22, lw=0.9)
        re_med = np.median(Z_ideal[idx].real, axis=0) / 1e3
        im_med = -np.median(Z_ideal[idx].imag, axis=0) / 1e3
        ax.plot(re_med, im_med, color=c, lw=2.5, label=f"{cname} tejido puro (mediana)")
        if real_overlay and cname in real_overlay:
            ro = real_overlay[cname]
            m100 = ro["freqs"] <= 100e3
            step = max(1, int(m100.sum()) // 16)
            ax.plot(ro["z_re_med"][m100][::step] / 1e3, -ro["z_im_med"][m100][::step] / 1e3,
                    "o", color=c, ms=3.8, mec="black", mew=0.6, label=f"{cname} real HDF <=100k")
    ax.set_title("C. Diagrama de Nyquist (-X vs R, 1 kHz-1 MHz)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Resistencia R (kOhm)"); ax.set_ylabel("Reactancia -X (kOhm)")
    ax.grid(True, ls="--", alpha=0.32)
    ax.legend(fontsize=7.8, ncol=2 if real_overlay else 1)

    # Panel D: Espectro DRT verdadero gamma(ln tau)
    ax = axes[1, 1]
    for cid, cname in enumerate(cnames):
        c = colors.get(cname, "#1d4ed8")
        idx = np.where(y == cid)[0]
        g_k = gamma[idx] / 1e3
        med = np.median(g_k, axis=0)
        p10, p90 = np.percentile(g_k, [10, 90], axis=0)
        ax.semilogx(f_tau / 1e3, med, color=c, lw=2.3, label=f"{cname} DRT (mediana)")
        ax.fill_between(f_tau / 1e3, p10, p90, color=c, alpha=0.18)
    ax.set_xlim(0.08, 1200)
    ax.set_title("D. Espectro DRT Generador gamma(ln tau) (mediana y P10-P90)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Frecuencia caracteristica f_c = 1/(2*pi*tau) (kHz)")
    ax.set_ylabel("Densidad gamma(ln tau) (kOhm)")
    ax.grid(True, which="both", ls="--", alpha=0.32)
    ax.legend(fontsize=8.3)

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print("Guardada:", out_png)


def main():
    real_meds = load_real_ale_medians()
    plot_dataset_spectra(
        RES / "v0_4p" / "dataset_drt_c0_c1_c2_3000m_100f.npz",
        RES / "v0_4p" / "fig_espectros_sinteticos_v0_4p.png",
        "Espectros Sinteticos DRT C0/C1/C2 — Escenario v0_4p (4 Puntas Limpio, 3 000 muestras)",
        real_overlay=None,
    )
    plot_dataset_spectra(
        RES / "calibrado_ale" / "dataset_drt_c0_c1_c2_3000m_100f.npz",
        RES / "calibrado_ale" / "fig_espectros_sinteticos_calibrado_ale.png",
        "Espectros Sinteticos DRT C0/C1/C2 — Escenario calibrado_ale vs Mediana Real HDF",
        real_overlay=real_meds,
    )


if __name__ == "__main__":
    main()
