"""
Generador del Protocolo Experimental y Numerico DRT para Atun Congelado (C0, C1, C2)
Proyecto CIAICO — Guia metodologica para Tesis Doctoral (DRT + EIS 4P + Edge AI / HIL)

Genera:
  1) Figura cientifica ilustrativa 300 DPI (inversion DRT real por Tikhonov NNLS sobre
     arcos bimodales sinteticos representativos de 0, 1 y 2 descongelaciones).
  2) PDF unificado de 4 paginas A4 listo para entregar a la doctoranda:
     drt_atun_protocolo/Protocolo_Experimental_DRT_Atun_C0_C1_C2_CIAICO.pdf
"""

from pathlib import Path
from datetime import date
import base64
import subprocess
import numpy as np
from scipy.optimize import lsq_linear
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

FIG_PATH = RES_DIR / "fig_drt_c0_c1_c2_ilustrativa.png"
HTML_PATH = RES_DIR / "protocolo_drt_atun.html"
PDF_PATH = ROOT / "Protocolo_Experimental_DRT_Atun_C0_C1_C2_CIAICO.pdf"

EDGE_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
]


def generate_illustrative_drt_figure():
    """
    Genera una figura cientifica de 3 paneles (Nyquist, Residuos Lin-KK, Espectro DRT)
    ejecutando una inversion DRT real (Tikhonov L2 de 2a derivada + positividad NNLS)
    sobre espectros sinteticos ilustrativos representativos de C0, C1 y C2.
    """
    rng = np.random.default_rng(42)

    # 73 frecuencias log-espaciadas de 100 Hz a 1 MHz (18 pts/decada)
    freqs = np.logspace(2, 6, 73)
    omega = 2.0 * np.pi * freqs

    # Malla fina de tiempos de relajacion tau (80 nodos)
    tau_min = 1.0 / (2.0 * np.pi * 2.0e6)
    tau_max = 1.0 / (2.0 * np.pi * 50.0)
    ln_tau = np.linspace(np.log(tau_min), np.log(tau_max), 80)
    tau = np.exp(ln_tau)
    d_ln_tau = ln_tau[1] - ln_tau[0]
    f_tau = 1.0 / (2.0 * np.pi * tau)

    def gaussian_peak(ln_t, f0_hz, area_ohm, sigma_ln):
        mu = np.log(1.0 / (2.0 * np.pi * f0_hz))
        raw = np.exp(-0.5 * ((ln_t - mu) / sigma_ln) ** 2)
        return raw * (area_ohm / np.sum(raw * d_ln_tau))

    # Perfiles DRT verdaderos ilustrativos (en kOhm):
    # C0: membranas intactas -> pico beta alto y relativamente estrecho (~28 kHz)
    # C1: 1 descongelacion -> cae area beta (~38%), se ensancha y desplaza (~42 kHz)
    # C2: 2 descongelaciones -> fuerte colapso de membrana (~65% caida), mas ancho (~65 kHz)
    # Todos comparten una cola/pico alfa pequeno en baja frecuencia (~260 Hz)
    scenarios = {
        "C0 (0 desc.)": {
            "R_inf": 1.35, "f_b": 28e3, "A_b": 7.8, "s_b": 0.42,
            "f_a": 260.0, "A_a": 1.6, "s_a": 0.55,
            "color": "#0f766e", "marker": "o"
        },
        "C1 (1 desc.)": {
            "R_inf": 1.28, "f_b": 42e3, "A_b": 4.9, "s_b": 0.56,
            "f_a": 250.0, "A_a": 1.5, "s_a": 0.58,
            "color": "#d97706", "marker": "s"
        },
        "C2 (2 desc.)": {
            "R_inf": 1.22, "f_b": 68e3, "A_b": 2.7, "s_b": 0.72,
            "f_a": 240.0, "A_a": 1.4, "s_a": 0.62,
            "color": "#b91c1c", "marker": "^"
        },
    }

    # Matriz de diseno DRT: Z(w) = R_inf + sum_m (gamma_m * d_ln_tau) / (1 + j*w*tau_m)
    M = len(tau)
    N = len(freqs)
    wt = np.outer(omega, tau)
    K_re = (1.0 / (1.0 + wt ** 2)) * d_ln_tau
    K_im = (-wt / (1.0 + wt ** 2)) * d_ln_tau

    # Columna para R_inf (solo parte real)
    A_re = np.hstack([np.ones((N, 1)), K_re])
    A_im = np.hstack([np.zeros((N, 1)), K_im])
    A_full = np.vstack([A_re, A_im])

    # Matriz de regularizacion Tikhonov 2a derivada sobre gamma (no penaliza R_inf)
    L2 = np.zeros((M - 2, M + 1))
    for i in range(M - 2):
        L2[i, i + 1] = 1.0
        L2[i, i + 2] = -2.0
        L2[i, i + 3] = 1.0

    lam = 0.08  # regularizacion uniforme para las 3 clases

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.35), dpi=300)
    plt.rcParams.update({"font.size": 8.2})

    # Panel A: Nyquist, Panel B: Lin-KK residuals (C0 limpio vs artefacto), Panel C: DRT
    ax_nyq, ax_kk, ax_drt = axes

    for label, p in scenarios.items():
        gamma_true = (
            gaussian_peak(ln_tau, p["f_b"], p["A_b"], p["s_b"])
            + gaussian_peak(ln_tau, p["f_a"], p["A_a"], p["s_a"])
        )
        Z_clean = p["R_inf"] + (K_re + 1j * K_im) @ gamma_true
        # Ruido experimental realista (~0.35% de |Z|)
        noise = (rng.normal(0, 0.0035, N) + 1j * rng.normal(0, 0.0035, N)) * np.abs(Z_clean)
        Z_meas = Z_clean + noise

        # Inversion DRT real (Tikhonov L2 + positividad x >= 0)
        y_vec = np.concatenate([Z_meas.real, Z_meas.imag])
        A_reg = np.vstack([A_full, np.sqrt(lam) * L2])
        y_reg = np.concatenate([y_vec, np.zeros(M - 2)])
        res = lsq_linear(A_reg, y_reg, bounds=(0.0, np.inf))
        x_hat = res.x
        gamma_hat = x_hat[1:]
        Z_fit = x_hat[0] + (K_re + 1j * K_im) @ gamma_hat

        # Panel A: Nyquist
        ax_nyq.plot(
            Z_meas.real, -Z_meas.imag,
            linestyle="none", marker=p["marker"], markersize=2.8,
            color=p["color"], alpha=0.75, label=label
        )
        ax_nyq.plot(Z_fit.real, -Z_fit.imag, color=p["color"], lw=1.35)

        # Panel C: DRT extraido vs eje logaritmico de frecuencia f_c = 1/(2*pi*tau)
        ax_drt.plot(f_tau / 1e3, gamma_hat, color=p["color"], lw=1.8, label=label)
        ax_drt.fill_between(f_tau / 1e3, 0, gamma_hat, color=p["color"], alpha=0.11)

        # Guardar C0 para el panel Lin-KK
        if label.startswith("C0"):
            rel_re = 100.0 * (Z_meas.real - Z_fit.real) / np.abs(Z_meas)
            rel_im = 100.0 * (Z_meas.imag - Z_fit.imag) / np.abs(Z_meas)
            # Simular un mal contacto / deriva en < 250 Hz para mostrar que detecta Lin-KK
            rel_bad = rel_im.copy()
            low_mask = freqs < 350.0
            rel_bad[low_mask] += 3.2 * (350.0 / freqs[low_mask]) ** 0.45 * np.sign(rng.normal(size=low_mask.sum()))

            ax_kk.semilogx(freqs / 1e3, rel_re, "o-", ms=2.4, lw=0.9, color="#0f766e", label=r"$\Delta_{\mathrm{Re}}$ (válido)")
            ax_kk.semilogx(freqs / 1e3, rel_im, "s-", ms=2.4, lw=0.9, color="#1d4ed8", label=r"$\Delta_{\mathrm{Im}}$ (válido)")
            ax_kk.semilogx(
                freqs[low_mask] / 1e3, rel_bad[low_mask],
                "x--", ms=4.2, lw=1.0, color="#b91c1c", label="Deriva/ruido (descartar)"
            )

    # Formato Panel A
    ax_nyq.set_title("A. Diagrama de Nyquist (datos + ajuste DRT)", fontsize=8.6, fontweight="bold", pad=5)
    ax_nyq.set_xlabel(r"Resistencia $Z'$ (k$\Omega$)")
    ax_nyq.set_ylabel(r"Reactancia $-Z''$ (k$\Omega$)")
    ax_nyq.set_xlim(0.5, 11.8)
    ax_nyq.set_ylim(-0.2, 5.1)
    ax_nyq.grid(True, ls="--", alpha=0.35)
    ax_nyq.legend(loc="upper right", fontsize=7.0, framealpha=0.95)
    ax_nyq.annotate(
        "Arco β colapsa\n(C0 → C1 → C2)",
        xy=(4.8, 2.35), xytext=(0.85, 3.95),
        fontsize=6.9, color="#334155", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0)
    )

    # Formato Panel B
    ax_kk.axhspan(-1.0, 1.0, color="#dcfce7", alpha=0.65, label="Banda válida (±1%)")
    ax_kk.axhline(2.0, color="#dc2626", ls=":", lw=1.0)
    ax_kk.axhline(-2.0, color="#dc2626", ls=":", lw=1.0)
    ax_kk.set_title("B. Control de calidad Lin-KK previo al DRT", fontsize=8.6, fontweight="bold", pad=5)
    ax_kk.set_xlabel("Frecuencia (kHz)")
    ax_kk.set_ylabel("Residuo relativo (%)")
    ax_kk.set_ylim(-5.2, 5.2)
    ax_kk.grid(True, which="both", ls="--", alpha=0.3)
    ax_kk.legend(loc="upper right", fontsize=6.6, framealpha=0.95)

    # Formato Panel C
    ax_drt.set_xscale("log")
    ax_drt.set_title(r"C. Espectro DRT $\gamma(\ln\tau)$ extraído (Tikhonov)", fontsize=8.6, fontweight="bold", pad=5)
    ax_drt.set_xlabel(r"Frecuencia característica $f_c = 1/(2\pi\tau)$ (kHz)")
    ax_drt.set_ylabel(r"Densidad $\gamma(\ln\tau)$ (k$\Omega$)")
    ax_drt.set_xlim(0.08, 1200)
    ax_drt.set_ylim(0, 8.8)
    ax_drt.grid(True, which="both", ls="--", alpha=0.3)
    ax_drt.legend(loc="upper left", fontsize=7.0, framealpha=0.95)
    ax_drt.annotate(
        "Pico α / interfaz\n(aislado < 1 kHz)",
        xy=(0.26, 1.3), xytext=(0.12, 3.55),
        fontsize=6.8, color="#334155",
        arrowprops=dict(arrowstyle="->", color="#475569", lw=0.9)
    )
    ax_drt.annotate(
        "Pico β (membranas):\ncae área ΔR_β,\nse ensancha y desplaza",
        xy=(46, 3.85), xytext=(1050, 6.35), ha="right",
        fontsize=6.6, color="#0f172a", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.0)
    )

    fig.suptitle(
        "Simulación ilustrativa de la firma EIS + Lin-KK + DRT esperada en atún congelado (C0 → C1 → C2)",
        fontsize=9.6, fontweight="bold", y=0.99, color="#0f172a"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_PATH, dpi=300)
    plt.close(fig)
    print(f"Figura ilustrativa generada: {FIG_PATH}")


def img_b64(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


SVG_WORKFLOW = """
<svg viewBox="0 0 820 132" xmlns="http://www.w3.org/2000/svg" style="width:100%; height:auto; display:block;">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
    </marker>
  </defs>
  <rect x="2" y="2" width="816" height="128" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>

  <!-- Box 1 -->
  <rect x="14" y="18" width="142" height="96" rx="6" fill="#ecfdf5" stroke="#059669" stroke-width="1.5"/>
  <text x="85" y="34" text-anchor="middle" font-size="8.6" font-weight="700" fill="#065f46">1. MUESTRAS PAREADAS</text>
  <text x="85" y="49" text-anchor="middle" font-size="7.8" fill="#1e293b">N = 15–30 lomos atún</text>
  <text x="85" y="62" text-anchor="middle" font-size="7.8" fill="#1e293b">Ciclos C0 → C1 → C2</text>
  <text x="85" y="76" text-anchor="middle" font-size="7.5" fill="#475569">T fija (−18°C / +4°C)</text>
  <text x="85" y="89" text-anchor="middle" font-size="7.5" fill="#475569">Termopar + Drip loss %</text>
  <text x="85" y="102" text-anchor="middle" font-size="7.5" fill="#475569">Orientación fibras fija</text>

  <line x1="156" y1="66" x2="176" y2="66" stroke="#334155" stroke-width="1.6" marker-end="url(#arr)"/>

  <!-- Box 2 -->
  <rect x="178" y="18" width="144" height="96" rx="6" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.5"/>
  <text x="250" y="34" text-anchor="middle" font-size="8.6" font-weight="700" fill="#1e3a8a">2. ADQUISICIÓN 4P</text>
  <text x="250" y="49" text-anchor="middle" font-size="7.8" fill="#1e293b">Sonda Kelvin 4 puntas</text>
  <text x="250" y="62" text-anchor="middle" font-size="7.8" fill="#1e293b">100 Hz – 1 MHz (log)</text>
  <text x="250" y="76" text-anchor="middle" font-size="7.5" fill="#475569">AFE_ver06 + Autoshunt</text>
  <text x="250" y="89" text-anchor="middle" font-size="7.5" fill="#475569">Verif. patrón resistivo</text>
  <text x="250" y="102" text-anchor="middle" font-size="7.5" fill="#475569">3 barridos (&lt;1% deriva)</text>

  <line x1="322" y1="66" x2="342" y2="66" stroke="#334155" stroke-width="1.6" marker-end="url(#arr)"/>

  <!-- Box 3 -->
  <rect x="344" y="18" width="136" height="96" rx="6" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>
  <text x="412" y="34" text-anchor="middle" font-size="8.6" font-weight="700" fill="#92400e">3. FILTRO Lin-KK</text>
  <text x="412" y="49" text-anchor="middle" font-size="7.8" fill="#1e293b">Test Kramers-Kronig</text>
  <text x="412" y="62" text-anchor="middle" font-size="7.8" fill="#1e293b">Causalidad y ruido</text>
  <text x="412" y="76" text-anchor="middle" font-size="7.5" fill="#475569">Aceptar residuo &lt; 1–2%</text>
  <text x="412" y="89" text-anchor="middle" font-size="7.5" fill="#475569">Recorte BF ruidosa</text>
  <text x="412" y="102" text-anchor="middle" font-size="7.5" fill="#475569">Término jωL0 si aplica</text>

  <line x1="480" y1="66" x2="500" y2="66" stroke="#334155" stroke-width="1.6" marker-end="url(#arr)"/>

  <!-- Box 4 -->
  <rect x="502" y="18" width="144" height="96" rx="6" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.5"/>
  <text x="574" y="34" text-anchor="middle" font-size="8.6" font-weight="700" fill="#5b21b6">4. INVERSIÓN DRT</text>
  <text x="574" y="49" text-anchor="middle" font-size="7.8" fill="#1e293b">Kernels RBF (50–80p)</text>
  <text x="574" y="62" text-anchor="middle" font-size="7.8" fill="#1e293b">Tikhonov L2 + γ ≥ 0</text>
  <text x="574" y="76" text-anchor="middle" font-size="7.5" fill="#475569">λ por GCV / CV Re-Im</text>
  <text x="574" y="89" text-anchor="middle" font-size="7.5" fill="#475569">(uniforme en C0/C1/C2)</text>
  <text x="574" y="102" text-anchor="middle" font-size="7.5" fill="#475569">Extraer R∞, ΔRβ, τβ, σβ</text>

  <line x1="646" y1="66" x2="666" y2="66" stroke="#334155" stroke-width="1.6" marker-end="url(#arr)"/>

  <!-- Box 5 -->
  <rect x="668" y="18" width="138" height="96" rx="6" fill="#f0fdf4" stroke="#15803d" stroke-width="1.5"/>
  <text x="737" y="34" text-anchor="middle" font-size="8.6" font-weight="700" fill="#166534">5. MODELO Y USO</text>
  <text x="737" y="49" text-anchor="middle" font-size="7.8" fill="#1e293b">Estadística pareada</text>
  <text x="737" y="62" text-anchor="middle" font-size="7.8" fill="#1e293b">Modelo GMM por clase</text>
  <text x="737" y="76" text-anchor="middle" font-size="7.5" fill="#475569">Data Aug. GPU (IA)</text>
  <text x="737" y="89" text-anchor="middle" font-size="7.5" fill="#475569">Compresión 16 polos</text>
  <text x="737" y="102" text-anchor="middle" font-size="7.5" fill="#475569">Emulador HIL (RP#2)</text>
</svg>
"""


def build_html() -> str:
    today_str = date.today().strftime("%d/%m/%Y")
    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8"/>
<title>Protocolo Experimental y Numérico DRT — Atún Congelado (C0, C1, C2) — Proyecto CIAICO</title>
<style>
  @page {{
    size: A4;
    margin: 9.5mm 11mm 10.5mm 11mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    color: #1e293b;
    font-size: 8.35pt;
    line-height: 1.3;
    margin: 0;
    padding: 0;
    background: #ffffff;
  }}
  .page-break {{ page-break-before: always; }}
  .avoid-break {{ break-inside: avoid; }}

  .banner {{
    background: linear-gradient(135deg, #0f172a 0%, #0f766e 100%);
    color: #ffffff;
    padding: 13px 18px;
    border-radius: 7px;
    margin-bottom: 8px;
  }}
  .banner .kicker {{
    font-size: 7.8pt;
    text-transform: uppercase;
    letter-spacing: 1.1px;
    color: #99f6e4;
    font-weight: 700;
  }}
  .banner h1 {{
    margin: 2px 0 3px 0;
    font-size: 14.6pt;
    line-height: 1.18;
    font-weight: 700;
  }}
  .banner .sub {{
    font-size: 8.6pt;
    color: #e2e8f0;
    margin: 0;
  }}
  .meta-bar {{
    display: flex;
    justify-content: space-between;
    font-size: 7.35pt;
    color: #475569;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 3px;
    margin-bottom: 7px;
    white-space: nowrap;
  }}

  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 7px;
    margin-bottom: 9px;
  }}
  .kpi {{
    border: 1px solid #cbd5e1;
    border-top: 3px solid #0f766e;
    border-radius: 6px;
    padding: 6px 8px;
    background: #f8fafc;
  }}
  .kpi.blue {{ border-top-color: #1d4ed8; }}
  .kpi.amber {{ border-top-color: #d97706; }}
  .kpi.purple {{ border-top-color: #7c3aed; }}
  .kpi .lbl {{ font-size: 7.1pt; text-transform: uppercase; color: #64748b; font-weight: 700; }}
  .kpi .val {{ font-size: 11.1pt; font-weight: 800; color: #0f172a; margin: 1px 0; }}
  .kpi .desc {{ font-size: 7.3pt; color: #475569; line-height: 1.22; }}

  h2 {{
    font-size: 10.6pt;
    color: #0f766e;
    border-bottom: 1.5px solid #0f766e;
    padding-bottom: 2px;
    margin: 8px 0 4px 0;
    break-after: avoid;
  }}
  h2.top {{ margin-top: 0; }}
  h3 {{
    font-size: 8.9pt;
    color: #0f172a;
    margin: 6px 0 3px 0;
    break-after: avoid;
  }}
  p {{ margin: 0 0 4.5px 0; text-align: justify; }}
  ul, ol {{ margin: 2px 0 4.5px 0; padding-left: 16px; }}
  li {{ margin-bottom: 2px; }}

  .callout {{
    background: #f0fdfa;
    border-left: 3.5px solid #0f766e;
    padding: 5.5px 9px;
    border-radius: 0 5px 5px 0;
    margin: 5px 0 6px 0;
    font-size: 8.0pt;
  }}
  .callout.amber {{
    background: #fffbeb;
    border-left-color: #d97706;
  }}
  .callout.blue {{
    background: #eff6ff;
    border-left-color: #1d4ed8;
  }}
  .callout.red {{
    background: #fef2f2;
    border-left-color: #dc2626;
  }}

  .eq-box {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 6px 10px;
    margin: 6px 0 7px 0;
    font-family: "Cambria Math", "Segoe UI", serif;
    font-size: 9.2pt;
    text-align: center;
    color: #0f172a;
  }}

  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 4px 0 6px 0;
    font-size: 7.7pt;
  }}
  th {{
    background: #0f766e;
    color: #ffffff;
    font-weight: 600;
    text-align: left;
    padding: 3.2px 5.5px;
    border: 1px solid #0f766e;
  }}
  td {{
    padding: 2.8px 5.5px;
    border: 1px solid #cbd5e1;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  .ctr {{ text-align: center; }}
  .nowrap {{ white-space: nowrap; }}

  .fig-box {{
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 6px 8px;
    background: #ffffff;
    margin: 6px 0 8px 0;
    text-align: center;
  }}
  .fig-box img {{
    max-width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  .fig-cap {{
    font-size: 7.7pt;
    color: #475569;
    text-align: left;
    margin-top: 5px;
    line-height: 1.28;
  }}

  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    align-items: start;
  }}
  .two-col-wide {{
    display: grid;
    grid-template-columns: 1.15fr 0.85fr;
    gap: 10px;
    align-items: start;
  }}

  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 7.8pt;
    background: #f1f5f9;
    padding: 0.5px 3.5px;
    border-radius: 3px;
    color: #0f172a;
  }}
  th code {{
    background: rgba(255, 255, 255, 0.2);
    color: #ffffff;
  }}
  pre {{
    background: #0f172a;
    color: #e2e8f0;
    font-family: Consolas, "Courier New", monospace;
    font-size: 7.45pt;
    padding: 7px 10px;
    border-radius: 5px;
    margin: 5px 0 7px 0;
    line-height: 1.32;
    overflow: hidden;
  }}

  .checklist {{
    list-style: none;
    padding-left: 2px;
    margin: 3px 0 6px 0;
  }}
  .checklist li {{
    margin-bottom: 3px;
    font-size: 8.1pt;
  }}
  .box-chk {{
    display: inline-block;
    width: 9px;
    height: 9px;
    border: 1.2px solid #0f766e;
    border-radius: 1.5px;
    margin-right: 5px;
    vertical-align: -1px;
  }}

  .page-footer {{
    margin-top: 10px;
    padding-top: 5px;
    border-top: 1px solid #cbd5e1;
    font-size: 7.4pt;
    color: #64748b;
    display: flex;
    justify-content: space-between;
  }}
</style>
</head>
<body>

<!-- ==================== PÁGINA 1 ==================== -->
<div class="banner">
  <div class="kicker">PROYECTO CIAICO &bull; GU&Iacute;A METODOL&Oacute;GICA DE TESIS DOCTORAL (EIS 4P + DRT)</div>
  <h1>Protocolo Experimental y Num&eacute;rico para Modelado DRT de At&uacute;n Congelado (0, 1 y 2 Descongelaciones)</h1>
  <p class="sub">Dise&ntilde;o de campa&ntilde;a pareada (C0, C1, C2), adquisici&oacute;n tetrapolar Kelvin, validaci&oacute;n Kramers-Kronig (Lin-KK), inversi&oacute;n DRT regularizada y conexi&oacute;n con Data Augmentation en GPU y Emulador HIL</p>
</div>

<div class="meta-bar">
  <span><b>Instrumentaci&oacute;n:</b> Sonda Kelvin 4P + AFE_ver06 / Red Pitaya Gen 2 (o analizador ref.)</span>
  <span><b>Estados objetivo:</b> C0 (0 desc.), C1 (1 desc.), C2 (2 desc.)</span>
  <span><b>Fecha:</b> {today_str}</span>
</div>

<div class="kpi-grid">
  <div class="kpi">
    <div class="lbl">DISE&Ntilde;O MUESTRAL</div>
    <div class="val">N = 15&ndash;30 lomos</div>
    <div class="desc">Muestras pareadas C0 &rarr; C1 &rarr; C2 en zonas adyacentes intactas</div>
  </div>
  <div class="kpi blue">
    <div class="lbl">CONTROL T&Eacute;RMICO</div>
    <div class="val">&minus;18 &deg;C / +4 &deg;C</div>
    <div class="desc">Temperatura id&eacute;ntica verificada con termopar en n&uacute;cleo</div>
  </div>
  <div class="kpi amber">
    <div class="lbl">BARRIDO EIS 4P</div>
    <div class="val">100 Hz &ndash; 1 MHz</div>
    <div class="desc">10&ndash;20 pts/d&eacute;cada (log), autoshunt y patr&oacute;n resistivo</div>
  </div>
  <div class="kpi purple">
    <div class="lbl">FILTRO DE CALIDAD</div>
    <div class="val">Lin-KK &lt; 1&ndash;2%</div>
    <div class="desc">Causalidad obligatoria previa a Tikhonov NNLS (&gamma; &ge; 0)</div>
  </div>
</div>

<h2 class="top">1. Prop&oacute;sito del Protocolo y Fundamento Cient&iacute;fico</h2>
<p>
  El objetivo de esta gu&iacute;a es establecer un <b>procedimiento experimental y num&eacute;rico reproducible</b> para obtener la <b>Distribuci&oacute;n de Tiempos de Relajaci&oacute;n (DRT, <i>Distribution of Relaxation Times</i>)</b> de tejido muscular de at&uacute;n sometido a <b>0, 1 y 2 ciclos controlados de descongelaci&oacute;n&ndash;recongelaci&oacute;n (<code>C0</code>, <code>C1</code>, <code>C2</code>)</b>. Cada ciclo de congelaci&oacute;n&ndash;descongelaci&oacute;n genera recristalizaci&oacute;n de hielo que perfora progresivamente las membranas celulares, liberando fluido intracelular (exudado o <i>drip loss</i>) y alterando la firma diel&eacute;ctrica del tejido.
</p>

<div class="fig-box avoid-break" style="padding: 6px 8px;">
  {SVG_WORKFLOW}
  <div class="fig-cap"><b>Figura 1.</b> Flujo completo del protocolo experimental y computacional: desde la preparaci&oacute;n pareada de muestras y adquisici&oacute;n tetrapolar Kelvin hasta la inversi&oacute;n DRT regularizada, el an&aacute;lisis estad&iacute;stico de biomarcadores y su proyecci&oacute;n a <i>Data Augmentation</i> (GPU) y emulaci&oacute;n HIL (RP#2).</div>
</div>

<h3>&iquest;Por qu&eacute; un modelo DRT en lugar de solo Fricke/Cole-Cole o espectros crudos?</h3>
<div class="two-col avoid-break">
  <div>
    <ul>
      <li><b>Sin suposici&oacute;n de circuito previo:</b> los modelos cl&aacute;sicos (Fricke de 1 polo o Cole-Cole fraccionario con <i>(j&omega;)<sup>&alpha;</sup></i>) obligan a asumir de antemano cu&aacute;ntos arcos existen y dependen de optimizadores no lineales sensibles a m&iacute;nimos locales. El problema inverso DRT es <b>convexo</b> y describe arcos deprimidos y procesos m&uacute;ltiples de forma natural.</li>
      <li><b>Separaci&oacute;n de procesos biof&iacute;sicos:</b> en el diagrama de Nyquist las dispersiones &alpha; y &beta; se solapan; en el dominio DRT aparecen como <b>picos diferenciados en &tau;</b>, aislando la integridad de membrana celular (pico &beta;) de posibles artefactos residuales de interfaz en baja frecuencia (pico &alpha;).</li>
    </ul>
  </div>
  <div>
    <ul>
      <li><b>Continuidad con los hallazgos de 4 puntas (CIAICO):</b> el estudio previo del grupo demostr&oacute; que en 3 puntas los clasificadores sufren <i>Shortcut Learning</i> por artefactos inductivos y de contacto por encima de 100 kHz. Combinar <b>medida tetrapolar Kelvin</b> con <b>DRT</b> garantiza que los marcadores reflejen da&ntilde;o celular real.</li>
      <li><b>Doble valor para la tesis y el proyecto:</b> los espectros DRT reales de <code>C0/C1/C2</code> sirven tanto para <b>an&aacute;lisis biof&iacute;sico explicable</b> (publicaci&oacute;n Q1) como de base generativa para <b><i>Data Augmentation</i> f&iacute;sica en GPU</b> y para el <b>emulador HIL en tiempo real (16 polos)</b>.</li>
    </ul>
  </div>
</div>

<div class="callout amber avoid-break">
  <b>Principio rector del protocolo:</b> la inversi&oacute;n DRT es un problema inverso mal condicionado (ecuaci&oacute;n integral de Fredholm de 1.&ordm; tipo). Una medida con deriva t&eacute;rmica, contacto inestable o sin calibrar produce <b>picos DRT espurios</b> que invalidan la comparaci&oacute;n entre <code>C0</code>, <code>C1</code> y <code>C2</code>. La disciplina en las Fases 1 y 2 (temperatura, contacto y calibraci&oacute;n) determina la calidad del modelo matem&aacute;tico final.
</div>

<!-- ==================== PÁGINA 2 ==================== -->
<div class="page-break"></div>

<h2 class="top">2. Fase 1: Dise&ntilde;o Experimental de Ciclos (<code>C0</code>, <code>C1</code>, <code>C2</code>)</h2>

<h3>2.1. Preparaci&oacute;n de muestras, geometr&iacute;a y control de anisotrop&iacute;a</h3>
<ul>
  <li><b>Tama&ntilde;o muestral recomendado:</b> <b>N = 15 a 30 lomos independientes</b> de at&uacute;n ultracongelado de origen trazable (mismo lote comercial si se estudia exclusivamente el efecto de los ciclos, o m&uacute;ltiples lotes debidamente etiquetados para evaluar variabilidad inter-lote).</li>
  <li><b>Dimensiones del bloque:</b> cortar paralelep&iacute;pedos homog&eacute;neos de al menos <b>4 &times; 4 &times; 3 cm</b> (evitar zonas de piel, espina o m&uacute;sculo oscuro/sangacho para reducir dispersi&oacute;n estructural; asegurar que la separaci&oacute;n entre electrodos externos sea &le; 1/3 del tama&ntilde;o del bloque para evitar distorsiones de frontera del campo el&eacute;ctrico).</li>
  <li><b>Dise&ntilde;o pareado sin re-pinchar el mismo punto:</b> dividir visualmente la cara superior de cada bloque en 3 cuadrantes (A, B, C) para medir <code>C0</code> en A, <code>C1</code> en B y <code>C2</code> en C (con 2&ndash;3 r&eacute;plicas espaciales por cuadrante). <b>Nunca insertar la sonda sobre los orificios de ciclos anteriores</b>, ya que el hueco relleno de exudado o escarcha distorsiona la corriente.</li>
  <li><b>Orientaci&oacute;n respecto a las fibras musculares:</b> el tejido muscular de at&uacute;n es fuertemente <b>anisotr&oacute;pico</b>. Fijar siempre la misma orientaci&oacute;n de la l&iacute;nea de los 4 electrodos (preferiblemente <b>paralela</b> a las miofibrillas, y opcionalmente registrar tambi&eacute;n la <b>perpendicular</b> como variable etiquetada).</li>
  <li><b>Variable de referencia destructiva gratuita (<i>Drip Loss</i>):</b> pesar cada bloque con balanza de precisi&oacute;n (&plusmn;0.01 g) antes de descongelar y tras secar suavemente el exudado superficial al completar cada ciclo: <code>DripLoss(%) = 100 &middot; (m_antes &minus; m_despues) / m_antes</code>.</li>
</ul>

<h3>2.2. Control t&eacute;rmico estricto y calendario de ciclos</h3>
<p>
  La conductividad i&oacute;nica del tejido cambia ~2&ndash;3 %/&deg;C y la fracci&oacute;n de agua congelada cambia dr&aacute;sticamente cerca del punto criosc&oacute;pico (&minus;1 a &minus;5 &deg;C). Por ello, <b>todas las medidas comparables deben ejecutarse exactamente a la misma temperatura de n&uacute;cleo</b>, medida con termopar calibrado en un bloque testigo id&eacute;ntico colocado junto a las muestras.
</p>

<table>
  <thead>
    <tr>
      <th style="width:12%;">Estado</th>
      <th style="width:45%;">Protocolo A: Cadena de Fr&iacute;o (medici&oacute;n congelado a &minus;18 &deg;C)</th>
      <th style="width:43%;">Protocolo B (Control opcional): Atemperado a +4 &deg;C</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><b><code>C0</code> (0 desc.)</b></td>
      <td>Ultracongelado de origen, equilibrado &ge; 24 h a <b>&minus;18 &deg;C &plusmn; 1 &deg;C</b>. Medir directamente a &minus;18 &deg;C en cuadrante A.</td>
      <td>Descongelado &uacute;nico controlado desde C0 en c&aacute;mara a <b>+4 &deg;C</b> (12&ndash;18 h hasta n&uacute;cleo a +4 &deg;C). Medir a +4 &deg;C (m&aacute;xima SNR).</td>
    </tr>
    <tr>
      <td class="nowrap"><b><code>C1</code> (1 desc.)</b></td>
      <td>Descongelar en c&aacute;mara a +4 &deg;C (12&ndash;18 h hasta n&uacute;cleo +2..+4 &deg;C, bolsa sellada anti-deshidrataci&oacute;n) &rarr; medir <i>drip loss</i> &rarr; <b>recongelar a &minus;18 &deg;C (&ge; 24 h)</b> &rarr; medir a &minus;18 &deg;C en cuadrante B.</td>
      <td>Tras recongelar C1 (&ge; 24 h a &minus;18 &deg;C), volver a atemperar a <b>+4 &deg;C</b> y medir el da&ntilde;o acumulado de 1 ciclo completo sin interferencia de hielo.</td>
    </tr>
    <tr>
      <td class="nowrap"><b><code>C2</code> (2 desc.)</b></td>
      <td>Repetir exactamente el mismo ciclo (+4 &deg;C en bolsa sellada &rarr; <i>drip loss</i> &rarr; <b>recongelar a &minus;18 &deg;C &ge; 24 h</b>) &rarr; medir a &minus;18 &deg;C en cuadrante C.</td>
      <td>Tras 2.&ordm; recongelado (&ge; 24 h a &minus;18 &deg;C), atemperar de nuevo a <b>+4 &deg;C</b> y medir. Permite cruzar la firma DRT en fresco vs congelado.</td>
    </tr>
  </tbody>
</table>

<div class="callout blue avoid-break">
  <b>Recomendaci&oacute;n para tesis doctoral:</b> ejecutar el <b>Protocolo A (&minus;18 &deg;C)</b> como experimento principal (orientado al despliegue industrial no destructivo en cadena de fr&iacute;o) y acompa&ntilde;arlo de un subconjunto de control en <b>Protocolo B (+4 &deg;C)</b> (p. ej. 6&ndash;8 bloques paralelos). Comparar los DRT a &minus;18 &deg;C y a +4 &deg;C demuestra de forma irrefutable que el colapso del pico &beta; procede de la rotura de membranas y no de un artefacto del contacto con el hielo.
</div>

<h2>3. Fase 2: Protocolo de Adquisici&oacute;n EIS en 4 Puntas (Kelvin)</h2>

<div class="two-col-wide avoid-break">
  <div>
    <ul>
      <li><b>Topolog&iacute;a 4 puntas obligatoria:</b> electrodos externos <code>Force+/Force&minus;</code> para inyecci&oacute;n de corriente y electrodos internos <code>Sense+/Sense&minus;</code> para sensado diferencial de alta impedancia (<code>AFE_ver06</code> + <i>autoshunt</i> activo o analizador de referencia calibrado en 4P).</li>
      <li><b>Banda y densidad espectral:</b> barrido <b>logar&iacute;tmico uniforme</b> con <b>10&ndash;20 puntos por d&eacute;cada</b> (60&ndash;100 frecuencias) desde <b>100 Hz hasta 1 MHz</b> (si el soporte mec&aacute;nico ofrece buena SNR en 40&ndash;100 Hz, ampliar hasta 40 Hz para resolver mejor la dispersi&oacute;n &alpha;).</li>
      <li><b>Profundidad y presi&oacute;n constantes:</b> utilizar un tope mec&aacute;nico o gu&iacute;a para clavar las 4 agujas siempre a la misma profundidad (p. ej. 8&ndash;10 mm) y evitar micro-movimientos durante el barrido (fuente principal de ruido &lt; 500 Hz).</li>
      <li><b>Control de linealidad:</b> al inicio de la campa&ntilde;a, medir un bloque a amplitud nominal <i>V<sub>exc</sub></i> y a <i>V<sub>exc</sub>/2</i>; los espectros deben coincidir mejor que 0.5 %.</li>
      <li><b>Control de estacionariedad:</b> en cada punto realizar <b>3 barridos consecutivos r&aacute;pidos (&lt; 2 s/barrido)</b>. Si entre el barrido 1 y el 3 la impedancia deriva &gt; 1 % (por micro-deshielo local en las puntas), descartar y repetir tras estabilizar.</li>
      <li><b>Calibraci&oacute;n y verificaci&oacute;n con patr&oacute;n resistivo:</b> activar la calibraci&oacute;n anal&iacute;tica del equipo (o calibraci&oacute;n <i>Open/Short/Load</i> en analizador de laboratorio) y verificar al inicio de cada sesi&oacute;n sobre una <b>resistencia patr&oacute;n de precisi&oacute;n</b> (externa de 1 k&Omega;/10 k&Omega; en las 4 pinzas, o <code>R11</code> cuando la PCB <code>AFE_ver06</code> est&eacute; operativa) que la fase queda en <b>0&deg; &plusmn; 0.5&deg;</b> en toda la banda; si persiste desfase residual en alta frecuencia, aplicar correcci&oacute;n compleja por rango de <i>autoshunt</i> antes de invertir el DRT.</li>
    </ul>
  </div>
  <div>
    <h3 style="margin-top:0;">Metadatos obligatorios por archivo CSV</h3>
    <table>
      <thead><tr><th>Campo</th><th>Formato / Ejemplo</th></tr></thead>
      <tbody>
        <tr><td><code>sample_id</code></td><td><code>TUNA_L01_B03</code> (lote y bloque)</td></tr>
        <tr><td><code>cycle_class</code></td><td><code>C0</code>, <code>C1</code> o <code>C2</code></td></tr>
        <tr><td><code>temp_core_C</code></td><td><code>-18.2</code> (termopar calibrado)</td></tr>
        <tr><td><code>orientation</code></td><td><code>PAR</code> (paralela) / <code>PERP</code></td></tr>
        <tr><td><code>quadrant_rep</code></td><td><code>A_r1</code>, <code>A_r2</code>, <code>B_r1</code>...</td></tr>
        <tr><td><code>drip_loss_pct</code></td><td><code>0.00</code>, <code>2.45</code>, <code>4.80</code></td></tr>
        <tr><td><code>shunt_range</code></td><td>Rango activo por frecuencia</td></tr>
        <tr><td><code>f_Hz, Z_re, Z_im</code></td><td>Impedancia compleja calibrada (&Omega;)</td></tr>
      </tbody>
    </table>
    <p style="font-size:7.6pt; color:#475569; margin-top:4px;">
      <b>Trazabilidad:</b> guardar siempre tanto los datos crudos como los calibrados y el identificador del archivo de calibraci&oacute;n de esa sesi&oacute;n.
    </p>
  </div>
</div>

<!-- ==================== PÁGINA 3 ==================== -->
<div class="page-break"></div>

<h2 class="top">4. Fase 3: Validaci&oacute;n <code>Lin-KK</code> e Inversi&oacute;n Num&eacute;rica del Modelo DRT</h2>

<h3>4.1. Control de calidad previo obligatorio: Test de Kramers-Kronig (<code>Lin-KK</code>)</h3>
<p>
  Antes de calcular cualquier espectro DRT, cada barrido calibrado <i>Z(&omega;) = Z'(&omega;) + jZ''(&omega;)</i> debe superar el test lineal de Kramers-Kronig (<b><code>Lin-KK</code></b>, implementado en <code>impedance.py</code> y <code>pyDRTtools</code>), que comprueba si la parte real y la parte imaginaria son mutuamente consistentes bajo causalidad, linealidad y estacionariedad:
</p>
<ul>
  <li><b>Criterio de aceptaci&oacute;n:</b> residuos relativos <i>&Delta;<sub>Re</sub>(&omega;)</i> y <i>&Delta;<sub>Im</sub>(&omega;)</i> distribuidos aleatoriamente alrededor de cero con amplitud <b>&lt; 1 %</b> (m&aacute;ximo tolerable <b>2 %</b> en extremos de banda para tejido congelado de muy alta impedancia).</li>
  <li><b>Acci&oacute;n ante fallo localizado:</b> si el residuo supera el 2 % solo en baja frecuencia (p. ej. &lt; 250 Hz por inestabilidad mec&aacute;nica) o cerca de 1 MHz (inductancia residual de cables), <b>recortar esa banda de forma homog&eacute;nea</b> o incluir el t&eacute;rmino inductivo <i>j&omega;L<sub>0</sub></i> en el ajuste. Si el residuo presenta tendencias sistem&aacute;ticas en toda la banda, descartar la medida (deriva t&eacute;rmica o mal contacto).</li>
</ul>

<h3>4.2. Formulaci&oacute;n matem&aacute;tica de la inversi&oacute;n DRT regularizada (Tikhonov + positividad)</h3>
<p>
  La impedancia biol&oacute;gica se modela como una resistencia &oacute;hmica de alta frecuencia <i>R<sub>&infin;</sub></i> (m&aacute;s una posible inductancia residual <i>L<sub>0</sub></i>) en serie con una distribuci&oacute;n continua no negativa de elementos <i>RC</i> elementales <i>&gamma;(ln &tau;) &ge; 0</i>, discretizada sobre <i>M = 50&ndash;80</i> nodos logar&iacute;tmicos (o funciones de base radial Gaussianas, RBF):
</p>

<div class="eq-box">
  Z(&omega;) = R<sub>&infin;</sub> + j&omega;L<sub>0</sub> + &int;<sub>0</sub><sup>&infin;</sup> [&gamma;(ln &tau;) / (1 + j&omega;&tau;)] d(ln &tau;)
  &nbsp;&nbsp;&rArr;&nbsp;&nbsp;
  min<sub>&theta;&ge;0</sub> {{ &Vert;A<sub>Re</sub>&theta; &minus; Z'&Vert;<sub>2</sub><sup>2</sup> + &Vert;A<sub>Im</sub>&theta; &minus; Z''&Vert;<sub>2</sub><sup>2</sup> + &lambda;&Vert;L&theta;&Vert;<sub>2</sub><sup>2</sup> }}
</div>

<div class="callout amber avoid-break">
  <b>Regla de oro para evitar sesgo entre clases (<code>&lambda;</code> uniforme):</b> el par&aacute;metro de regularizaci&oacute;n <code>&lambda;</code> controla la suavidad de los picos DRT (un <code>&lambda;</code> demasiado peque&ntilde;o divide un pico real en varios picos falsos por ruido; un <code>&lambda;</code> demasiado grande fusiona picos adyacentes). <b>Nunca debe ajustarse <code>&lambda;</code> manualmente de forma distinta para <code>C0</code>, <code>C1</code> y <code>C2</code>.</b> Debe seleccionarse objetivamente mediante <b>validaci&oacute;n cruzada Real&ndash;Imaginaria</b> o <b>GCV</b> (<i>Generalized Cross-Validation</i>) sobre el conjunto de espectros v&aacute;lidos y aplicarse con el mismo criterio en las tres clases.
</div>

<div class="fig-box avoid-break">
  <img src="{img_b64(FIG_PATH)}" style="max-height: 215px;" alt="Simulacion ilustrativa EIS Lin-KK y DRT C0 C1 C2"/>
  <div class="fig-cap"><b>Figura 2 (Ilustrativa &mdash; datos sint&eacute;ticos procesados con inversi&oacute;n DRT Tikhonov NNLS real).</b> <b>A:</b> evoluci&oacute;n esperada en el diagrama de Nyquist al pasar de 0 a 2 descongelaciones (colapso progresivo del arco deprimido &beta;). <b>B:</b> diagn&oacute;stico <code>Lin-KK</code> mostrando una banda v&aacute;lida (&lt; 1 %) frente a un artefacto de deriva en baja frecuencia (&lt; 350 Hz) que debe recortarse. <b>C:</b> espectro DRT extra&iacute;do <i>&gamma;(ln &tau;)</i> donde la rotura de membranas se cuantifica directamente como ca&iacute;da del &aacute;rea <i>&Delta;R<sub>&beta;</sub></i>, ensanchamiento <i>&sigma;<sub>&beta;</sub></i> y desplazamiento de <i>f<sub>c,&beta;</sub></i>, mientras el proceso lento &alpha;/interfaz queda aislado por debajo de 1 kHz.</div>
</div>

<h3>4.3. Biomarcadores DRT a extraer y an&aacute;lisis estad&iacute;stico recomendado</h3>
<table>
  <thead>
    <tr>
      <th style="width:17%;">Biomarcador DRT</th>
      <th style="width:27%;">Definici&oacute;n num&eacute;rica</th>
      <th style="width:33%;">Significado biof&iacute;sico esperado (C0 &rarr; C1 &rarr; C2)</th>
      <th style="width:23%;">Contraste estad&iacute;stico</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b><code>R_inf</code></b></td>
      <td>T&eacute;rmino constante en alta frecuencia (&Omega;)</td>
      <td>Conductividad del medio global (agua/electrolitos); ligera ca&iacute;da o variaci&oacute;n por redistribuci&oacute;n de fluido.</td>
      <td>ANOVA medidas repetidas / Friedman (pareado)</td>
    </tr>
    <tr>
      <td><b>&Aacute;rea pico &beta; (<code>&Delta;R_&beta;</code>)</b></td>
      <td>Integral de <i>&gamma;(ln &tau;)</i> en la ventana &beta; (~2&ndash;300 kHz)</td>
      <td><b>Marcador principal:</b> barrera de membranas intactas. <b>Cae progresivamente</b> con cada descongelaci&oacute;n.</td>
      <td>Friedman + post-hoc Wilcoxon (Bonferroni)</td>
    </tr>
    <tr>
      <td><b>Frec./tiempo &beta; (<code>&tau;_&beta;</code>)</b></td>
      <td>Centroide o m&aacute;ximo del pico &beta; (<i>f<sub>c</sub> = 1/(2&pi;&tau;<sub>&beta;</sub>)</i>)</td>
      <td>Tama&ntilde;o/capacitancia efectiva celular. Suele <b>desplazarse hacia frecuencias m&aacute;s altas</b> (&tau; menor) al degradarse.</td>
      <td>Correlaci&oacute;n Spearman con <code>drip_loss_pct</code></td>
    </tr>
    <tr>
      <td><b>Anchura &beta; (<code>&sigma;_&beta;</code> / FWHM)</b></td>
      <td>Anchura a media altura en escala <i>ln &tau;</i></td>
      <td>Heterogeneidad estructural del tejido: <b>aumenta</b> conforme el da&ntilde;o por cristales de hielo es irregular.</td>
      <td>Efecto tama&ntilde;o (&eta;&sup2; / Cliff&rsquo;s &delta;) entre clases</td>
    </tr>
    <tr>
      <td><b>Pico &alpha; / interfaz (<code>&Delta;R_&alpha;</code>)</b></td>
      <td>Integral en banda lenta (&lt; 1 kHz, si se alcanza 100 Hz)</td>
      <td>Difusi&oacute;n i&oacute;nica extracelular y polarizaci&oacute;n residual. Permite <b>controlar calidad de contacto</b> sin contaminar &beta;.</td>
      <td>Control de confusores / an&aacute;lisis de sensibilidad</td>
    </tr>
  </tbody>
</table>

<!-- ==================== PÁGINA 4 ==================== -->
<div class="page-break"></div>

<h2 class="top">5. Fase 4: Conexi&oacute;n con <i>Data Augmentation</i> (GPU) y Emulador HIL (RP#2)</h2>
<p>
  Una vez validados los espectros DRT experimentales de los <i>N</i> lomos en <code>C0</code>, <code>C1</code> y <code>C2</code>, el modelo f&iacute;sico obtenido se conecta directamente con las otras dos l&iacute;neas del proyecto CIAICO sin cambiar de representaci&oacute;n matem&aacute;tica:
</p>

<div class="two-col avoid-break">
  <div class="callout" style="margin:0;">
    <b>1. Generador probabil&iacute;stico para <i>Data Augmentation</i> en GPU</b>
    <ol style="margin-bottom:0; font-size:8.1pt;">
      <li>Ajustar una distribuci&oacute;n multivariante (media + covarianza o <i>Gaussian Mixture Model</i>) sobre los par&aacute;metros DRT experimentales <code>(R_inf, &Delta;R_&beta;, &tau;_&beta;, &sigma;_&beta;, &Delta;R_&alpha;, &tau;_&alpha;)</code> de cada clase <code>C0</code>, <code>C1</code> y <code>C2</code>.</li>
      <li>Muestrear en Google Cloud GPU <b>10<sup>5</sup> perfiles DRT sint&eacute;ticos</b> por clase: todas las curvas generadas cumplen <b>Kramers-Kronig</b> y reproducen arcos deprimidos reales.</li>
      <li>Multiplicar por la funci&oacute;n de transferencia del <code>AFE_ver06</code>, a&ntilde;adir contactos asim&eacute;tricos (500 &Omega;&ndash;1.5 M&Omega;) y ruido equivalente para entrenar <code>BiSweep-GRU</code> sin <i>Shortcut Learning</i>.</li>
    </ol>
  </div>
  <div class="callout blue" style="margin:0;">
    <b>2. Proyecci&oacute;n directa a 16 polos para el Emulador HIL (RP#2)</b>
    <ol style="margin-bottom:0; font-size:8.1pt;">
      <li>Proyectar el espectro DRT continuo <i>&gamma;(ln &tau;)</i> de cada clase a una base compacta de <b>16 polos logar&iacute;tmicos</b> (<code>w_m = &gamma;_m &middot; &Delta;ln&tau;</code>).</li>
      <li>Discretizar cada polo mediante Tustin en <b>Operador Delta</b> (como en <code>hil_afe_rp2/fase1_modelo_discreto_hil.py</code>, error &lt; 0.003 % con solo 16 <code>DSP48E1</code> = 7.3 % de la Zynq-7020).</li>
      <li>Cargar los coeficientes en RP#2 en &lt; 1 ms para generar <b>miles de barridos f&iacute;sicos reales en RP#1</b> (con DAC/ADC 14b y <i>autoshunt</i> reales) sin consumir m&aacute;s at&uacute;n.</li>
    </ol>
  </div>
</div>

<h3>5.1. Esqueleto de referencia en Python (inversi&oacute;n DRT reproducible con <code>scipy</code>)</h3>
<pre># Librerias recomendadas: impedance (Lin-KK), pyDRTtools (RBF + GCV), scipy.optimize.lsq_linear
omega = 2 * np.pi * freqs_Hz                             # Frecuencias validas tras filtro Lin-KK (&lt; 1-2%)
ln_tau = np.linspace(np.log(1/(2*np.pi*2e6)), np.log(1/(2*np.pi*50.0)), 80)
tau, d_ln = np.exp(ln_tau), (ln_tau[1] - ln_tau[0])
wt = np.outer(omega, tau)
K_re = (1.0 / (1.0 + wt**2)) * d_ln;   K_im = (-wt / (1.0 + wt**2)) * d_ln
A = np.vstack([np.hstack([np.ones((len(omega), 1)), K_re]),
               np.hstack([np.zeros((len(omega), 1)), K_im])])
# Regularizacion Tikhonov L2 (2a derivada sobre gamma, sin penalizar R_inf) con lambda elegido por GCV
res = lsq_linear(np.vstack([A, np.sqrt(lam) * L2]), np.concatenate([Z.real, Z.imag, np.zeros(len(L2))]), bounds=(0, np.inf))
R_inf, gamma_hat = res.x[0], res.x[1:]                   # gamma_hat &ge; 0 listo para extraer &Delta;R_&beta;, &tau;_&beta;, &sigma;_&beta;</pre>

<h2>6. Errores Comunes que Arruinan un DRT y Checklist de Laboratorio</h2>

<div class="two-col avoid-break">
  <div>
    <h3 style="margin-top:0;">Errores cr&iacute;ticos a evitar</h3>
    <table>
      <thead><tr><th>Error habitual</th><th>Consecuencia / Soluci&oacute;n</th></tr></thead>
      <tbody>
        <tr><td><b>Omitir verificaci&oacute;n con patr&oacute;n resistivo</b></td><td>Polos residuales del AFE/cables (1.7 MHz) aparecen como falsos picos DRT &rarr; <b>verificar 0&deg; &plusmn; 0.5&deg; con patr&oacute;n</b> (externo o <code>R11</code>).</td></tr>
        <tr><td><b>Temperatura distinta entre C0/C1/C2</b></td><td>Enmascara el da&ntilde;o celular &rarr; <b>verificar n&uacute;cleo con termopar</b> antes de cada serie.</td></tr>
        <tr><td><b>Re-pinchar el mismo orificio</b></td><td>Exudado/aire altera el campo &rarr; <b>usar cuadrantes A, B, C separados</b>.</td></tr>
        <tr><td><b>Ajustar <code>&lambda;</code> a ojo por muestra</b></td><td>Introduce sesgo artificial en altura y anchura &rarr; <b>criterio GCV/CV uniforme</b>.</td></tr>
        <tr><td><b>Omitir test <code>Lin-KK</code></b></td><td>El ruido de baja frecuencia genera picos fantasma &rarr; <b>recortar puntos &gt; 2 %</b>.</td></tr>
        <tr><td><b>Solo medir 3 puntas</b></td><td>La polarizaci&oacute;n e inductancia dominan el espectro &rarr; <b>4 puntas Kelvin obligatorio</b>.</td></tr>
      </tbody>
    </table>
  </div>
  <div class="callout" style="margin:0;">
    <h3 style="margin-top:0;">Checklist operativo de campa&ntilde;a</h3>
    <p style="font-size:7.9pt; font-weight:700; color:#0f766e; margin-bottom:2px;">Antes de cada sesi&oacute;n:</p>
    <ul class="checklist">
      <li><span class="box-chk"></span>Equilibrar muestras &ge; 24 h a temperatura objetivo y anotar lectura del termopar testigo.</li>
      <li><span class="box-chk"></span>Limpiar las 4 agujas con alcohol isoprop&iacute;lico y secar.</li>
      <li><span class="box-chk"></span>Verificar la calibraci&oacute;n anal&iacute;tica / compleja sobre resistencia patr&oacute;n de precisi&oacute;n (externa o <code>R11</code> en <code>AFE_ver06</code>): fase 0&deg; &plusmn; 0.5&deg;.</li>
      <li><span class="box-chk"></span>Verificar prueba de linealidad (<i>V<sub>exc</sub></i> vs <i>V<sub>exc</sub>/2</i> &lt; 0.5 %).</li>
    </ul>
    <p style="font-size:7.9pt; font-weight:700; color:#0f766e; margin-bottom:2px;">Durante la medida:</p>
    <ul class="checklist">
      <li><span class="box-chk"></span>Pesar muestra (<i>drip loss</i>) y anotar orientaci&oacute;n de fibras.</li>
      <li><span class="box-chk"></span>Insertar sonda con tope mec&aacute;nico en cuadrante intacto.</li>
      <li><span class="box-chk"></span>Adquirir 3 barridos consecutivos (&lt; 2 s) y confirmar deriva &lt; 1 %.</li>
    </ul>
    <p style="font-size:7.9pt; font-weight:700; color:#0f766e; margin-bottom:2px;">En el procesado de datos:</p>
    <ul class="checklist">
      <li><span class="box-chk"></span>Ejecutar filtro <code>Lin-KK</code> (&lt; 1&ndash;2 %) y archivar tasa de rechazo.</li>
      <li><span class="box-chk"></span>Invertir DRT con <code>&lambda;</code> uniforme (GCV) y comprobar ajuste sobre <i>Z'</i> y <i>Z''</i>.</li>
      <li><span class="box-chk"></span>Exportar tabla de biomarcadores y perfiles de 16 polos para GPU/HIL.</li>
    </ul>
  </div>
</div>

<div class="page-footer">
  <span>Proyecto CIAICO &mdash; Protocolo Experimental y Num&eacute;rico DRT para At&uacute;n Congelado (C0, C1, C2)</span>
  <span>Generado el {today_str} &bull; Carpeta: <code>drt_atun_protocolo/</code></span>
</div>

</body>
</html>
"""


def render_pdf(html_path: Path, pdf_path: Path):
    edge = next((p for p in EDGE_CANDIDATES if p.exists()), None)
    if edge is None:
        raise FileNotFoundError("No se encontro Microsoft Edge o Google Chrome para renderizar PDF.")
    cmd = [
        str(edge),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Error al generar PDF ({res.returncode}): {res.stderr}")
    size_kb = pdf_path.stat().st_size / 1024.0
    print(f"PDF generado correctamente: {pdf_path} ({size_kb:.1f} KB)")


def main():
    generate_illustrative_drt_figure()
    html = build_html()
    HTML_PATH.write_text(html, encoding="utf-8")
    render_pdf(HTML_PATH, PDF_PATH)


if __name__ == "__main__":
    main()
