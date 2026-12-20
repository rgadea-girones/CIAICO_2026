"""
Generador de PDF Unificado — Línea 2 HIL (Fase 1 Teórica + Validación + Valoración TFM RTL vs HLS)
Construye HTML/CSS autocontenido (6 páginas A4 balanceadas) con diagramas vectoriales SVG,
las 4 figuras a 300 DPI y la tabla numérica real de validación frente a LTspice 26.2,
renderizando a PDF mediante Microsoft Edge headless.
"""

import base64
import csv
import subprocess
from pathlib import Path
from datetime import date

BASE_DIR = Path(__file__).resolve().parent
RES_DIR = BASE_DIR / "results"
OUT_HTML = RES_DIR / "guia_hil_unificada.html"
OUT_PDF = BASE_DIR / "Guia_HIL_Fase1_y_Valoracion_TFM_RedPitaya.pdf"

EDGE_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]


def find_edge() -> Path:
    for p in EDGE_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError("No se encontró msedge.exe para renderizar el PDF.")


def img_b64(filename: str) -> str:
    data = (RES_DIR / filename).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def build_phase1_rows() -> str:
    rows = []
    with (RES_DIR / "tabla_fase1_hil_vs_ltspice.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fk = float(r["freq_Hz"]) / 1e3
            lt_m, lt_p = float(r["Z_LTspice_mag"]), float(r["Z_LTspice_deg"])
            tu_m, tu_p = float(r["Z_Tustin_f64_mag"]), float(r["Z_Tustin_f64_deg"])
            fp_m, fp_p = float(r["Z_FPGA_Delta_14b_mag"]), float(r["Z_FPGA_Delta_14b_deg"])
            ef_t_m, ef_t_p = float(r["err_FPGA_vs_Tustin_pct"]), float(r["err_FPGA_vs_Tustin_deg"])
            ef_l_m, ef_l_p = float(r["err_FPGA_vs_LTspice_pct"]), float(r["err_FPGA_vs_LTspice_deg"])
            rows.append(
                f"<tr>"
                f"<td class='num'><b>{fk:g} kHz</b></td>"
                f"<td class='num'>{lt_m:.1f} &Omega;</td>"
                f"<td class='num'>{lt_p:+.2f}&deg;</td>"
                f"<td class='num'>{fp_m:.1f} &Omega;</td>"
                f"<td class='num'>{fp_p:+.2f}&deg;</td>"
                f"<td class='num'>{ef_t_m:+.3f}%</td>"
                f"<td class='num'>{ef_t_p:+.3f}&deg;</td>"
                f"<td class='num'>{ef_l_m:+.2f}%</td>"
                f"<td class='num'>{ef_l_p:+.2f}&deg;</td>"
                f"</tr>"
            )
    return "\n".join(rows)


SVG_HIL_ARCH = r"""
<svg viewBox="0 0 940 232" xmlns="http://www.w3.org/2000/svg" style="width:100%; height:auto; font-family:'Segoe UI', Arial, sans-serif;">
  <defs>
    <marker id="aB" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1d4ed8"/>
    </marker>
    <marker id="aG" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#15803d"/>
    </marker>
    <marker id="aP" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#7c3aed"/>
    </marker>
    <marker id="aO" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706"/>
    </marker>
  </defs>

  <!-- RP#1 Box -->
  <rect x="8" y="8" width="320" height="216" rx="8" fill="#f8fafc" stroke="#64748b" stroke-width="1.4"/>
  <text x="168" y="26" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">RP#1 — INSTRUMENTO REAL (Red Pitaya Gen 2, Zynq-7020)</text>

  <rect x="20" y="38" width="128" height="172" rx="6" fill="#eff6ff" stroke="#3b82f6"/>
  <text x="84" y="56" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e3a8a">App Python + ARM</text>
  <text x="84" y="72" text-anchor="middle" font-size="8.2" fill="#334155">AI-Impedance-</text>
  <text x="84" y="84" text-anchor="middle" font-size="8.2" fill="#334155">Spectroscopy</text>
  <text x="84" y="102" text-anchor="middle" font-size="8.2" fill="#1e40af">SCPI + SSH</text>
  <text x="84" y="116" text-anchor="middle" font-size="8.2" fill="#334155">Calibración 4P</text>
  <text x="84" y="130" text-anchor="middle" font-size="8.2" fill="#334155">Inferencia Edge AI</text>
  <rect x="28" y="148" width="112" height="50" rx="4" fill="#dbeafe" stroke="#60a5fa"/>
  <text x="84" y="164" text-anchor="middle" font-size="8.3" font-weight="700" fill="#1e3a8a">FPGA1 (Producción)</text>
  <text x="84" y="177" text-anchor="middle" font-size="7.8" fill="#1e40af">DDS + Correlador I/Q</text>
  <text x="84" y="189" text-anchor="middle" font-size="7.8" fill="#1e40af">125 MSPS + Autoshunt</text>

  <!-- RP#1 IO pins -->
  <rect x="166" y="42" width="148" height="28" rx="4" fill="#ffffff" stroke="#1d4ed8"/>
  <text x="240" y="59" text-anchor="middle" font-size="9" font-weight="700" fill="#1d4ed8">OUT1: DAC1 (+Vgen/2)</text>

  <rect x="166" y="78" width="148" height="28" rx="4" fill="#ffffff" stroke="#1d4ed8"/>
  <text x="240" y="95" text-anchor="middle" font-size="9" font-weight="700" fill="#1d4ed8">OUT2: DAC2 (−Vgen/2)</text>

  <rect x="166" y="114" width="148" height="28" rx="4" fill="#fef3c7" stroke="#d97706"/>
  <text x="240" y="131" text-anchor="middle" font-size="8.8" font-weight="700" fill="#92400e">E1: DIO0_N..3_N (Shunt)</text>

  <rect x="166" y="150" width="148" height="28" rx="4" fill="#ffffff" stroke="#15803d"/>
  <text x="240" y="167" text-anchor="middle" font-size="9" font-weight="700" fill="#15803d">IN1: ADC1 (V_tejido)</text>

  <rect x="166" y="186" width="148" height="28" rx="4" fill="#ffffff" stroke="#7c3aed"/>
  <text x="240" y="203" text-anchor="middle" font-size="9" font-weight="700" fill="#6d28d9">IN2: ADC2 (V_I TIA)</text>

  <!-- RP#2 Box -->
  <rect x="466" y="8" width="466" height="216" rx="8" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.5"/>
  <text x="699" y="26" text-anchor="middle" font-size="10.5" font-weight="700" fill="#14532d">RP#2 — EMULADOR HIL (STEMlab 125-14 Low Noise Gen 1, Zynq-7020)</text>

  <!-- RP#2 IO pins -->
  <rect x="478" y="42" width="114" height="28" rx="4" fill="#ffffff" stroke="#1d4ed8"/>
  <text x="535" y="59" text-anchor="middle" font-size="8.8" font-weight="700" fill="#1d4ed8">IN1: ADC1 (LV ±1V)</text>

  <rect x="478" y="78" width="114" height="28" rx="4" fill="#ffffff" stroke="#1d4ed8"/>
  <text x="535" y="95" text-anchor="middle" font-size="8.8" font-weight="700" fill="#1d4ed8">IN2: ADC2 (LV ±1V)</text>

  <rect x="478" y="114" width="114" height="28" rx="4" fill="#fef3c7" stroke="#d97706"/>
  <text x="535" y="131" text-anchor="middle" font-size="8.6" font-weight="700" fill="#92400e">E1: e1_shunt[3:0]</text>

  <rect x="478" y="150" width="114" height="28" rx="4" fill="#ffffff" stroke="#15803d"/>
  <text x="535" y="167" text-anchor="middle" font-size="8.8" font-weight="700" fill="#15803d">OUT1: DAC1 (14b)</text>

  <rect x="478" y="186" width="114" height="28" rx="4" fill="#ffffff" stroke="#7c3aed"/>
  <text x="535" y="203" text-anchor="middle" font-size="8.8" font-weight="700" fill="#6d28d9">OUT2: DAC2 (14b)</text>

  <!-- FPGA2 Core -->
  <rect x="608" y="40" width="166" height="174" rx="6" fill="#dcfce7" stroke="#15803d" stroke-width="1.4"/>
  <text x="691" y="57" text-anchor="middle" font-size="9.5" font-weight="700" fill="#14532d">FPGA2: hil_afe_core</text>
  <text x="691" y="70" text-anchor="middle" font-size="8" fill="#166534">125 MHz (Ts = 8 ns) | II = 1</text>

  <rect x="618" y="78" width="146" height="34" rx="4" fill="#ffffff" stroke="#16a34a"/>
  <text x="691" y="92" text-anchor="middle" font-size="8.2" font-weight="700" fill="#14532d">Entrada común + Dif.</text>
  <text x="691" y="104" text-anchor="middle" font-size="7.6" fill="#334155">u = ADC1 − ADC2 → RC_in</text>

  <rect x="618" y="118" width="146" height="44" rx="4" fill="#ffffff" stroke="#16a34a"/>
  <text x="691" y="132" text-anchor="middle" font-size="8.2" font-weight="700" fill="#14532d">Cascada Operador Delta</text>
  <text x="691" y="144" text-anchor="middle" font-size="7.6" fill="#334155">Canal V (3 DSP) | Canal I (3 DSP)</text>
  <text x="691" y="155" text-anchor="middle" font-size="7.4" fill="#15803d">Latencia simétrica Δt_V = Δt_I</text>

  <rect x="618" y="168" width="146" height="38" rx="4" fill="#fef3c7" stroke="#d97706"/>
  <text x="691" y="182" text-anchor="middle" font-size="8.1" font-weight="700" fill="#92400e">LUT 16 Bancos Autoshunt</text>
  <text x="691" y="194" text-anchor="middle" font-size="7.5" fill="#92400e">+ PRNG Ruido + Ext. DRT (16p)</text>

  <!-- ARM2 PS -->
  <rect x="788" y="40" width="132" height="174" rx="6" fill="#ffffff" stroke="#0f766e" stroke-width="1.3"/>
  <text x="854" y="58" text-anchor="middle" font-size="9.3" font-weight="700" fill="#115e59">ARM PS (RP#2)</text>
  <text x="854" y="72" text-anchor="middle" font-size="8" fill="#334155">Servidor de Escenarios</text>
  <text x="854" y="92" text-anchor="middle" font-size="7.8" fill="#0f766e">• Tejido Fricke/Cole</text>
  <text x="854" y="106" text-anchor="middle" font-size="7.8" fill="#0f766e">• Degradación Yake (k)</text>
  <text x="854" y="120" text-anchor="middle" font-size="7.8" fill="#0f766e">• Contactos asimétricos</text>
  <text x="854" y="134" text-anchor="middle" font-size="7.8" fill="#0f766e">• Patrón cal. R11=1 kΩ</text>
  <text x="854" y="148" text-anchor="middle" font-size="7.8" fill="#0f766e">• Perfiles DRT (16–32p)</text>
  <rect x="796" y="164" width="116" height="40" rx="4" fill="#ccfbf1" stroke="#0d9488"/>
  <text x="854" y="180" text-anchor="middle" font-size="8" font-weight="700" fill="#115e59">AXI4-Lite (&lt; 1 ms)</text>
  <text x="854" y="193" text-anchor="middle" font-size="7.4" fill="#115e59">Carga m_α, shift, d0, g1</text>

  <!-- Interconnects between RP#1 and RP#2 -->
  <line x1="314" y1="56" x2="474" y2="56" stroke="#1d4ed8" stroke-width="1.8" marker-end="url(#aB)"/>
  <text x="394" y="50" text-anchor="middle" font-size="8" font-weight="600" fill="#1d4ed8">Coax 1 (≤30 cm)</text>

  <line x1="314" y1="92" x2="474" y2="92" stroke="#1d4ed8" stroke-width="1.8" marker-end="url(#aB)"/>
  <text x="394" y="86" text-anchor="middle" font-size="8" font-weight="600" fill="#1d4ed8">Coax 2 (≤30 cm)</text>

  <line x1="314" y1="128" x2="474" y2="128" stroke="#d97706" stroke-width="1.8" stroke-dasharray="5,2" marker-end="url(#aO)"/>
  <text x="394" y="122" text-anchor="middle" font-size="8" font-weight="700" fill="#b45309">4 hilos E1 + GND</text>

  <line x1="478" y1="164" x2="318" y2="164" stroke="#15803d" stroke-width="1.8" marker-end="url(#aG)"/>
  <text x="394" y="158" text-anchor="middle" font-size="8" font-weight="600" fill="#15803d">Coax 3 (igual long.)</text>

  <line x1="478" y1="200" x2="318" y2="200" stroke="#7c3aed" stroke-width="1.8" marker-end="url(#aP)"/>
  <text x="394" y="194" text-anchor="middle" font-size="8" font-weight="600" fill="#6d28d9">Coax 4 (igual long.)</text>

  <!-- Internal ARM -> FPGA2 arrow -->
  <line x1="788" y1="184" x2="776" y2="184" stroke="#0d9488" stroke-width="1.8" marker-end="url(#aG)"/>
</svg>
"""

SVG_DSP48_DELTA = r"""
<svg viewBox="0 0 880 128" xmlns="http://www.w3.org/2000/svg" style="width:100%; height:auto; font-family:'Segoe UI', Arial, sans-serif;">
  <defs>
    <marker id="ar" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1e293b"/>
    </marker>
  </defs>
  <rect x="6" y="6" width="868" height="116" rx="7" fill="#f8fafc" stroke="#94a3b8" stroke-dasharray="4,3"/>
  <text x="440" y="21" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e3a8a">MAPEO 1:1 DE UNA CELDA OPERADOR DELTA SOBRE UN ÚNICO XILINX DSP48E1 (1 ciclo @ 125 MHz = 8 ns)</text>

  <!-- u_avg -->
  <rect x="20" y="40" width="108" height="36" rx="5" fill="#dbeafe" stroke="#1d4ed8"/>
  <text x="74" y="55" text-anchor="middle" font-size="8.8" font-weight="700" fill="#1e3a8a">u_avg[n]</text>
  <text x="74" y="68" text-anchor="middle" font-size="7.6" fill="#1e40af">0.5·(u[n]+u[n−1])</text>

  <!-- Pre-adder D - A -->
  <circle cx="176" cy="58" r="18" fill="#ffffff" stroke="#1e3a8a" stroke-width="1.6"/>
  <text x="176" y="55" text-anchor="middle" font-size="8.5" font-weight="700" fill="#1e3a8a">D − A</text>
  <text x="176" y="67" text-anchor="middle" font-size="7.2" fill="#475569">Pre-adder</text>

  <!-- Multiplier 25x18 -->
  <rect x="236" y="38" width="114" height="40" rx="5" fill="#fef3c7" stroke="#d97706" stroke-width="1.5"/>
  <text x="293" y="54" text-anchor="middle" font-size="8.8" font-weight="700" fill="#92400e">Mult 25×18</text>
  <text x="293" y="68" text-anchor="middle" font-size="7.6" fill="#92400e">× m_α (18b AXI)</text>

  <!-- Barrel shift -->
  <rect x="386" y="40" width="102" height="36" rx="5" fill="#e0e7ff" stroke="#4f46e5"/>
  <text x="437" y="55" text-anchor="middle" font-size="8.8" font-weight="700" fill="#3730a3">Shift &gt;&gt; sh</text>
  <text x="437" y="68" text-anchor="middle" font-size="7.6" fill="#4338ca">sh ∈ [17..34] bits</text>

  <!-- 48-bit Accumulator -->
  <rect x="524" y="36" width="142" height="44" rx="5" fill="#dcfce7" stroke="#15803d" stroke-width="1.6"/>
  <text x="595" y="53" text-anchor="middle" font-size="8.8" font-weight="700" fill="#14532d">Acumulador P (48b)</text>
  <text x="595" y="67" text-anchor="middle" font-size="7.6" fill="#166534">x[n] = x[n−1] + Δ (Q2.38)</text>

  <!-- Output combiner -->
  <rect x="706" y="38" width="152" height="40" rx="5" fill="#f3e8ff" stroke="#7c3aed" stroke-width="1.5"/>
  <text x="782" y="54" text-anchor="middle" font-size="8.8" font-weight="700" fill="#581c87">Salida etapa y[n]</text>
  <text x="782" y="68" text-anchor="middle" font-size="7.6" fill="#6b21a8">d0·u[n] + g1·x[n] (Q2.16)</text>

  <!-- Arrows -->
  <line x1="128" y1="58" x2="155" y2="58" stroke="#1e293b" stroke-width="1.5" marker-end="url(#ar)"/>
  <line x1="194" y1="58" x2="233" y2="58" stroke="#1e293b" stroke-width="1.5" marker-end="url(#ar)"/>
  <line x1="350" y1="58" x2="383" y2="58" stroke="#1e293b" stroke-width="1.5" marker-end="url(#ar)"/>
  <line x1="488" y1="58" x2="521" y2="58" stroke="#1e293b" stroke-width="1.5" marker-end="url(#ar)"/>
  <line x1="666" y1="58" x2="703" y2="58" stroke="#1e293b" stroke-width="1.5" marker-end="url(#ar)"/>

  <!-- Feedback x[n-1] -> Pre-adder A -->
  <polyline points="595,80 595,104 176,104 176,79" fill="none" stroke="#15803d" stroke-width="1.6" marker-end="url(#ar)"/>
  <text x="385" y="100" text-anchor="middle" font-size="8" font-weight="700" fill="#15803d">Realimentación x[n−1] (25 bits superiores del acumulador → puerto A)</text>
</svg>
"""


def main():
    today_str = date.today().strftime("%d/%m/%Y")
    p1_rows = build_phase1_rows()

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8"/>
<title>Guía Técnica HIL (Fase 1) y Valoración TFM RTL vs HLS — Proyecto CIAICO</title>
<style>
  @page {{
    size: A4;
    margin: 11mm 12mm 12mm 12mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    color: #1e293b;
    font-size: 8.9pt;
    line-height: 1.35;
    margin: 0;
    padding: 0;
    background: #ffffff;
  }}
  .page-break {{ page-break-before: always; }}
  .avoid-break {{ break-inside: avoid; }}

  .banner {{
    background: linear-gradient(135deg, #0f172a 0%, #065f46 100%);
    color: #ffffff;
    padding: 12px 18px;
    border-radius: 7px;
    margin-bottom: 8px;
  }}
  .banner .kicker {{
    font-size: 7.9pt;
    text-transform: uppercase;
    letter-spacing: 1.1px;
    color: #6ee7b7;
    font-weight: 700;
  }}
  .banner h1 {{
    margin: 2px 0 3px 0;
    font-size: 14.8pt;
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
    font-size: 7.8pt;
    color: #475569;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 4px;
    margin-bottom: 8px;
  }}

  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 7px;
    margin-bottom: 8px;
  }}
  .kpi {{
    border: 1px solid #cbd5e1;
    border-top: 3px solid #059669;
    border-radius: 6px;
    padding: 6px 8px;
    background: #f8fafc;
  }}
  .kpi.blue {{ border-top-color: #1d4ed8; }}
  .kpi.purple {{ border-top-color: #7c3aed; }}
  .kpi.amber {{ border-top-color: #d97706; }}
  .kpi .lbl {{ font-size: 7.2pt; text-transform: uppercase; color: #64748b; font-weight: 700; }}
  .kpi .val {{ font-size: 11.4pt; font-weight: 800; color: #0f172a; margin: 1px 0; }}
  .kpi .desc {{ font-size: 7.3pt; color: #475569; line-height: 1.2; }}

  h2 {{
    font-size: 11pt;
    color: #065f46;
    border-bottom: 1.8px solid #d1fae5;
    padding-bottom: 2px;
    margin: 9px 0 5px 0;
  }}
  h2.top {{ margin-top: 0; }}
  h3 {{
    font-size: 9.2pt;
    color: #0f172a;
    margin: 6px 0 3px 0;
  }}
  p {{ margin: 0 0 5px 0; text-align: justify; }}
  ul, ol {{ margin: 3px 0 6px 0; padding-left: 17px; }}
  li {{ margin-bottom: 2.2px; }}

  .callout {{
    background: #eff6ff;
    border-left: 4px solid #2563eb;
    padding: 6px 10px;
    border-radius: 0 5px 5px 0;
    margin: 6px 0;
    font-size: 8.4pt;
    line-height: 1.3;
  }}
  .callout.green {{ background: #f0fdf4; border-left-color: #16a34a; }}
  .callout.amber {{ background: #fffbeb; border-left-color: #d97706; }}

  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.8pt;
    margin: 4px 0 7px 0;
  }}
  table.compact td, table.compact th {{ padding: 2.6px 5px; font-size: 7.6pt; }}
  th {{
    background: #065f46;
    color: #ffffff;
    font-weight: 600;
    padding: 4px 6px;
    text-align: left;
    border: 1px solid #065f46;
  }}
  th code {{
    background: rgba(255, 255, 255, 0.2);
    color: #ffffff;
  }}
  td {{
    padding: 3px 6px;
    border: 1px solid #cbd5e1;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  td.ctr, th.ctr {{ text-align: center; }}

  .fig-box {{
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 5px 7px;
    background: #ffffff;
    margin: 5px 0 7px 0;
    text-align: center;
  }}
  .fig-box img {{
    width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
    object-fit: contain;
  }}
  .fig-cap {{
    font-size: 7.8pt;
    color: #475569;
    margin-top: 4px;
    text-align: left;
    line-height: 1.26;
  }}

  .eq-box {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 5px;
    padding: 6px 10px;
    margin: 5px 0 6px 0;
    font-family: "Cambria Math", "Times New Roman", serif;
    font-size: 9.4pt;
    text-align: center;
    color: #0f172a;
  }}
  pre {{
    background: #0f172a;
    color: #e2e8f0;
    padding: 7px 10px;
    border-radius: 5px;
    font-family: "Consolas", "Courier New", monospace;
    font-size: 7.7pt;
    line-height: 1.32;
    margin: 5px 0 6px 0;
    overflow: hidden;
  }}
  code {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 7.8pt;
    background: #f1f5f9;
    padding: 0.5px 3px;
    border-radius: 3px;
    color: #0f172a;
  }}

  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }}

  .page-footer {{
    margin-top: 8px;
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
  <div class="kicker">Proyecto CIAICO &bull; L&iacute;nea 2: Hardware-in-the-Loop (HIL) &amp; Propuesta TFM</div>
  <h1>Emulador HIL en Tiempo Real de AFE + Tejido sobre Red Pitaya Zynq-7020</h1>
  <p class="sub">Fundamentos te&oacute;ricos y validaci&oacute;n de Fase 1 (Operador Delta a 125 MSPS frente a LTspice 26.2) + Valoraci&oacute;n SystemVerilog RTL vs Vitis HLS para TFM</p>
</div>

<div class="meta-bar">
  <span><b>Plataforma HIL (RP#2):</b> STEMlab 125-14 Low Noise (Gen 1, Zynq-7020)</span>
  <span><b>Instrumento DUT (RP#1):</b> Red Pitaya Gen 2 (Zynq-7020)</span>
  <span><b>Fecha:</b> {today_str}</span>
</div>

<div class="kpi-grid">
  <div class="kpi">
    <div class="lbl">Precisi&oacute;n Punto Fijo</div>
    <div class="val">&le; 0.005% / 0.002&deg;</div>
    <div class="desc">FPGA Delta 40b + ADC/DAC 14b vs Tustin float64 (1 kHz&ndash;1 MHz)</div>
  </div>
  <div class="kpi blue">
    <div class="lbl">Fidelidad vs LTspice</div>
    <div class="val">&minus;0.14% / &minus;0.17&deg;</div>
    <div class="desc">Coincidencia a 1 MHz con SPICE real (&lt; 0.7&deg; en toda la banda)</div>
  </div>
  <div class="kpi purple">
    <div class="lbl">Recursos Zynq-7020</div>
    <div class="val">7 DSP48E1 (3.2%)</div>
    <div class="desc">AFE_ver06 + Fricke/Cole; solo 16 DSPs (7.3%) para DRT bimodal</div>
  </div>
  <div class="kpi amber">
    <div class="lbl">Latencia Com&uacute;n HIL</div>
    <div class="val">0.000&deg; error</div>
    <div class="desc">Cancelaci&oacute;n exacta con pipeline sim&eacute;trico (sin sincronizar reloj)</div>
  </div>
</div>

<h2>1. Arquitectura Global HIL y Especificaciones de Red Pitaya Gen 1 Low Noise</h2>
<p>
  La <b>L&iacute;nea 2</b> sustituye f&iacute;sicamente el conjunto anal&oacute;gico <code>AFE_ver06 + 4 Electrodos + Tejido de at&uacute;n congelado</code> por una segunda Red Pitaya (<b>RP#2: STEMlab 125-14 Low Noise Gen 1, Zynq-7020</b>) ejecutando en tiempo real a <b>125 MSPS</b> la din&aacute;mica discreta del circuito. Esto permite validar de extremo a extremo RP#1 (bitstream FPGA, <i>autoshunt</i>, calibraci&oacute;n y app Python) con convertidores reales de 14 bits, sin depender de muestras perecederas ni esperar a la PCB, y generando datasets reales para <i>Edge AI</i>.
</p>

<div class="fig-box avoid-break" style="padding: 5px 8px;">
  {SVG_HIL_ARCH}
  <div class="fig-cap"><b>Figura 0.</b> Arquitectura f&iacute;sica y l&oacute;gica del banco HIL: 4 enlaces coaxiales anal&oacute;gicos (<code>DAC1/2 &harr; ADC1/2</code>), bus digital <code>E1</code> de 4 bits para conmutaci&oacute;n del <i>autoshunt</i> en vivo (&lt; 16 ns) y configuraci&oacute;n de escenarios virtuales por <code>AXI4-Lite</code> desde el ARM de RP#2.</div>
</div>

<div class="two-col avoid-break">
  <div class="callout green" style="margin:0;">
    <b>Consideraciones hardware de RP#2 (Gen 1 Low Noise):</b>
    <ul style="margin-bottom:0; font-size:8.1pt;">
      <li><b>Misma Zynq-7020:</b> 220 <code>DSP48E1</code>, 53.2k LUTs, 140 BRAMs y LDOs anal&oacute;gicos de ultrabajo ruido ideales para emulaci&oacute;n limpia.</li>
      <li><b>Jumpers <code>IN1/IN2</code>:</b> fijar f&iacute;sicamente en modo <b>LV (&plusmn;1 V)</b>.</li>
      <li><b>Coaxiales (&le;30 cm) sin carga de 50 &Omega;:</b> entrada 1 M&Omega; recibe &plusmn;1 V &iacute;ntegro (&lambda;&approx;200 m @ 1 MHz, sin reflexiones).</li>
      <li><b>Aislamiento de masas:</b> fuentes aisladas para evitar lazos de 50 Hz; <i>wrapper</i> Vivado base Gen 1 con n&uacute;cleo HIL 100% portable.</li>
    </ul>
  </div>
  <div>
    <h3 style="margin-top:0;">Hoja de ruta del proyecto HIL (Fases 1 a 4)</h3>
    <table class="compact" style="margin:0;">
      <thead><tr><th style="white-space:nowrap;">Fase</th><th>Objetivo y entregable principal</th><th>Estado</th></tr></thead>
      <tbody>
        <tr><td style="white-space:nowrap;"><b>Fase 1</b></td><td>Modelo LTI cascada, Tustin, Operador Delta punto fijo (40b/18b/14b) y validaci&oacute;n vs LTspice 26.2 + DRT.</td><td><b>Hecha</b></td></tr>
        <tr><td style="white-space:nowrap;"><b>Fase 2</b></td><td>N&uacute;cleo <code>hil_afe_core</code> (RTL o Vitis HLS) + AXI-Lite + PRNG ruido + co-simulaci&oacute;n con RTL de RP#1.</td><td>TFM</td></tr>
        <tr><td style="white-space:nowrap;"><b>Fase 3</b></td><td>Bitstream Gen 1 Low Noise (Zynq-7020) + servidor ARM (Python/C++) que carga coeficientes en &lt; 1 ms.</td><td>TFM</td></tr>
        <tr><td style="white-space:nowrap;"><b>Fase 4</b></td><td>Banco cerrado RP#1 &harr; RP#2 con <code>AI-Impedance-Spectroscopy</code>, autoshunt en vivo y datasets Edge AI.</td><td>TFM</td></tr>
      </tbody>
    </table>
  </div>
</div>

<!-- ==================== PÁGINA 2 ==================== -->
<div class="page-break"></div>

<h2 class="top">2. Fundamentos Te&oacute;ricos Subyacentes de la Fase 1</h2>

<h3>2.1. Por qu&eacute; RK4 expl&iacute;cito con sub-stepping no es viable en FPGA a 125 MHz</h3>
<p>
  En la simulaci&oacute;n RNM en Questa (<code>bioz_block_portable_to_fpga_ina_v4.sv</code>) se emple&oacute; Runge-Kutta de 4.&ordm; orden expl&iacute;cito con 6 sub-pasos (<code>DT_SUB = 1.33 ns</code>) en <code>float64</code>. Ese enfoque no es sintetizable a 125 MHz (<i>T<sub>s</sub></i> = 8 ns) por dos razones: (1) <b>dependencia de datos en lazo cerrado</b> (<i>loop-carried dependency</i>: 24 etapas encadenadas impiden <i>pipelining</i> con <code>II=1</code>), y (2) <b>rigidez num&eacute;rica (<i>stiffness</i>)</b> al coexistir polos lentos del tejido (~kHz) con polos r&aacute;pidos del AFE (21&ndash;60 MHz), donde los m&eacute;todos expl&iacute;citos son solo condicionalmente estables.
</p>

<h3>2.2. Modelo LTI en Cascada F&iacute;sica frente a Fracciones Simples en Paralelo</h3>
<p>
  Para unos par&aacute;metros fijos de tejido, contactos y rango shunt, el conjunto <code>AFE_ver06 + Electrodos + Tejido</code> es un sistema <b>LTI</b> cuya din&aacute;mica biol&oacute;gica Fricke/Cole (<i>Z<sub>DUT</sub>(s) = R<sub>ext</sub> || (R<sub>int</sub> + 1/(sC<sub>mem</sub>))</i> dentro del lazo serie <i>R<sub>ser</sub> = R<sub>F+</sub> + R<sub>F&minus;</sub> + 50 &Omega;</i>) es de 1.&ordm; orden exacto en ambos canales:
</p>

<div class="eq-box">
  V<sub>DUT</sub>(s) / V<sub>diff</sub>(s) = d<sub>0,V</sub> + g<sub>1,V</sub> / (1 + s/p<sub>loop</sub>) &nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;
  &minus;R<sub>sh,eff</sub>&middot;I<sub>DUT</sub>(s) / V<sub>diff</sub>(s) = d<sub>0,I</sub> + g<sub>1,I</sub> / (1 + s/p<sub>loop</sub>)
</div>

<div class="callout amber avoid-break">
  <b>Regla de oro DSP verificada en Fase 1 (por qu&eacute; Cascada F&iacute;sica y no Paralelo puro):</b> si se expande todo <i>H<sub>V</sub>(s)</i> en fracciones simples paralelas, dos polos de alta frecuencia cercanos (<code>Sense_Cs</code> a 7.75 MHz y <code>AD8421_RC</code> a 7.25 MHz) producen <b>explosi&oacute;n de residuos con signos opuestos</b> (<i>g<sub>2</sub> = +26.41</i>, <i>g<sub>3</sub> = &minus;29.06</i>), saturando coeficientes y amplificando ruido por cancelaci&oacute;n. Manteniendo la <b>cascada f&iacute;sica natural</b> (<code>RC_in &rarr; Tejido &rarr; Polo HF 1 &rarr; Polo HF 2</code>), todas las ganancias quedan en <b>[&minus;0.56, +1.00]</b>, el riesgo de <i>overflow</i> es nulo y ambos canales conservan id&eacute;ntica latencia (4 etapas por canal).
</div>

<h3>2.3. Transformaci&oacute;n Bilineal (Tustin) y la Soluci&oacute;n del Operador Delta (&delta;) en Punto Fijo</h3>
<p>
  Aplicando la transformaci&oacute;n bilineal <i>s = (2/T<sub>s</sub>)&middot;(1&minus;z<sup>&minus;1</sup>)/(1+z<sup>&minus;1</sup>)</i> a cada celda unitaria <i>M(s) = 1/(1 + s/p)</i> se garantiza <b>estabilidad incondicional</b> para todo <i>p &gt; 0</i> con un <i>frequency warping</i> m&aacute;ximo de solo <b>0.021%</b> a 1 MHz (<i>f/f<sub>s</sub> = 0.008</i>). Sin embargo, para polos lentos a 125 MHz (p. ej. 1 kHz), <i>a = 1 &minus; &alpha; = 0.9999497</i> colapsa al cuantizar en <code>Q1.15</code> directo. Reescribiendo exactamente la misma ecuaci&oacute;n Tustin en <b>Operador Delta</b>:
</p>

<div class="eq-box">
  &alpha; = (2 p T<sub>s</sub>) / (2 + p T<sub>s</sub>) &approx; m<sub>&alpha;</sub> &middot; 2<sup>&minus;shift</sup> &nbsp;&nbsp;|&nbsp;&nbsp;
  u<sub>avg</sub>[n] = (u[n] + u[n&minus;1]) / 2<br/>
  x[n] = x[n&minus;1] + ((m<sub>&alpha;</sub> &middot; (u<sub>avg</sub>[n] &minus; x[n&minus;1])) &gt;&gt; shift)
</div>

<div class="fig-box avoid-break" style="padding: 5px 8px;">
  {SVG_DSP48_DELTA}
  <div class="fig-cap"><b>Esquema hardware DSP48E1.</b> Cada celda Tustin en Operador Delta utiliza el <i>pre-adder</i> (<code>D&minus;A</code>), el multiplicador <code>25&times;18</code> (<code>m_&alpha;</code>) y el acumulador de 48 bits (estado <code>Q2.38</code>, resoluci&oacute;n 3.6&times;10<sup>&minus;12</sup> V) de un &uacute;nico <code>DSP48E1</code> en 1 ciclo a 125 MHz.</div>
</div>

<h3>2.4. Coeficientes exactos de la cascada f&iacute;sica (<code>shunt = 1 k&Omega;</code>, 7 celdas = 3.2% Zynq-7020)</h3>
<table class="compact">
  <thead>
    <tr>
      <th>Bloque</th><th>Etapa</th><th class="num">Polo f<sub>p</sub></th><th class="num">d<sub>0</sub></th><th class="num">g<sub>1</sub></th><th class="num">&alpha; (Tustin)</th><th class="num">Codificaci&oacute;n DSP48 (18b)</th><th class="num">Error &alpha;</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><b>Com&uacute;n</b></td><td><code>RC_in</code> (filtro coaxial entrada)</td><td class="num">10.62 MHz</td><td class="num">0.0000</td><td class="num">+1.0000</td><td class="num">4.2139e&minus;1</td><td class="num"><code>110464 &gt;&gt; 18</code></td><td class="num">+0.0003%</td></tr>
    <tr><td><b>Canal V</b></td><td><code>Tejido_V</code> (lazo Force + Cole)</td><td class="num">196.83 kHz</td><td class="num">+0.5540</td><td class="num">+0.3510</td><td class="num">9.8452e&minus;3</td><td class="num"><code>82588 &gt;&gt; 23</code></td><td class="num">+0.0001%</td></tr>
    <tr><td><b>Canal V</b></td><td><code>Sense_Cs</code> (C<sub>OFF,U8</sub> + C<sub>in,INA</sub>)</td><td class="num">7.75 MHz</td><td class="num">0.0000</td><td class="num">+1.0000</td><td class="num">3.2615e&minus;1</td><td class="num"><code>85499 &gt;&gt; 18</code></td><td class="num">&minus;0.0003%</td></tr>
    <tr><td><b>Canal V</b></td><td><code>AD8421_RC</code> (INA + R14/C29)</td><td class="num">7.25 MHz</td><td class="num">0.0000</td><td class="num">+1.0000</td><td class="num">3.0824e&minus;1</td><td class="num"><code>80804 &gt;&gt; 18</code></td><td class="num">+0.0002%</td></tr>
    <tr><td><b>Canal I</b></td><td><code>Tejido_I</code> (corriente &times; &minus;R<sub>sh</sub>)</td><td class="num">196.83 kHz</td><td class="num">&minus;0.4279</td><td class="num">+0.3368</td><td class="num">9.8452e&minus;3</td><td class="num"><code>82588 &gt;&gt; 23</code></td><td class="num">+0.0001%</td></tr>
    <tr><td><b>Canal I</b></td><td><code>TZ_Autoshunt</code> (93.5 pF &middot; R<sub>sh</sub>)</td><td class="num">1.69 MHz</td><td class="num">0.0000</td><td class="num">+1.0000</td><td class="num">8.1465e&minus;2</td><td class="num"><code>85423 &gt;&gt; 20</code></td><td class="num">+0.0004%</td></tr>
    <tr><td><b>Canal I</b></td><td><code>AD844_RC</code> (buffer + R13/C28)</td><td class="num">15.70 MHz</td><td class="num">0.0000</td><td class="num">+1.0000</td><td class="num">5.6587e&minus;1</td><td class="num"><code>74169 &gt;&gt; 17</code></td><td class="num">&minus;0.0005%</td></tr>
  </tbody>
</table>

<!-- ==================== PÁGINA 3 ==================== -->
<div class="page-break"></div>

<h2 class="top">3. Validaci&oacute;n Cuantitativa de Fase 1 frente a LTspice 26.2 (SPICE Real)</h2>

<div class="fig-box avoid-break">
  <img src="{img_b64('fig1_validacion_hil_vs_ltspice.png')}" style="max-height: 300px;" alt="Validación HIL vs LTspice"/>
  <div class="fig-cap"><b>Figura 1.</b> Diagrama de Bode y diagrama de Nyquist comparando la simulaci&oacute;n SPICE real de <code>AFE_ver06</code> en <b>LTspice 26.2</b> (negro), la discretizaci&oacute;n Tustin en <code>float64</code> a 125 MSPS (naranja) y el simulador <i>bit-accurate</i> en punto fijo de FPGA (Operador Delta 40b + coefs 18b + ADC/DAC 14b, azul). Las tres curvas quedan pr&aacute;cticamente superpuestas en toda la banda 1 kHz&ndash;1 MHz.</div>
</div>

<h3>Tabla num&eacute;rica completa de validaci&oacute;n (1 kHz &ndash; 1 MHz, <code>tabla_fase1_hil_vs_ltspice.csv</code>)</h3>
<table class="compact">
  <thead>
    <tr>
      <th class="num">Frecuencia</th>
      <th class="num">LTspice |Z|</th>
      <th class="num">LTspice &ang;Z</th>
      <th class="num">FPGA HIL |Z|</th>
      <th class="num">FPGA HIL &ang;Z</th>
      <th class="num">FPGA vs Tustin |Z|</th>
      <th class="num">FPGA vs Tustin &ang;</th>
      <th class="num">FPGA vs LTspice |Z|</th>
      <th class="num">FPGA vs LTspice &ang;</th>
    </tr>
  </thead>
  <tbody>
    {p1_rows}
  </tbody>
</table>

<div class="callout green avoid-break">
  <b>Conclusi&oacute;n de precisi&oacute;n de Fase 1:</b> (1) la implementaci&oacute;n entera en punto fijo (Operador Delta 40b + 18b + ADC/DAC de 14 bits) reproduce el modelo Tustin en doble precisi&oacute;n <code>float64</code> con un error m&aacute;ximo de apenas <b>&plusmn;0.005% en m&oacute;dulo y &plusmn;0.002&deg; en fase</b>; y (2) frente a la simulaci&oacute;n SPICE completa con macromodelos reales en LTspice 26.2, la fase coincide mejor que <b>0.7&deg;</b> en toda la banda y alcanza <b>&minus;0.14% y &minus;0.17&deg; a 1 MHz</b>.
</div>

<!-- ==================== PÁGINA 4 ==================== -->
<div class="page-break"></div>

<h2 class="top">4. Verificaci&oacute;n Num&eacute;rica: Punto Fijo, Autoshunt en Vivo y Latencia Com&uacute;n</h2>

<h3>4.1. Por qu&eacute; el Operador Delta es imprescindible para polos lentos a 125 MSPS</h3>
<div class="fig-box avoid-break">
  <img src="{img_b64('fig2_trampa_punto_fijo_vs_delta.png')}" style="max-height: 290px;" alt="Trampa punto fijo vs Operador Delta"/>
  <div class="fig-cap"><b>Figura 2.</b> Izquierda: error relativo en la frecuencia del polo <i>f<sub>p</sub></i> (100 Hz&ndash;1 MHz muestreados a 125 MHz). Un filtro IIR en forma directa <code>Q1.15</code> alcanza <b>5.79%</b> de error a 1 kHz y colapsa (<b>100%</b>) por debajo de 500 Hz al redondear <i>a = 1&minus;&alpha; &rarr; 1</i>. Con el <b>Operador Delta de 18 bits</b>, el error permanece plano en torno a <b>10<sup>&minus;4</sup>%</b> en las 4 d&eacute;cadas. Derecha: desplazamiento binario <code>shift_k</code> &oacute;ptimo (17 a 34 bits) que mantiene la mantisa <code>m_&alpha;</code> siempre normalizada a fondo de escala.</div>
</div>

<h3>4.2. Conmutaci&oacute;n din&aacute;mica del <i>autoshunt</i> v&iacute;a E1 y cancelaci&oacute;n exacta de latencia</h3>
<div class="fig-box avoid-break">
  <img src="{img_b64('fig3_conmutacion_autoshunt_y_latencia.png')}" style="max-height: 280px;" alt="Conmutacion autoshunt y latencia"/>
  <div class="fig-cap"><b>Figura 3.</b> Izquierda: respuesta temporal en <code>DAC2_RP2</code> (14 bits) a 50 kHz cuando RP#1 conmuta las l&iacute;neas digitales de <code>E1</code> de shunt 500 &Omega; a 1 k&Omega; en <i>t = 60 &mu;s</i> (transici&oacute;n limpia en ~40 ns). Derecha: demostraci&oacute;n del principio de cancelaci&oacute;n de latencia HIL &mdash; una latencia com&uacute;n <i>&Delta;t<sub>HIL</sub> = 160 ns</i> (20 ciclos) produce <b>0.00&deg;</b> de error en <i>&ang;Z = &ang;V &minus; &ang;I</i>, mientras un desalineo accidental de 1 solo ciclo (8 ns) entre <code>DAC1</code> y <code>DAC2</code> introduce <b>+2.88&deg; a 1 MHz</b>.</div>
</div>

<div class="callout avoid-break">
  <b>Asincron&iacute;a de relojes RP#1 &harr; RP#2:</b> al ser la interfaz entre ambas Red Pitaya anal&oacute;gica continua (DAC &rarr; coaxial &rarr; ADC) con sobremuestreo de <b>125&times;</b> a 1 MHz, <b>no hace falta sincronizar los cristales de 125 MHz</b> entre RP#1 y RP#2 (una deriva de &plusmn;50 ppm desplaza el emulador solo 0.005%, imperceptible).
</div>

<!-- ==================== PÁGINA 5 ==================== -->
<div class="page-break"></div>

<h2 class="top">5. Puente Directo a la Tesis DRT y Valoraci&oacute;n RTL vs Vitis HLS para TFM</h2>

<h3>5.1. Emulaci&oacute;n en tiempo real de un espectro DRT bimodal de 16 polos</h3>
<div class="fig-box avoid-break">
  <img src="{img_b64('fig4_extension_drt_hil.png')}" style="max-height: 250px;" alt="Extension DRT 16 polos"/>
  <div class="fig-cap"><b>Figura 4.</b> Un modelo de Distribuci&oacute;n de Tiempos de Relajaci&oacute;n (DRT, <i>Z<sub>DRT</sub>(&omega;) = R<sub>&infin;</sub> + &Sigma; w<sub>m</sub>/(1+j&omega;&tau;<sub>m</sub>)</i>) es literalmente una suma en paralelo de celdas de 1.&ordm; orden en Operador Delta. En la figura, un espectro bimodal biol&oacute;gico (dispersi&oacute;n &alpha; ~320 Hz + &beta; ~40 kHz) con 16 polos se emula a 125 MSPS con error m&aacute;ximo de <b>0.0022% en |Z| y 0.0029&deg; en fase</b> empleando solo <b>16 DSP48E1 (7.3% de la Zynq-7020)</b>.</div>
</div>

<h3>5.2. Contrato de interfaz com&uacute;n del n&uacute;cleo <code>hil_afe_core</code></h3>
<p>
  Sea cual sea el flujo elegido para el TFM (RTL o Vitis HLS), el n&uacute;cleo emulador mantiene exactamente la misma interfaz hacia el <i>wrapper</i> de Red Pitaya Gen 1: reloj <code>clk_125m</code>, entradas <code>adc1_i[13:0]</code> / <code>adc2_i[13:0]</code>, salidas sim&eacute;tricas <code>dac1_o[13:0]</code> / <code>dac2_o[13:0]</code>, selector de <i>autoshunt</i> sincronizado <code>e1_shunt_i[3:0]</code> (16 bancos de coeficientes) y puerto <code>AXI4-Lite</code> para recarga desde el ARM en &lt; 1 ms.
</p>

<h3>5.3. Comparativa t&eacute;cnica: SystemVerilog RTL vs Vitis HLS (C++) vs Enfoque H&iacute;brido</h3>
<table class="compact">
  <thead>
    <tr>
      <th style="width:18%;">Criterio</th>
      <th style="width:28%;">Opci&oacute;n A: SystemVerilog RTL</th>
      <th style="width:28%;">Opci&oacute;n B: Vitis HLS (C++ / <code>ap_fixed</code>)</th>
      <th style="width:26%;">Opci&oacute;n C: H&iacute;brida</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>Timing 125 MHz (<code>II = 1</code>, 8 ns)</b></td>
      <td><b>Determin&iacute;stico.</b> Control directo del <code>DSP48E1</code> (pre-adder + mult + acum 48b) en 1 ciclo exacto.</td>
      <td><b>Riesgo clave:</b> dependencia de realimentaci&oacute;n IIR puede caer a <code>II=2..3</code>; exige 62.5 MHz o <i>Look-Ahead</i>.</td>
      <td><b>&Oacute;ptima:</b> <code>delta_cell.sv</code> (~40 l&iacute;neas) asegura <code>II=1</code> y periferia/DRT va en HLS.</td>
    </tr>
    <tr>
      <td><b>Simetr&iacute;a de latencia V/I</b></td>
      <td><b>Trivial</b> por construcci&oacute;n y comprobable ciclo a ciclo.</td>
      <td>Exige igualar registros de salida tras inspeccionar informe de latencia HLS.</td>
      <td><b>Garantizada</b> en el ensamblado superior.</td>
    </tr>
    <tr>
      <td><b><code>AXI4-Lite</code> y bancos shunt</b></td>
      <td>Manual (patr&oacute;n ya resuelto en <code>miopatia_4puntas_gen2</code>).</td>
      <td><b>Autom&aacute;tico:</b> <code>#pragma HLS INTERFACE s_axilite</code> genera mapa y driver C.</td>
      <td>R&aacute;pido combinando bus <code>sys</code> o registros HLS.</td>
    </tr>
    <tr>
      <td><b>Verificaci&oacute;n y co-simulaci&oacute;n</b></td>
      <td>Co-simulaci&oacute;n directa del <b>RTL real de RP#1 contra RTL de RP#2</b> en QuestaSim.</td>
      <td><b>C-Sim instant&aacute;nea</b> frente a Python + C/RTL Co-Sim autom&aacute;tica en Vitis.</td>
      <td>C-Sim r&aacute;pida + co-simulaci&oacute;n RTL cerrada.</td>
    </tr>
    <tr>
      <td><b>Sinergia con TFM/Tesis DRT</b></td>
      <td>Escalable con <code>generate for</code>; alineado con el repositorio FPGA actual.</td>
      <td><b>M&aacute;xima sinergia</b> si el TFM aborda tambi&eacute;n el <b>acelerador inverso DRT en HLS</b>.</td>
      <td>Puente limpio entre RTL actual y l&iacute;nea futura HLS.</td>
    </tr>
    <tr>
      <td><b>Perfil de alumno ideal</b></td>
      <td>Electr&oacute;nica Digital / Dise&ntilde;o FPGA / HDL (Vivado, SystemVerilog).</td>
      <td>Teleco / Inform&aacute;tica / DSP (fuerte en C/C++, menos experiencia RTL).</td>
      <td>Soltura b&aacute;sica en ambos (tutor aporta celda base).</td>
    </tr>
  </tbody>
</table>

<!-- ==================== PÁGINA 6 ==================== -->
<div class="page-break"></div>

<h2 class="top">6. Recursos en Zynq-7020, Soluci&oacute;n HLS (<code>II = 1</code>) y Plan de TFM</h2>

<h3>6.1. Estimaci&oacute;n de recursos en RP#2 (Xilinx XC7Z020: 220 DSP48E1, 53.2k LUTs, 140 BRAMs)</h3>
<table class="compact">
  <thead>
    <tr>
      <th>Configuraci&oacute;n del Emulador HIL</th>
      <th class="ctr">Celdas Delta</th>
      <th class="ctr">DSP48E1 (RTL / HLS)</th>
      <th class="ctr">% DSP Zynq-7020</th>
      <th class="ctr">LUTs estimadas</th>
      <th class="ctr">BRAMs</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><b>AFE_ver06 + Fricke/Cole (cascada Fase 1)</b></td><td class="ctr">7</td><td class="ctr">9&ndash;14 / 12&ndash;20</td><td class="ctr"><b>4% &ndash; 9%</b></td><td class="ctr">1,200 &ndash; 2,800 (~4%)</td><td class="ctr">0 &ndash; 2</td></tr>
    <tr><td><b>AFE_ver06 + DRT bimodal (16 polos)</b></td><td class="ctr">22</td><td class="ctr">25&ndash;34 / 30&ndash;45</td><td class="ctr"><b>11% &ndash; 20%</b></td><td class="ctr">3,000 &ndash; 6,000 (~9%)</td><td class="ctr">2 &ndash; 4</td></tr>
    <tr><td><b>AFE_ver06 + DRT completo (32 polos + PRNG)</b></td><td class="ctr">38</td><td class="ctr">42&ndash;56</td><td class="ctr"><b>19% &ndash; 25%</b></td><td class="ctr">5,000 &ndash; 9,500 (~15%)</td><td class="ctr">2 &ndash; 4</td></tr>
  </tbody>
</table>
<p style="font-size:8.3pt;">
  Sobra m&aacute;s del <b>75% de la FPGA</b> incluso emulando un espectro DRT de 32 polos en tiempo real: el consumo de &aacute;rea no condiciona la elecci&oacute;n entre RTL y HLS.
</p>

<h3>6.2. El punto cr&iacute;tico en Vitis HLS (lazo IIR realimentado) y sus 3 soluciones</h3>
<pre>static ap_fixed&lt;40, 2&gt; x = 0;            // Estado interno Q2.38 (3.6e-12 V LSB)
ap_fixed&lt;40, 2&gt; err = u_avg - x;         // Si (mult + shift + sum) &gt; 8 ns @ 125 MHz,
x = x + ((err * m_alpha) &gt;&gt; shift);      // Vitis HLS reporta II = 2..3 (loop-carried dep.)</pre>
<ol style="font-size:8.4pt;">
  <li><b>Reloj de n&uacute;cleo HLS a 62.5 MHz (<code>II = 1</code>, <i>T<sub>s</sub></i> = 16 ns):</b> la m&aacute;s sencilla y limpia; mantiene un sobremuestreo de <b>62.5&times;</b> a 1 MHz (<i>warping</i> Tustin de solo <b>0.084%</b>) duplicando el margen temporal para cerrar <code>II = 1</code> sin esfuerzo.</li>
  <li><b><i>Scattered Look-Ahead</i> de 1 paso a 125 MHz:</b> reescribir <i>x[n] = a<sup>2</sup>x[n&minus;2] + a&alpha;u<sub>avg</sub>[n&minus;1] + &alpha;u<sub>avg</sub>[n]</i> separa la realimentaci&oacute;n a 2 ciclos, logrando <code>II = 1</code> a 125 MHz completos con 1 DSP extra por celda.</li>
  <li><b>Enfoque h&iacute;brido:</b> describir &uacute;nicamente <code>delta_cell.sv</code> (~40 l&iacute;neas) en RTL y desarrollar la gesti&oacute;n, el generador de ruido y el futuro acelerador inverso DRT en Vitis HLS.</li>
</ol>

<div class="callout green avoid-break">
  <b>Criterio de elecci&oacute;n para el alumno de TFM:</b> si tiene base en <b>Electr&oacute;nica Digital/HDL</b>, elegir <b>SystemVerilog RTL</b> (integraci&oacute;n directa con <code>miopatia_4puntas_gen2</code> y co-simulaci&oacute;n RP#1&harr;RP#2 en Questa). Si tiene perfil <b>C/C++ o DSP</b> (o quiere enlazar con el acelerador inverso DRT en HLS), elegir <b>Vitis HLS a 62.5 MHz / Look-Ahead</b>, obteniendo adem&aacute;s una excelente comparativa de arquitecturas para la memoria.
</div>

<h2>7. Plan de Hitos Propuesto para el TFM (16 Semanas, 12&ndash;18 ECTS)</h2>
<div class="two-col avoid-break">
  <div>
    <table class="compact" style="margin:0;">
      <thead><tr><th style="white-space:nowrap;">Semanas</th><th>Hito y entregable verificable</th></tr></thead>
      <tbody>
        <tr><td style="white-space:nowrap;"><b>Sem. 1&ndash;3</b></td><td><b>Arranque sobre Fase 1:</b> reproducir <code>fase1_modelo_discreto_hil.py</code>; a&ntilde;adir escenarios Yake (<i>k</i>), contactos 50 k&Omega;/1.5 M&Omega; y calibraci&oacute;n <code>R11</code>.</td></tr>
        <tr><td style="white-space:nowrap;"><b>Sem. 4&ndash;8</b></td><td><b>Fase 2 (<code>hil_afe_core</code>):</b> dise&ntilde;o RTL o HLS de la cascada Delta + 16 bancos <i>autoshunt</i> AXI-Lite + PRNG ruido + verificaci&oacute;n bit-accurate vs Python y RP#1.</td></tr>
        <tr><td style="white-space:nowrap;"><b>Sem. 9&ndash;12</b></td><td><b>Fase 3 (RP#2 Gen 1 Low Noise):</b> integraci&oacute;n en <i>wrapper</i> Vivado Gen 1, s&iacute;ntesis con timing cerrado y servidor Python/C++ en ARM (&lt; 1 ms).</td></tr>
        <tr><td style="white-space:nowrap;"><b>Sem. 13&ndash;16</b></td><td><b>Fase 4 (Pruebas cerradas + memoria):</b> campa&ntilde;a RP#1 &harr; RP#2 desde <code>AI-Impedance-Spectroscopy</code>, <i>autoshunt</i> en vivo y demo DRT bimodal de 16 polos.</td></tr>
      </tbody>
    </table>
  </div>
  <div class="callout" style="margin:0;">
    <h3 style="margin-top:0;">Inventario de la carpeta <code>hil_afe_rp2/</code></h3>
    <ul style="font-size:8.1pt; margin-bottom:0;">
      <li><code>fase1_modelo_discreto_hil.py</code>: modelo continuo/discreto, simulador punto fijo DSP48E1 + 14b, prueba Q1.15 vs Delta, <i>autoshunt</i> y DRT 16 polos.</li>
      <li><code>docs/01_fundamentos_teoricos_y_fase1.md</code>: desarrollo te&oacute;rico completo de Fase 1 y arquitectura HIL.</li>
      <li><code>docs/02_valoracion_rtl_vs_hls_tfm.md</code>: documento de decisi&oacute;n RTL vs HLS para TFM.</li>
      <li><code>results/tabla_fase1_hil_vs_ltspice.csv</code> + <code>fig1..fig4.png</code> (300 DPI).</li>
      <li><b>Reproducci&oacute;n:</b> <code>python hil_afe_rp2/fase1_modelo_discreto_hil.py</code></li>
    </ul>
  </div>
</div>

<div class="page-footer">
  <span>Proyecto CIAICO &mdash; L&iacute;nea 2: Emulador HIL en Tiempo Real (RP#2 Gen 1 Low Noise &harr; RP#1 Gen 2)</span>
  <span>Generado el {today_str} &bull; Carpeta: <code>hil_afe_rp2/</code></span>
</div>

</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf-8")
    edge = find_edge()
    cmd = [
        str(edge),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={OUT_PDF}",
        OUT_HTML.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if res.returncode != 0 or not OUT_PDF.exists():
        raise RuntimeError(f"Error generando PDF (rc={res.returncode}): {res.stderr}")
    print(f"PDF unificado generado: {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
