# Línea 2 — Emulador *Hardware-in-the-Loop* (HIL) en Red Pitaya Gen 1 Low Noise (Zynq-7020)
## Fundamentos Teóricos, Arquitectura del Sistema y Validación de Fase 1

---

## 1. Visión Global de la Arquitectura HIL y Plan en 4 Fases

El objetivo de la **Línea 2** es construir un emulador **Hardware-in-the-Loop (HIL)** en tiempo real que sustituya físicamente al conjunto **`AFE_ver06 + Electrodos de 4 puntas + Tejido de atún congelado`** mediante una segunda placa Red Pitaya (**RP#2: STEMlab 125-14 Low Noise, Gen 1, Zynq-7020**), conectada directamente al analizador real bajo prueba (**RP#1: Red Pitaya Gen 2, Zynq-7020**).

```mermaid
flowchart LR
    subgraph RP1["RP#1 — Instrumento Real (Red Pitaya Gen 2, Zynq-7020)"]
        APP["App Python Windows 11<br/>AI-Impedance-Spectroscopy"]
        F1["FPGA1: DDS + Correlador I/Q 125 MSPS<br/>+ Control Autoshunt (ciaico_4p_version*.bin)"]
        APP <-->|"SCPI + SSH"| F1
    end

    subgraph RP2["RP#2 — Emulador HIL (STEMlab 125-14 Low Noise Gen 1, Zynq-7020)"]
        F2["FPGA2 @ 125 MHz (Ts = 8 ns)<br/>Cascada Operador Delta (DSP48E1)<br/>+ Banco Coeficientes Autoshunt (4/16 perfiles)<br/>+ Generador Ruido Blanco PRNG"]
        ARM2["PS ARM Cortex-A9 (Python/C++)<br/>Calcula coeficientes Tustin/Delta<br/>(Fricke/Cole, Yake k, Contactos, DRT)"]
        ARM2 -->|"AXI-Lite (coeficientes)"| F2
    end

    F1 -->|"Coax 1: DAC1 (+Vgen/2)"| F2
    F1 -->|"Coax 2: DAC2 (-Vgen/2)"| F2
    F1 -->|"E1 Digital: DIO0_N..3_N + GND<br/>(selector autoshunt en vivo)"| F2
    F2 -->|"Coax 3: DAC1_RP2 -> ADC1_RP1 (V_tejido)"| F1
    F2 -->|"Coax 4: DAC2_RP2 -> ADC2_RP1 (V_I)"| F1
```

### Consideraciones específicas de hardware al usar **Red Pitaya Gen 1 Low Noise (Zynq-7020)** como RP#2

1. **Misma FPGA Zynq-7020 y mismos convertidores de 125 MSPS / 14 bits:** dispone de `220 DSP48E1`, `140 BRAM` y `53,200 LUTs`, más reguladores LDO de ultrabajo ruido en sus etapas analógicas de ADC/DAC — excelente para no contaminar la emulación HIL con ruido de conmutación.
2. **Jumpers de entrada en RP#2 (Gen 1):** configurar físicamente los jumpers de `IN1` e `IN2` de RP#2 en modo **LV ($\pm 1\text{ V}$)** para aprovechar los 14 bits completos con las salidas $\pm 0.5\text{ V}$ / $\pm 1\text{ V}$ de RP#1.
3. **Interfaz coaxial RP#1 $\leftrightarrow$ RP#2:** cables coaxiales cortos ($\le 30\text{ cm}$, $\lambda \approx 200\text{ m}$ a $1\text{ MHz}$, sin reflexiones) y **sin terminación de $50\ \Omega$** en las entradas ADC ($1\text{ M}\Omega \parallel 10\text{ pF}$), para que la amplitud del DAC ($R_s = 50\ \Omega$) llegue íntegra sin dividirse por 2.
4. **Enlace digital `E1` obligatorio para *autoshunt*:** además de los 4 coaxiales del diagrama [Esquema_HIL_AFE_modular_best_6_v4.drawio](../../docs/diagramas/Esquema_HIL_AFE_modular_best_6_v4.drawio), hay que cablear las **4 líneas digitales `DIO0_N..DIO3_N` + `GND`** del conector `E1` de RP#1 a 4 entradas digitales del conector `E1` de RP#2. Así, cuando RP#1 conmuta de rango shunt durante un barrido, RP#2 cambia instantáneamente de banco de coeficientes en $< 16\text{ ns}$.
5. **Aislamiento de masas:** alimentar ambas Red Pitaya con fuentes aisladas para evitar bucles de masa de $50\text{ Hz}$ entre las mallas coaxiales y `GND` de `E1`.
6. **Diferencia de *wrapper* Vivado Gen 1 vs Gen 2:** el *wrapper* físico superior (`red_pitaya_top`, pinout de ADC/DAC y reloj) de RP#2 debe partir del proyecto base de **Red Pitaya Gen 1**, pero el **núcleo emulador HIL + interfaz AXI-Lite** es **100 % portable** e independiente de la generación de placa.

### Hoja de ruta completa del desarrollo HIL (Fases 1 a 4)

| Fase | Objetivo | Entregables clave | Estado |
|---|---|---|---|
| **Fase 1** | **Modelado continuo, discretización Tustin/Operador Delta, aritmética punto fijo `DSP48E1` y validación frente a LTspice 26.2** | `fase1_modelo_discreto_hil.py`, `tabla_fase1_hil_vs_ltspice.csv`, 4 gráficas y este documento teórico | **Completada** |
| **Fase 2** | **Implementación del núcleo HIL en FPGA (RTL o Vitis HLS) y co-simulación digital RP#1 $\leftrightarrow$ RP#2** | IP `hil_afe_core` con `AXI-Lite` (bancos de *autoshunt* + PRNG ruido) y testbench cerrado contra RTL de `miopatia_4puntas_gen2` | Pendiente (decisión TFM: ver `02_valoracion_rtl_vs_hls_tfm.md`) |
| **Fase 3** | **Integración en bitstream Red Pitaya Gen 1 Low Noise (Zynq-7020) + controlador ARM** | Bitstream `.bit`/`.bin` para RP#2 + servidor Python/C++ en el ARM que recalcula y carga coeficientes por `AXI-Lite` en $< 1\text{ ms}$ | Pendiente |
| **Fase 4** | **Pruebas físicas cerradas RP#1 $\leftrightarrow$ RP#2 y generación de datasets reales para Edge AI** | Validación de barridos, *autoshunt* en vivo, calibración analítica/híbrida y captura de espectros con ADC/DAC reales de 14 bits | Pendiente |

---

## 2. Conceptos Teóricos Subyacentes de la Fase 1

Esta sección desarrolla con rigor los fundamentos matemáticos y de arquitectura DSP en FPGA que justifican cada decisión del modelo discreto de la Fase 1.

### 2.1. Por qué RK4 explícito con *sub-stepping* NO es sintetizable en tiempo real a 125 MHz

En la simulación RNM en Questa ([bioz_block_portable_to_fpga_ina_v4.sv](../../repos/concepto_correlacion_sympony_altas_frecuencias2_dispersiones/src/bioz_block_portable_to_fpga_ina_v4.sv)), el modelo del AFE + tejido se integra mediante **Runge-Kutta de 4.º orden (RK4) explícito** con 6 sub-pasos (`DT_SUB = 1.33 ns`) en aritmética `real` (float64). Trasladar ese esquema literalmente a hardware en RP#2 a $f_s = 125\text{ MHz}$ ($T_s = 8\text{ ns}$) choca con dos barreras fundamentales:

1. **Dependencia de datos en lazo cerrado (*loop-carried dependency*):** para calcular el estado $\mathbf{x}[n+1]$ se necesita el valor completo de $\mathbf{x}[n]$. En un RK4 de 6 sub-pasos hay $6 \times 4 = 24$ evaluaciones encadenadas secuencialmente por cada muestra de $8\text{ ns}$. Como una multiplicación-suma en `DSP48E1` necesita al menos 1–3 ciclos, **no es posible hacer *pipelining* libre dentro del lazo de realimentación** para alcanzar `II = 1` a $125\text{ MHz}$.
2. **Rigidez numérica (*stiffness*) y estabilidad condicional:** los métodos explícitos (Euler, RK4) requieren que $|p_{\max}| \cdot \Delta t_{\text{sub}} \lesssim 2.78$. En nuestro AFE conviven constantes de tiempo separadas por más de **cinco órdenes de magnitud**: desde el tejido en baja frecuencia ($\sim 1\text{ kHz}$–$200\text{ kHz}$) hasta los filtros RC coaxiales ($21.2\text{ MHz}$) y el `AD844` ($60\text{ MHz}$, $\tau = 2.65\text{ ns}$). Si un contacto cae a pocos ohmios con $C_p = 10\text{ pF}$, un integrador explícito se vuelve inestable salvo que se multipliquen aún más los sub-pasos.

### 2.2. Reformulación LTI exacta y por qué la Cascada Física supera a las Fracciones Simples

Para cualquier configuración fijada de tejido, contactos y rango de *autoshunt*, el circuito completo `AFE_ver06 + Electrodos + Tejido` es un sistema **Lineal e Invariante en el Tiempo (LTI)**. Ignorando el polo de bloqueo DC ($C_{24}=C_{25}=10\ \mu\text{F}$ con $100\text{ k}\Omega \Rightarrow f_{\text{hp}} = 0.16\text{ Hz} \ll 1\text{ kHz}$), la red del tejido Fricke/Cole $Z_{\text{DUT}}(s) = R_{\text{ext}} \parallel (R_{\text{int}} + 1/(s C_{\text{mem}}))$ dentro del lazo de excitación $R_{\text{ser}} = R_{F+} + R_{F-} + R_{\text{in,TIA}}$ conduce a dos funciones de transferencia racionales de **1.º orden para la dinámica biológica**:

$$\frac{V_{\text{DUT}}(s)}{V_{\text{diff}}(s)} = d_{0,V} + \frac{g_{1,V}}{1 + s/p_{\text{loop}}}, \qquad \frac{-R_{\text{sh,eff}}\,I_{\text{DUT}}(s)}{V_{\text{diff}}(s)} = d_{0,I} + \frac{g_{1,I}}{1 + s/p_{\text{loop}}}$$

donde $\tau_z = R_{\text{int}} C_{\text{mem}}$, $\tau_{p,t} = (R_{\text{ext}} + R_{\text{int}}) C_{\text{mem}}$, $R_{\text{tot,DC}} = R_{\text{ser}} + R_{\text{ext}}$ y $p_{\text{loop}} = R_{\text{tot,DC}} / (R_{\text{ser}}\tau_{p,t} + R_{\text{ext}}\tau_z)$.

Sobre esta base biológica se encadenan los polos físicos de alta frecuencia del `AFE_ver06`:
- **Entrada común:** filtro RC coaxial de entrada `RC_in` ($f_p \approx 10.62\text{ MHz}$).
- **Canal V (`ADC1` $\rightarrow$ `DAC1_RP2`):** carga capacitiva `Sense_Cs` ($C_{\text{OFF,U8}} + C_{\text{in,AD8421}} = 16\text{ pF}$, $f_p \approx 7.75\text{ MHz}$) + retardo de grupo efectivo del `AD8421` y filtro `R14/C29` (`AD8421_RC`, $f_p \approx 7.25\text{ MHz}$).
- **Canal I (`ADC2` $\rightarrow$ `DAC2_RP2`):** nodo `TZ` con capacidad parásita de los 4 switches `ADG4612` (`TZ_Autoshunt`, $C_{\text{TZ,tot}} \approx 93.5\text{ pF}$, $f_p \approx 1.69\text{ MHz}$ en rango $1\text{ k}\Omega$) + `AD844` y filtro `R13/C28` (`AD844_RC`, $f_p \approx 15.70\text{ MHz}$).

> **Regla de oro de diseño DSP verificada en Fase 1 (Cascada física frente a Paralelo completo):**
> Si se intenta descomponer el producto completo $H_V(s)$ en **fracciones simples en paralelo**, la proximidad entre los dos polos de alta frecuencia `Sense_Cs` ($7.75\text{ MHz}$) y `AD8421_RC` ($7.25\text{ MHz}$) provoca una **explosión de residuos con signos opuestos** ($g_2 = +26.41$ y $g_3 = -29.06$), que exige 5–6 bits enteros adicionales y amplifica el ruido de cuantificación por cancelación sustractiva.
> Al conservar la **cascada física natural** (`Entrada común` $\rightarrow$ `Tejido` $\rightarrow$ `Polo HF 1` $\rightarrow$ `Polo HF 2`), **todas las ganancias internas quedan estrictamente acotadas en $[-0.56, +1.00]$**, el riesgo de *overflow* desaparece por completo y ambos canales tienen exactamente la misma profundidad de etapas (**latencia simétrica**).

### 2.3. Transformación Bilineal (Tustin): estabilidad incondicional y *warping* despreciable

Para discretizar cada celda de 1.º orden $H(s) = \frac{1}{1 + s/p}$ a $T_s = 8\text{ ns}$ ($f_s = 125\text{ MHz}$), la **transformación bilineal (Tustin)** sustituye:

$$s = \frac{2}{T_s}\,\frac{1 - z^{-1}}{1 + z^{-1}}$$

Sus dos propiedades decisivas para este HIL son:
1. **Estabilidad incondicional:** mapea todo el semiplano izquierdo $\operatorname{Re}(s) < 0$ al interior del círculo unidad $|z| < 1$, independientemente de lo rápido que sea un polo (incluso polos de $60\text{ MHz}$ a $f_s = 125\text{ MHz}$ permanecen estrictamente estables).
2. **Distorsión de frecuencia (*frequency warping*) despreciable:** la relación entre frecuencia analógica $\omega_a$ y digital $\omega_d$ es $\omega_a = \frac{2}{T_s}\tan(\frac{\omega_d T_s}{2})$. En el límite superior de nuestra banda EIS ($f = 1\text{ MHz}$, $f/f_s = 0.008$):
   $$\frac{\tan(\pi f / f_s)}{\pi f / f_s} = \frac{\tan(0.025133)}{0.025133} = 1.00021 \quad (\mathbf{0.021\ \%}\text{ de error máximo})$$

### 2.4. El problema numérico en punto fijo a 125 MHz y la solución del **Operador Delta ($\delta$)**

Al aplicar Tustin sobre la celda unitaria $M(s) = \frac{1}{1 + s/p}$ se obtiene:

$$M(z) = \frac{\frac{\alpha}{2}(1 + z^{-1})}{1 - (1 - \alpha) z^{-1}}, \qquad \alpha = \frac{2 p T_s}{2 + p T_s} \in (0, 2)$$

Aquí aparece la **trampa clásica del punto fijo cuando $f_p \ll f_s$** (polos lentos a $125\text{ MHz}$):
- Para un polo de $f_p = 1\text{ kHz}$ a $f_s = 125\text{ MHz}$, $\alpha = 5.026\times 10^{-5}$ y el coeficiente del denominador en forma directa es $a = 1 - \alpha = 0.9999497$.
- En un filtro IIR en **forma directa con aritmética `Q1.15`** (paso $2^{-15} = 3.05\times 10^{-5}$), $a$ se redondea groseramente hacia $1$, desplazando el polo y generando errores del **$5.8\ \%$ a $1\text{ kHz}$** y hasta el **$100\ \%$ (colapso total)** por debajo de $500\text{ Hz}$ (ver Figura 2).

La solución elegante consiste en reescribir la misma ecuación Tustin exactamente en **forma incremental (Operador Delta)**:

$$u_{\text{avg}}[n] = \frac{u[n] + u[n-1]}{2}, \qquad x[n] = x[n-1] + \alpha \cdot \big(u_{\text{avg}}[n] - x[n-1]\big)$$

Representando $\alpha \approx m_\alpha \cdot 2^{-\text{shift}}$ con una **mantisa normalizada de 18 bits con signo** $m_\alpha \in [2^{16}, 2^{17}-1]$ y un desplazamiento binario `shift` calculado por el ARM, y manteniendo el estado $x[n]$ en un **acumulador de 40–48 bits** (`Q2.38`, resolución $3.6\times 10^{-12}\text{ V}$):
1. El error relativo de cuantificación del polo cae por debajo del **$0.0005\ \%$** desde $100\text{ Hz}$ hasta $1\text{ MHz}$ (más de **4 órdenes de magnitud mejor** que `Q1.15` directo).
2. La ganancia DC de la celda es exactamente $1.0$, por lo que $x[n]$ comparte el rango dinámico de $u[n] \in [-1, +1]$ sin saturación interna.
3. **Mapeo 1:1 al bloque `DSP48E1` de la Zynq-7020:** el *pre-adder* interno del `DSP48E1` calcula `D - A` ($u_{\text{avg}} - x[n-1]$), el multiplicador `25×18` aplica `m_alpha`, y el acumulador nativo de 48 bits integra el incremento — **todo en un único ciclo de reloj a $125\text{ MHz}$**!

### 2.5. Latencia de ida y vuelta (*round-trip*) y asincronía de relojes

La cadena `ADC_RP2 → FPGA2 → DAC_RP2` introduce un retardo físico total $\Delta t_{\text{HIL}} \approx 100 – 200\text{ ns}$ (12–25 ciclos de reloj). Como RP#1 calcula la fase diferencial $\theta = \angle V_{\text{ADC1}} - \angle V_{\text{ADC2}}$:

$$\theta_{\text{med}} = (\phi_V - 2\pi f\,\Delta t_V) - (\phi_I - 2\pi f\,\Delta t_I) = (\phi_V - \phi_I) - 2\pi f(\Delta t_V - \Delta t_I)$$

- Si ambos caminos en FPGA2 son **estrictamente simétricos** ($\Delta t_V = \Delta t_I$), la latencia común se **cancela exactamente ($0.000^\circ$ en toda la banda)**.
- Por el contrario, un desalineo accidental de un solo ciclo de reloj ($8\text{ ns}$) introduce un error sistemático de **$2.88^\circ$ a $1\text{ MHz}$** (Figura 3).
- Además, al ser la interfaz entre RP#1 y RP#2 analógica continua y sobremuestreada $125\times$ a $1\text{ MHz}$, **no es necesario sincronizar los relojes de $125\text{ MHz}$** entre ambas Red Pitaya.

---

## 3. Resultados Verificados de la Fase 1 (`fase1_modelo_discreto_hil.py`)

El script [fase1_modelo_discreto_hil.py](../fase1_modelo_discreto_hil.py) implementa la arquitectura completa y la contrasta directamente con los resultados SPICE reales obtenidos en LTspice 26.2 ([tabla_impedancia_reconstruida.csv](../../sim_afe_ltspice/results/tabla_impedancia_reconstruida.csv)).

### 3.1. Tabla de coeficientes de la cascada física (`shunt = 1 kΩ`, 7 celdas `DSP48E1` = 3.2 % de Zynq-7020)

| Bloque | Etapa | Polo $f_p$ | $d_0$ | $g_1$ | $\alpha$ | Codificación `DSP48E1` ($m_\alpha \gg \text{shift}$) | Error $\alpha$ |
|---|---|---:|---:|---:|---:|---:|---:|
| **Común** | `RC_in` | $10.62\text{ MHz}$ | $0.0000$ | $+1.0000$ | $4.2139\times 10^{-1}$ | `110464 >> 18` | $+0.0003\ \%$ |
| **Canal V** | `Tejido_V` | $196.83\text{ kHz}$ | $+0.5540$ | $+0.3510$ | $9.8452\times 10^{-3}$ | `82588 >> 23` | $+0.0001\ \%$ |
| **Canal V** | `Sense_Cs` | $7.75\text{ MHz}$ | $0.0000$ | $+1.0000$ | $3.2615\times 10^{-1}$ | `85499 >> 18` | $-0.0003\ \%$ |
| **Canal V** | `AD8421_RC` | $7.25\text{ MHz}$ | $0.0000$ | $+1.0000$ | $3.0824\times 10^{-1}$ | `80804 >> 18` | $+0.0002\ \%$ |
| **Canal I** | `Tejido_I` | $196.83\text{ kHz}$ | $-0.4279$ | $+0.3368$ | $9.8452\times 10^{-3}$ | `82588 >> 23` | $+0.0001\ \%$ |
| **Canal I** | `TZ_Autoshunt` | $1.69\text{ MHz}$ | $0.0000$ | $+1.0000$ | $8.1465\times 10^{-2}$ | `85423 >> 20` | $+0.0004\ \%$ |
| **Canal I** | `AD844_RC` | $15.70\text{ MHz}$ | $0.0000$ | $+1.0000$ | $5.6587\times 10^{-1}$ | `74169 >> 17` | $-0.0005\ \%$ |

### 3.2. Síntesis cuantitativa de los 4 experimentos de validación

1. **Coincidencia FPGA Punto Fijo (40b + 14b ADC/DAC) vs Tustin `float64` ([fig1_validacion_hil_vs_ltspice.png](../results/fig1_validacion_hil_vs_ltspice.png), [tabla_fase1_hil_vs_ltspice.csv](../results/tabla_fase1_hil_vs_ltspice.csv)):**
   - Error máximo en toda la banda ($1\text{ kHz} – 1\text{ MHz}$): **$\le 0.005\ \%$ en módulo y $\le 0.002^\circ$ en fase**.
   - Frente a la simulación SPICE completa con macromodelos reales en **LTspice 26.2**: coincidencia en fase mejor que **$0.7^\circ$** en toda la banda (**$-0.14\ \%$ y $-0.17^\circ$ a $1\text{ MHz}$!**).
2. **Demostración numérica del Operador Delta ([fig2_trampa_punto_fijo_vs_delta.png](../results/fig2_trampa_punto_fijo_vs_delta.png)):**
   - Para un polo de $1\text{ kHz}$ a $125\text{ MHz}$: `Q1.15` directo produce **$5.79\ \%$** de error (y $100\ \%$ por debajo de $500\text{ Hz}$), frente a **$0.00008\ \%$** con el Operador Delta en 18 bits.
3. **Conmutación en vivo de *autoshunt* y cancelación de latencia ([fig3_conmutacion_autoshunt_y_latencia.png](../results/fig3_conmutacion_autoshunt_y_latencia.png)):**
   - Demostrada la conmutación limpia de banco de coeficientes ($500\ \Omega \rightarrow 1\text{ k}\Omega$ en $\sim 40\text{ ns}$ vía `E1`) y la cancelación exacta de $160\text{ ns}$ de latencia común frente al error de $2.88^\circ/\text{ciclo}$ si se desalinean los dos canales DAC.
4. **Puente directo a la Tesis DRT ([fig4_extension_drt_hil.png](../results/fig4_extension_drt_hil.png)):**
   - Un modelo DRT bimodal ($\alpha \approx 320\text{ Hz} + \beta \approx 40\text{ kHz}$) con **16 polos paralelos** en Operador Delta de 18 bits alcanza un error máximo de **$0.0022\ \%$ en $|Z|$ y $0.0029^\circ$ en fase** entre $100\text{ Hz}$ y $1\text{ MHz}$, ocupando solo **16 de los 220 `DSP48E1` ($7.3\ \%$)** de la Zynq-7020.
