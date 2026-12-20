# Documento de Valoración Técnica para TFM (Línea 2 — HIL en Zynq-7020)
## ¿SystemVerilog RTL o Vitis HLS (C++) para el Núcleo Emulador HIL?

Este documento sirve como guía de decisión para el tutor y el/la estudiante de TFM a la hora de elegir el flujo de implementación del núcleo emulador HIL (`hil_afe_core`) en **Red Pitaya Gen 1 Low Noise (Zynq-7020)** a partir del modelo de Fase 1 validado en [01_fundamentos_teoricos_y_fase1.md](01_fundamentos_teoricos_y_fase1.md).

---

## 1. Contrato de Interfaz Común (Independiente de la Tecnología Elegida)

Independientemente de si el núcleo se diseña en **SystemVerilog RTL** o en **Vitis HLS (C++)**, la frontera con el resto de la Red Pitaya Gen 1 debe quedar congelada con exactamente el mismo contrato de señales:

- **Reloj y datos de muestra:** `clk_125m` ($125\text{ MHz}$, $T_s = 8\text{ ns}$), `adc1_i[13:0]` (`DAC1` de RP#1), `adc2_i[13:0]` (`DAC2` de RP#1), `dac1_o[13:0]` (`V_tejido` hacia `ADC1` de RP#1), `dac2_o[13:0]` (`V_I` hacia `ADC2` de RP#1).
- **Control en tiempo real del *autoshunt*:** `e1_shunt_i[3:0]` (4 pines digitales desde `E1` de RP#1, sincronizados con doble flip-flop en RP#2) que indexan un banco de hasta **16 perfiles de coeficientes** en $< 2$ ciclos de reloj.
- **Configuración desde el ARM (PS):** bus **`AXI4-Lite`** (para escribir desde Python/C++ en el ARM las mantisas `m_alpha`, desplazamientos `shift`, ganancias `d0/g1`, amplitud de ruido PRNG y selector de modo: Fricke/Cole, DRT o calibración `R11`).

---

## 2. Comparativa Detallada: SystemVerilog RTL vs Vitis HLS (C++)

| Criterio | Opción A: **SystemVerilog RTL** | Opción B: **Vitis HLS (C++ / `ap_fixed`)** | Opción C: **Híbrida (Celda Delta RTL + Control/DRT en HLS)** |
|---|---|---|---|
| **Cierre de timing a 125 MHz (`II = 1`, 8 ns)** | **Excelente (determinístico).** Control total sobre el `DSP48E1` (pre-adder `D−A` + mult 25×18 + acumulador 48b) para garantizar `II = 1` sin sorpresas. | **Riesgo principal a vigilar.** En un lazo IIR realimentado (`x = x + alpha*(u-x)`), HLS suele inferir latencia de 2–3 ciclos en la realimentación (`II = 2..3`), obligando a usar *look-ahead* o reloj de $62.5\text{ MHz}$. | **Óptima:** la celda crítica de 1 ciclo (`delta_cell.sv`, ~40 líneas) garantiza `II = 1 @ 125 MHz` y la periferia/extensión DRT vive en HLS. |
| **Simetría exacta de latencia `DAC1` vs `DAC2`** | **Trivial:** se verifica por inspección y testbench ciclo a ciclo ($\Delta t_V = \Delta t_I \Rightarrow 0.000^\circ$). | Requiere imponer restricciones explícitas o añadir registros de igualación a la salida del IP HLS tras comprobar el informe de latencia. | **Garantizada** por construcción en el *top* de la cascada. |
| **Generación de interfaz `AXI4-Lite` + bancos de coeficientes** | Manual (aunque ya tenéis el patrón exacto en `miopatia_4puntas_gen2` / `sys_bus`). | **Automática y rapidísima:** `#pragma HLS INTERFACE s_axilite` genera el mapa de registros y el *driver* C del ARM en segundos. | Rápida si el bloque de registros/gestión está en HLS o reutilizando el bus `sys` de Red Pitaya. |
| **Verificación y depuración** | Testbench en QuestaSim/Vivado XSIM; permite **co-simular directamente el RTL de RP#1 contra el RTL de RP#2** en el mismo banco de pruebas. | **C-Sim instantánea** en segundos comparando contra `fase1_modelo_discreto_hil.py`, seguida de C/RTL Co-Sim automática. | Combina validación rápida en C++ con co-simulación RTL directa contra RP#1. |
| **Escalabilidad hacia DRT (16–32 polos) y sinergia con TFM/Tesis** | Muy limpia usando `generate for (k=0; k<N_POLES; k++)` en SystemVerilog. | **Máxima sinergia académica** si el mismo TFM (o uno paralelo) aborda también el **acelerador inverso DRT en Vitis HLS** (misma herramienta, `ap_fixed`, `AXI-Lite`/`AXI-Stream`). | Excelente puente entre el mundo RTL existente del grupo y la línea futura en Vitis HLS. |
| **Curva de aprendizaje para el alumno** | Ideal para perfil **Ing. Electrónica / Diseño Digital HDL** (con base en Verilog/VHDL y Vivado). | Ideal para perfil **Telecomunicaciones / Informática / Sistemas Embebidos** (fuerte en C/C++ y DSP, menos experiencia en RTL puro). | Requiere soltura básica en ambos entornos (mejor si el tutor aporta `delta_cell.sv` ya hecho). |

---

## 3. Estimación de Recursos en Zynq-7020 (RP#2 Gen 1 Low Noise)

La FPGA `XC7Z020` de la Red Pitaya Gen 1 Low Noise dispone de **220 `DSP48E1`**, **53,200 LUTs** y **140 BRAMs**. El emulador HIL consume una fracción muy reducida de la FPGA en cualquiera de las dos tecnologías:

| Configuración del Emulador HIL | Celdas Delta | `DSP48E1` estimados | % de Zynq-7020 | LUTs estimadas | BRAMs |
|---|---:|---:|---:|---:|---:|
| **AFE_ver06 + Fricke/Cole (cascada 7 etapas, Fase 1)** | 7 | **9 – 14** (RTL) / **12 – 20** (HLS) | **4 % – 9 %** | 1,200 – 2,800 (~3–5 %) | 0 – 2 |
| **AFE_ver06 + DRT bimodal de 16 polos** | 22 | **25 – 34** (RTL) / **30 – 45** (HLS) | **11 % – 20 %** | 3,000 – 6,000 (~6–11 %) | 2 – 4 |
| **AFE_ver06 + DRT de 32 polos + PRNG ruido** | 38 | **42 – 56** | **19 % – 25 %** | 5,000 – 9,500 (~10–18 %) | 2 – 4 |

> **Conclusión de recursos:** sobra más del **75 % de la Zynq-7020** incluso emulando un espectro DRT completo de 32 polos en tiempo real; por tanto, **el consumo de área NO es limitante** para decidir entre RTL y HLS.

---

## 4. El Punto Crítico de Vitis HLS en Lazos IIR (`II = 1` a 125 MHz) y Cómo Resolverlo

Si el estudiante elige **Vitis HLS**, debe conocer desde el principio la trampa del *loop-carried dependency* en filtros recursivos:

```cpp
// En HLS, si la cadena (u_avg - x) * m_alpha >> shift + x tarda 2 ciclos a 125 MHz,
// Vitis HLS reportará II = 2 (62.5 MSPS) en lugar de II = 1 (125 MSPS).
static ap_fixed<40, 2> x = 0;
ap_fixed<40, 2> err = u_avg - x;
x = x + ((err * m_alpha) >> shift);
```

Existen **tres soluciones limpias** (cualquiera de ellas válida y muy vistosa en una memoria de TFM):
1. **Operar el núcleo HLS a $62.5\text{ MHz}$ (`II = 1`, $T_s = 16\text{ ns}$):** a $1\text{ MHz}$ seguimos teniendo un sobremuestreo enorme de **$62.5\times$** (error de *warping* Tustin de apenas **$0.084\ \%$** frente a $0.021\ \%$ a $125\text{ MHz}$!), duplicando el margen de timing de 8 ns a **16 ns** y permitiendo a Vitis HLS cerrar `II = 1` sin esfuerzo con simple decimación/interpolación ×2 en los extremos de ADC/DAC.
2. **Transformación *Scattered Look-Ahead* de 1 paso en HLS:** reescribir $x[n] = a^2 x[n-2] + a\alpha u_{\text{avg}}[n-1] + \alpha u_{\text{avg}}[n]$ rompe la dependencia de 1 ciclo a 2 ciclos, permitiendo cerrar **`II = 1` a $125\text{ MHz}$ completos** a costa de un `DSP48E1` extra por celda.
3. **Celda básica en RTL + integración en Vivado IP Integrator:** implementar únicamente `delta_cell.sv` (~40 líneas instanciando el patrón `DSP48E1`) en RTL y usar HLS para bloques no recursivos (generador de ruido, interfaz AXI o el futuro acelerador inverso DRT).

---

## 5. Recomendación según el Perfil del Alumno y Plan de TFM (12–18 ECTS)

### Recomendación práctica
- **Si el alumno tiene perfil de Electrónica Digital / FPGA (y quiere aprender flujo industrial Vivado/Questa):** elegir **SystemVerilog RTL**. Encaja 100 % con tu repositorio existente (`repos/miopatia_4puntas_gen2`), garantiza `II = 1 @ 125 MHz` desde el primer día y permite co-simular RP#1 y RP#2 en el mismo testbench de Questa.
- **Si el alumno tiene perfil C/C++ / Procesado de Señal (o el TFM va a enlazar directamente con el acelerador inverso DRT en HLS):** elegir **Vitis HLS** aplicando la solución de **$62.5\text{ MHz}$ (`II = 1`)** o ***Look-Ahead* a $125\text{ MHz}$**, lo que además le da una comparativa arquitectónica excelente para la memoria del TFM (latencia, `II`, *warping* y recursos).

### Propuesta de hitos de TFM (16 semanas)

1. **Semanas 1–3 (Arranque sobre Fase 1 ya validada):** estudio del modelo físico `AFE_ver06`, reproducción de `fase1_modelo_discreto_hil.py`, ampliación a escenarios de degradación Yake/deshidratación y contactos asimétricos (50 kΩ / 1.5 MΩ).
2. **Semanas 4–8 (Diseño y verificación del núcleo `hil_afe_core` — Fase 2):** implementación en RTL o Vitis HLS de la cascada Operador Delta + banco de 16 perfiles *autoshunt* vía `AXI-Lite` + generador de ruido PRNG + verificación *bit-accurate* contra Python y contra el RTL de RP#1.
3. **Semanas 9–12 (Integración en Red Pitaya Gen 1 Low Noise — Fase 3):** integración en el *wrapper* Vivado Gen 1 (Zynq-7020), síntesis con cierre de timing, desarrollo del controlador Python/C++ en el ARM de RP#2 (cálculo automático de coeficientes en $< 1\text{ ms}$) y enlace físico `E1` + coaxiales.
4. **Semanas 13–16 (Campaña HIL cerrada RP#1 $\leftrightarrow$ RP#2 y memoria — Fase 4):** validación experimental de barridos $1\text{ kHz} – 1\text{ MHz}$ desde `AI-Impedance-Spectroscopy`, prueba de conmutación *autoshunt* en vivo, evaluación de la calibración analítica/híbrida y (como extra sobresaliente) demostración en vivo de un perfil **DRT bimodal de 16 polos** en tiempo real.
