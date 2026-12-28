# Proyecto CIAICO — Analizador Portátil de Bioimpedancia 4 Puntas (Red Pitaya Gen 2 + AFE Modular + DRT + Edge AI)

Plataforma portátil de **Espectroscopía de Impedancia Eléctrica (EIS)** en configuración **Kelvin de 4 puntas** (`1 kHz – 1 MHz`) basada en **Red Pitaya Gen 2 (Zynq-7020)** y *Analog Front-End* propio (`AFE_ver06` con *autoshunt*), orientada a la clasificación en el borde (*Edge AI*) del estado de tejido de atún congelado:

- **Fase actual (validación metodológica):** ciclos de descongelación–recongelación (`C0`, `C1`, `C2`).
- **Objetivo final reutilizando exactamente el mismo flujo:** detección de síndrome **YAKE** (*burnt tuna*) cambiando únicamente el JSON de *priors* y los datos experimentales de entrada.

---

## 1. Cuadro Maestro de los 3 Procedimientos del Proyecto

Para no mezclar la parte de **investigación biofísica offline**, el **banco de pruebas hardware HIL** y el **equipo final de campo**, el proyecto se articula en **tres procedimientos complementarios**:

| Procedimiento | Qué hace (Dirección matemática) | Dónde corre | Coste / Viabilidad HW | Rol en CIAICO | Estado actual |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Inversión DRT** *(Tesis doctoral / Análisis biofísico)* | Extrae el espectro de relajación desde una medida: $Z(\omega) \to \gamma(\ln\tau)$ (`Lin-KK` + Tikhonov `NNLS` + $\lambda$ `GCV`). | **Offline en PC** *(futuro TFM: acelerador HLS iterativo o red inversa Physics-Informed DRT en `ANN PE`)*. | **Alto en embebido** (matrices densas $\sim 200\times 96$ y optimización iterativa en ARM; rompe la inferencia progresiva). | Entender biofísica ($\alpha$, $\beta_1$, $\beta_2$), depurar medidas 4P y calibrar los JSON de *priors* para *Data Augmentation*. | **Implementado y validado** (`recalibrar_priors_drt_reales.py`, protocolo PDF de tesis listo). |
| **2. Emulador HIL en Tiempo Real** *(Banco de pruebas RP#2 ↔ RP#1)* | Emula en tiempo real `AFE_ver06 + Electrodos + Tejido DRT (16 polos)`: $\gamma(\ln\tau) \to$ señal analógica a **125 MSPS** vía DAC/ADC 14 bits + bus digital `E1` de *autoshunt*. | **Red Pitaya #2** (*STEMlab 125-14 Low Noise Gen 1, Zynq-7020*). | **Muy bajo en FPGA:** banco compartido V+I de 16 celdas en **Operador Delta** + 4 etapas AFE = **20 / 220 `DSP48E1` (9.1 %)**, error $< 0.04\,\%$. | Validar físicamente el equipo final **RP#1** inyectando miles de barridos `C0/C1/C2` o `YAKE` con arcos deprimidos reales sin gastar atún ni cámara frigorífica. | **Fase 1 y 1b completadas** (modelo discreto, compresión 16 polos y tablas `m_alpha`/`shift` listas; pendiente **Fase 2 RTL/HLS**). |
| **3. Clasificación Edge AI en Campo** *(Equipo final RP#1 — línea principal)* | Adquiere barrido 4P (`1 kHz – 1 MHz`) con *autoshunt* y clasifica directamente $(|Z|, \angle Z)$ con **`BiSweep-GRU`** (Softmax o **Ordinal CORAL**) sin calcular el DRT en línea. | **Red Pitaya #1** (*Gen 2, Zynq-7020*, bloque GAP + GRU en **Q8.8 / Q6.10**). | **Mínimo en FPGA:** `BiSweep-GRU` (`8+8` uds = **995 params** Softmax; **962–964 params** en **CORAL** con 1 producto escalar + `K−1` comparadores), `< 1.8 s` total. | **Producto industrial desplegable** para clasificar `C0/C1/C2` hoy y **YAKE (5 niveles `A..C`)** mañana directamente sobre el atún. | **Entrenado y verificado bit-accurate en Q8.8/Q6.10** (Softmax + **CORAL ordinal**, `0` overflows, `.svh`/`.h` listos, plantilla **YAKE 5 niveles** verificada; pendiente calibración compleja en HW real). |

### Cómo se conectan los 3 procedimientos

```mermaid
flowchart LR
    EXP["Medidas Reales\n(HDF 3P hoy / CSVs 4P tesis / YAKE)"] --> P1["Proc. 1: Inversion DRT Offline\nLin-KK + Tikhonov NNLS + GCV\n(PC / Tesis Doctoral)"]
    P1 --> JSON["JSON de Priors DRT\n(C0/C1/C2 o YAKE)"]
    JSON --> GEN["Generador Sintetico DRT -> AFE_ver06\n(3 000 - 50 000 muestras, CPU / GPU)"]
    JSON --> COMP["Compresion a 16 Polos\nOperador Delta 18b (DSP48E1)"]
    GEN --> TRAIN["Entrenamiento BiSweep-GRU + SHAP\n(Local reflujopyside6 o Colab T4)"]
    TRAIN --> Q88["Pesos Cuantizados Q8.8\n(995 params)"]
    COMP --> RP2["Proc. 2: Emulador HIL (RP#2)\nTejido DRT + AFE_ver06 @ 125 MSPS"]
    Q88 --> RP1["Proc. 3: Analizador Edge AI (RP#1)\n4 Puntas + Autoshunt + BiSweep-GRU"]
    RP2 <-->|"Coax DAC/ADC + E1 Autoshunt"| RP1
```

---

## 2. Mapa Completo de Directorios y Ficheros Generados

### Vista general del espacio de trabajo (`Proyecto_CIAICO/`)

| Directorio | Propósito principal | Archivos clave |
| :--- | :--- | :--- |
| **`/` (raíz)** | Contexto técnico persistente y guía maestra | [README.md](README.md) · [AGENTS.md](AGENTS.md) |
| **`docs/`** | Documentación de arquitectura, artículos científicos y esquemáticos de referencia | [resumen_ejecutivo.md](docs/resumen_ejecutivo.md) · [mapa_tecnico.md](docs/mapa_tecnico.md) · [Measurements_elsevier_ver1.pdf](docs/Measurements_elsevier_ver1.pdf) · [bioimpedance-4point-technical-reference.md](docs/bioimpedance-4point-technical-reference.md) · [articulo-modelizacion-rnm-redpitaya.md](docs/articulo-modelizacion-rnm-redpitaya.md) · [AFE_ver06.kicad_sch](docs/diagramas/AFE_ver06.kicad_sch) · [Esquema_HIL_AFE_modular_best_6_v4.drawio](docs/diagramas/Esquema_HIL_AFE_modular_best_6_v4.drawio) |
| **`sim_afe_ltspice/`** | Validación analógica SPICE (LTspice 26.2) de `AFE_ver06` (±9.09 V, `AD845`/`ADA4610-1`, `AD8421`, `AD844` TIA nodo TZ, `ADG4612` autoshunt) | [Informe_Validacion_Analogica_AFE_CIAICO_ver06.pdf](sim_afe_ltspice/Informe_Validacion_Analogica_AFE_CIAICO_ver06.pdf) · [run_afe_validation.py](sim_afe_ltspice/run_afe_validation.py) · [AFE_CIAICO_ver06_testbench.asc](sim_afe_ltspice/AFE_CIAICO_ver06_testbench.asc) · [README.md](sim_afe_ltspice/README.md) |
| **`drt_atun_protocolo/`** | Guía metodológica de campaña experimental y numérica DRT para tesis doctoral (`C0`/`C1`/`C2`) | [Protocolo_Experimental_DRT_Atun_C0_C1_C2_CIAICO.pdf](drt_atun_protocolo/Protocolo_Experimental_DRT_Atun_C0_C1_C2_CIAICO.pdf) · [generate_protocolo_drt_pdf.py](drt_atun_protocolo/generate_protocolo_drt_pdf.py) · [fig_drt_c0_c1_c2_ilustrativa.png](drt_atun_protocolo/results/fig_drt_c0_c1_c2_ilustrativa.png) |
| **`hil_afe_rp2/`** | Emulador HIL Fase 1 (Fricke), valoración RTL vs HLS para TFM, notebooks Colab Enterprise y base experimental HDF | [Guia_HIL_Fase1_y_Valoracion_TFM_RedPitaya.pdf](hil_afe_rp2/Guia_HIL_Fase1_y_Valoracion_TFM_RedPitaya.pdf) · [fase1_modelo_discreto_hil.py](hil_afe_rp2/fase1_modelo_discreto_hil.py) · [01_fundamentos_teoricos_y_fase1.md](hil_afe_rp2/docs/01_fundamentos_teoricos_y_fase1.md) · [02_valoracion_rtl_vs_hls_tfm.md](hil_afe_rp2/docs/02_valoracion_rtl_vs_hls_tfm.md) · [basedatos_ale1140325.hdf](hil_afe_rp2/basedatos_ale1140325.hdf) · [Fase1_HIL_Colab_Enterprise.ipynb](hil_afe_rp2/Fase1_HIL_Colab_Enterprise.ipynb) · [Fase1b_DRT_Sintetico_C0_C1_C2_Colab.ipynb](hil_afe_rp2/Fase1b_DRT_Sintetico_C0_C1_C2_Colab.ipynb) · [Fase1c_Entrenamiento_BiSweep_GRU_SHAP_DRT_Colab.ipynb](hil_afe_rp2/Fase1c_Entrenamiento_BiSweep_GRU_SHAP_DRT_Colab.ipynb) |
| **`hil_afe_rp2/drt_sintetico/`** | **Núcleo DRT + Generación sintética + Recalibración + Entrenamiento `BiSweep-GRU` + SHAP** (100 % agnóstico a la tarea: `C0/C1/C2` y `YAKE`) | Detallado en la tabla siguiente |
| **`repos/`** | Los 4 repositorios Git del proyecto (trabajar siempre en ramas `*_antigravity`) | `miopatia_4puntas_gen2` (Vivado SV) · `AI-Impedance-Spectroscopy` (App PySide6) · `concepto_correlacion_sympony_altas_frecuencias2_dispersiones` (RNM/Symphony) · `CIAICO_2026` (IA/SHAP) |

---

### Detalle de `hil_afe_rp2/drt_sintetico/` (lo generado en esta fase)

| Subruta | Contenido y utilidad |
| :--- | :--- |
| [priors_drt_atun_c0_c1_c2.json](hil_afe_rp2/drt_sintetico/priors_drt_atun_c0_c1_c2.json) | Priors biofísicos limpios 4P (`v0_4p`): Fuoss-Kirkwood Cole-Cole $\beta_1$ + $\beta_2$ (hielo/matriz) + cola $\alpha$. |
| [priors_drt_atun_c0_c1_c2_calibrado_ale.json](hil_afe_rp2/drt_sintetico/priors_drt_atun_c0_c1_c2_calibrado_ale.json) | Priors recalibrados desde [basedatos_ale1140325.hdf](hil_afe_rp2/basedatos_ale1140325.hdf) (`Estado 0→C0, 2→C1, 4→C2`, banda `500 Hz – 100 kHz` tras `Lin-KK`). |
| [priors_drt_atun_yake_5niveles.json](hil_afe_rp2/drt_sintetico/priors_drt_atun_yake_5niveles.json) | **Plantilla YAKE 5 niveles ordinales (`A, B+, B, B-, C`)** lista para recalibración 4P, generación DRT, HIL 16 polos y entrenamiento **CORAL** (`964` params). |
| [generador_drt_sintetico.py](hil_afe_rp2/drt_sintetico/generador_drt_sintetico.py) | Motor generador DRT → `AFE_ver06` (CPU NumPy / GPU PyTorch), compresor exacto a **16 polos HIL** (Foster + Operador Delta 18b) y validador de inversión Tikhonov + GCV. |
| [recalibrar_priors_drt_reales.py](hil_afe_rp2/drt_sintetico/recalibrar_priors_drt_reales.py) | Recalibración automática con filtro `Lin-KK` + `GCV` desde `basedatos_ale*.hdf`, `DATA_ML.h5` o futuros CSVs 4P de tesis/YAKE (`cycle_class` / `yake_grade` / `grade`). |
| [entrenar_bisweep_gru_drt.py](hil_afe_rp2/drt_sintetico/entrenar_bisweep_gru_drt.py) | Entrenamiento PyTorch de **`BiSweep-GRU` (8+8)** con soporte **Softmax (`ce`)** y **Ordinal CORAL (`--loss-mode coral`)**, inversión analítica `AFE_ver06` (`--cal-mode`), métricas ordinales (`MAE`, `Acc±1`, `QWK`), auditoría `R_sp`, explicabilidad (`IG`/`SHAP`) y pesos **Q8.8**. |
| [verificar_cuantizacion_q88_bisweep_gru.py](hil_afe_rp2/drt_sintetico/verificar_cuantizacion_q88_bisweep_gru.py) | **Procedimiento 3.1:** verificador bit-accurate en punto fijo (`Q8.8`, `Q6.10`, `Q4.12` + LUTs `sigmoid`/`tanh` 256/512/1024) para **Softmax y CORAL** (`CLASSIFIER_WEIGHT_Q[16]` + `CORAL_THRESHOLDS_Q[K-1]`), auditoría de overflows y exportador de `.h`, `.svh` y *Golden Test Vectors*. |
| [benchmark_arquitecturas_eis.py](hil_afe_rp2/drt_sintetico/benchmark_arquitecturas_eis.py) | Benchmark controlado de **9 arquitecturas** (`BiSweep-GRU 8+8/16+16`, `BiSweep-LSTM`, `TCN-1D`, `ResConv1D Multi-Escala`, `CNN+BiGRU`, `ResMLP`, `Mini-Transformer 1D` y `RBF-Kernel LS-SVM`) válido para `C0/C1/C2` y `YAKE` con frontera Pareto. |
| [entrenar_resconv1d_litert.py](hil_afe_rp2/drt_sintetico/entrenar_resconv1d_litert.py) · [export_resconv1d_to_litert_tflite.py](hil_afe_rp2/drt_sintetico/export_resconv1d_to_litert_tflite.py) | **`ResConv1D-LiteRT`** (`ReLU` puro + **Softmax / CORAL** + fusión exacta `BatchNorm→Conv1D` + prueba de estrés de ruido `0–5 %` y contactos `R_sp` + exportador C ARM FP32 y conversor `.tflite` nativo XNNPACK). |
| [evaluar_trio_4p.py](hil_afe_rp2/drt_sintetico/evaluar_trio_4p.py) | **Evaluador unificado del Trío Final para datos 4P reales (A2):** lectura CSV 4P / HDF, filtro `Lin-KK` + $R>0$, **Group 5-Fold CV por lomo**, voto por lomo (3 pinchazos) y gráficas comparativas ([self-test verificado](hil_afe_rp2/drt_sintetico/results/evaluacion_trio_4p_selftest/fig_trio_4p_selftest_4p_45lomos.png)). |
| **`hil_afe_rp2/arm_inference_pack/`** | **Pack C99 ARM Cortex-A9 (A1, 0 dependencias):** motores `ResConv1D-LiteRT FP32`, `BiSweep-GRU Q8.8` (`0 LSB` vs Python/RTL) y `RBF-SVM Nyström` (`60 KB`), `bench_trio_arm.c`, `Makefile` y `run_bench_redpitaya.sh` ([README_ARM_PACK.md](hil_afe_rp2/arm_inference_pack/README_ARM_PACK.md)). |
| [plot_espectros_sinteticos.py](hil_afe_rp2/drt_sintetico/plot_espectros_sinteticos.py) | Generador de figuras comparativas 2×2 (Bode módulo, Bode fase puro vs `AFE_ver06`, Nyquist y DRT). |
| [build_colab_drt_notebook.py](hil_afe_rp2/drt_sintetico/build_colab_drt_notebook.py) · [build_colab_train_notebook.py](hil_afe_rp2/drt_sintetico/build_colab_train_notebook.py) | Constructores de los notebooks autocontenidos `Fase1b` y `Fase1c` para Colab Enterprise. |
| **`results/v0_4p/`** | Dataset 3 000 muestras (`7.50 MB`): [dataset_drt_c0_c1_c2_3000m_100f.npz](hil_afe_rp2/drt_sintetico/results/v0_4p/dataset_drt_c0_c1_c2_3000m_100f.npz) · Coeficientes HIL 16 polos: [hil_16poles_coeffs_c0_c1_c2.json](hil_afe_rp2/drt_sintetico/results/v0_4p/hil_16poles_coeffs_c0_c1_c2.json) · [fig_espectros_sinteticos_v0_4p.png](hil_afe_rp2/drt_sintetico/results/v0_4p/fig_espectros_sinteticos_v0_4p.png) · [fig_drt_sintetico_c0_c1_c2_validacion_hil_y_gcv.png](hil_afe_rp2/drt_sintetico/results/v0_4p/fig_drt_sintetico_c0_c1_c2_validacion_hil_y_gcv.png) |
| **`results/calibrado_ale/`** | Dataset 3 000 muestras (`7.65 MB`): [dataset_drt_c0_c1_c2_3000m_100f.npz](hil_afe_rp2/drt_sintetico/results/calibrado_ale/dataset_drt_c0_c1_c2_3000m_100f.npz) · Coeficientes HIL 16 polos: [hil_16poles_coeffs_c0_c1_c2.json](hil_afe_rp2/drt_sintetico/results/calibrado_ale/hil_16poles_coeffs_c0_c1_c2.json) · [fig_espectros_sinteticos_calibrado_ale.png](hil_afe_rp2/drt_sintetico/results/calibrado_ale/fig_espectros_sinteticos_calibrado_ale.png) |
| **`results/train_v0_4p/`** | Modelo entrenado `v0_4p`: [bisweep_gru_best.pt](hil_afe_rp2/drt_sintetico/results/train_v0_4p/bisweep_gru_best.pt) · Pesos FPGA: [bisweep_gru_weights_q88.npz](hil_afe_rp2/drt_sintetico/results/train_v0_4p/bisweep_gru_weights_q88.npz) · [resumen_entrenamiento_bisweep_gru.json](hil_afe_rp2/drt_sintetico/results/train_v0_4p/resumen_entrenamiento_bisweep_gru.json) · [fig_bisweep_gru_resultados_y_shap.png](hil_afe_rp2/drt_sintetico/results/train_v0_4p/fig_bisweep_gru_resultados_y_shap.png) |
| **`results/train_calibrado_ale/`** | Modelo entrenado `calibrado_ale` (Softmax): [bisweep_gru_best.pt](hil_afe_rp2/drt_sintetico/results/train_calibrado_ale/bisweep_gru_best.pt) · Pesos FPGA: [bisweep_gru_weights_q88.npz](hil_afe_rp2/drt_sintetico/results/train_calibrado_ale/bisweep_gru_weights_q88.npz) · [resumen_entrenamiento_bisweep_gru.json](hil_afe_rp2/drt_sintetico/results/train_calibrado_ale/resumen_entrenamiento_bisweep_gru.json) · [fig_bisweep_gru_resultados_y_shap.png](hil_afe_rp2/drt_sintetico/results/train_calibrado_ale/fig_bisweep_gru_resultados_y_shap.png) |
| **`results/train_v0_4p_coral/`** · **`results/train_calibrado_ale_coral/`** | Modelos entrenados en modo **Ordinal CORAL** (`962` params, 1 producto escalar + 2 umbrales): [resumen `v0_4p` CORAL](hil_afe_rp2/drt_sintetico/results/train_v0_4p_coral/resumen_entrenamiento_bisweep_gru.json) · [resumen `calibrado_ale` CORAL](hil_afe_rp2/drt_sintetico/results/train_calibrado_ale_coral/resumen_entrenamiento_bisweep_gru.json) · [figura `calibrado_ale` CORAL](hil_afe_rp2/drt_sintetico/results/train_calibrado_ale_coral/fig_bisweep_gru_resultados_y_shap.png) |
| **`results/train_yake_v0_4p_coral/`** · **`results/train_yake_v0_4p_2cl/`** | **Techo ideal 4P YAKE (`v0`, sin tuning real):** 5 clases CORAL (`95.70 %` Acc, `100 %` Acc±1, `QWK = 0.9892`, colapsado 2cl `99.20 %`) y binario dedicado `Sin YAKE {A,B+}` vs `Con YAKE {B,B-,C}` (`99.50 %`, `0` overflows en Q8.8). |
| **`results/train_yake_lomos2024_coral/`** · **`results/train_yake_lomos2024_2cl/`** | Estudio YAKE recalibrado desde `lomosP1P2` 3P (`priors_drt_atun_yake_5niveles_calibrado_lomos2024.json`) + CV 5-fold agrupada por lomo ([resumen_cv_real_lomos2024.json](hil_afe_rp2/drt_sintetico/results/yake_calibrado_lomos2024/resumen_cv_real_lomos2024.json)). |
| **`results/validacion_q88/`** | **Verificación Q8.8/Q6.10 (Proc. 3.1):** cabeceras RTL/HLS Softmax y **CORAL** para `C0/C1/C2` y **YAKE (5 y 2 clases)** ([bisweep_gru_Q88_v0_4p_coral.h](hil_afe_rp2/drt_sintetico/results/validacion_q88/bisweep_gru_Q88_v0_4p_coral.h), [bisweep_gru_Q88_yake_v0_4p_coral.h](hil_afe_rp2/drt_sintetico/results/validacion_q88/bisweep_gru_Q88_yake_v0_4p_coral.h), [bisweep_gru_Q88_yake_v0_4p_2cl.h](hil_afe_rp2/drt_sintetico/results/validacion_q88/bisweep_gru_Q88_yake_v0_4p_2cl.h), [bisweep_gru_Q88_yake_lomos2024_coral.h](hil_afe_rp2/drt_sintetico/results/validacion_q88/bisweep_gru_Q88_yake_lomos2024_coral.h)), vectores golden `.npz` y gráficas. |
| **`results/benchmark_arquitecturas/`** | Comparativa de **9 arquitecturas** sobre `C0/C1/C2` y `YAKE` (5 y 2 clases): [Pareto `calibrado_ale`](hil_afe_rp2/drt_sintetico/results/benchmark_arquitecturas/fig_benchmark_arquitecturas_calibrado_ale.png) · [Pareto `yake_lomos2024_5cl`](hil_afe_rp2/drt_sintetico/results/benchmark_arquitecturas/fig_benchmark_arquitecturas_yake_lomos2024_5cl.png) · [Pareto `yake_lomos2024_2cl`](hil_afe_rp2/drt_sintetico/results/benchmark_arquitecturas/fig_benchmark_arquitecturas_yake_lomos2024_2cl.png). |
| **`results/resconv1d_litert/`** | Modelos **`ResConv1D-LiteRT`** (`ReLU` + BN-fusionado, `100 %` acuerdo vs PyTorch), pesos `.npz` para `.tflite`, cabeceras C ARM FP32 y curvas de estrés ([comparativa_estres_calibrado_ale.json](hil_afe_rp2/drt_sintetico/results/resconv1d_litert/comparativa_estres_calibrado_ale.json), [fig robusta `C0/C1/C2`](hil_afe_rp2/drt_sintetico/results/resconv1d_litert/c012_calibrado_ale_robusta/fig_resconv1d_litert_c012_calibrado_ale_robusta.png)). |

---

## 3. Resumen Cuantitativo de Resultados Obtenidos

### Validación de compresión HIL 16 polos (Operador Delta 18 bits @ 125 MHz)
- **Escenario `v0_4p` (`C0`, `C1`, `C2`):** error máximo frente al DRT continuo de 96 nodos **$\le 0.066\,\%$ en módulo** y **$\le 0.014^\circ$ en fase** usando solo **16 celdas compartidas V+I**.
- **Benchmark de generación masiva (Colab Enterprise):** `50 000` muestras × `100` frecuencias en `1.65 s` (CPU 4 vCPU) frente a **`0.073 s` en GPU NVIDIA T4** (**22.7× más rápido**). En local (`reflujopyside6`), `3 000` muestras DRT tardan **`~55 ms`**.

### Entrenamiento local `BiSweep-GRU` (`600` muestras de test): Softmax vs Ordinal CORAL

| Escenario | Modo | Params | Test Acc | Macro-F1 | **Acc ±1** | **Errores `C0↔C2`** | **QWK** | Peso `< 100 kHz` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v0_4p`** *(4P limpio)* | Softmax | 995 | **99.67 %** | **99.67 %** | 100.00 % | **0** | 0.9975 | 37.2 % |
| **`v0_4p`** *(4P limpio)* | **CORAL** | **962** | **99.33 %** | **99.33 %** | **100.00 %** | **0** | 0.9950 | **68.9 %** |
| **`calibrado_ale`** *(3P real)* | Softmax | 995 | **86.67 %** | **86.80 %** | 98.17 % | 11 | 0.8475 | 87.2 % |
| **`calibrado_ale`** *(3P real)* | **CORAL** | **962** | 83.83 % | 84.18 % | **99.50 %** | **3 (−73 %)** | **0.8564** | **96.9 %** |
| **YAKE `v0_4p`** *(5 cl. ideal 4P)* | **CORAL** | **964** | **95.70 %** | **95.71 %** | **100.00 %** | **0** (`A↔C`) | **0.9892** | 42.7 % |
| **YAKE `v0_4p`** *(2 cl. `{A,B+}` vs `{B..C}`)* | Dedicado / CORAL `g>T₂` | 978 / **964** | **99.50 / 99.20 %** | **99.48 %** | 100.00 % | — | **0.9896** | 46.9 % |
| **YAKE `lomosP1P2`** *(5 cl. calibrado 3P)* | **CORAL** | **964** | 42.50 % | 42.95 % | **84.00 %** | **1 (−95 %)** | **0.6529** | 56.0 % |
| **YAKE `lomosP1P2`** *(2 cl. calibrado 3P)* | CORAL `g>T₂` / Dedicado | **964** / 978 | **73.80 / 70.90 %** | 70.22 % | 100.00 % | — | 0.4059 | 62.5 % |

### Verificación bit-accurate en punto fijo 16 bits (`Q8.8` / `Q6.10` / `Q4.12`, Proc. 3.1)
- **`Q8.8` + LUT 512 (`±128.0`, 2 KB BRAM):** **0 overflows** (`MaxInt ≤ 11.99`) tanto en Softmax (`99.83–100.00 %` coincidencia) como en **CORAL** (`99.83 %` en `v0_4p`, `98.33 %` en `calibrado_ale`).
- **`Q6.10` + LUT 512 (`±32.0`):** **0 overflows** y máxima fidelidad en ambos modos (**100.00 %** coincidencia en `v0_4p` Softmax y CORAL, **99.17–100.00 %** en `calibrado_ale`), reduciendo el MAE de logits ~3× con el mismo bus de 16 bits.
- **`Q4.12` (`±8.0`):** **descartado** por saturación (`358 – 2 556` overflows en pre-activaciones y logits).

### Selección final: Trío de Arquitecturas de Referencia (Benchmark 9 modelos en `C0/C1/C2` y `YAKE`)
Tras evaluar 9 familias de arquitecturas en los 5 escenarios del proyecto y estimar su latencia en el **ARM Cortex-A9 @ 667 MHz** de la Red Pitaya Gen 2 con **LiteRT** (`< 6 ms` frente a `~1.8 s` de barrido EIS), se consolidan **3 modelos complementarios** para futuros análisis y campañas 4P:

| # | Arquitectura | Familia | Despliegue Red Pitaya Gen 2 | `C0/C1/C2` (`v0` / `ale`) | `YAKE` (`v0 5c` / `lomos 5c` / `2c`) | Punto fuerte diferencial |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| **1** | **`BiSweep-GRU (8+8)`** | Recurrente ligera | **`962–995` params** · FPGA Q8.8/Q6.10 o C ARM (`< 1 ms`) | `99.7 %` / `86.7 %` | `95.2 %` / `57.1 %` / `72.3 %` | **Inmunidad extrema a ruido blanco** (`86.7 %` incluso con `+5 %` de ruido), inferencia progresiva y mínima huella HW. |
| **2** | **`ResConv1D-LiteRT`** *(ReLU + BN fusionado + Noise 3% + AFE)* | Conv1D dilatada | **`~7.4k` params (`29 KB`)** · **ARM + LiteRT** (`~3–6 ms`, 0 *Flex Ops*) | **`100.0 %`** / **`89.2–90.8 %`** | **`96.0 %`** / **`65.0 %`** / **`77.9–79.1 %`** | **Máxima precisión neuronal** en los 5 escenarios, invarianza en $\log(f)$, CORAL nativo y blindada frente a ruido (`87.3 %` a `+3 %`). |
| **3** | **`RBF-SVM` / `RBF-SVR`** | ML clásico (no neuronal) | Convexo (`~40 KB` con ~100 SVs reales) · C/ARM (`< 0.5 ms`) | **`100.0 %`** / `88.7 %` | `95.7 %` / **`65.7 %`** *(81.1 % 2c)* / **`79.3 %`** | **Referencia de oro con pocos datos reales** (`100–300` atunes 4P), óptimo global convexo sin mínimos locales. |

---

## 4. Guía Rápida de Uso en Local (`reflujopyside6`) y Salto a YAKE

El entorno conda local **`reflujopyside6`** (`Python 3.12`, `PySide6 6.10.1`, `NumPy 2.4.0`, `SciPy`, `Pandas`, `Matplotlib`, `PyTorch 2.16.0+cpu`) ejecuta todo el flujo en pocos segundos sin necesidad de nube:

```powershell
# 1) Recalibrar priors DRT desde HDF (3P <100 kHz) o desde futuros CSVs 4P
C:\Users\rgadea\miniconda3\envs\reflujopyside6\python.exe hil_afe_rp2\drt_sintetico\recalibrar_priors_drt_reales.py --h5 hil_afe_rp2\basedatos_ale1140325.hdf --state-map 0:C0,2:C1,4:C2 --out-json hil_afe_rp2\drt_sintetico\priors_drt_atun_c0_c1_c2_calibrado_ale.json
# Para futuros datos experimentales 4P (banda completa 100 Hz - 1 MHz):
# ... recalibrar_priors_drt_reales.py --csv-dir ruta_csvs_4p --out-json priors_4p_reales.json

# 2) Generar dataset sintetico (3 000 muestras) + coeficientes HIL 16 polos
C:\Users\rgadea\miniconda3\envs\reflujopyside6\python.exe hil_afe_rp2\drt_sintetico\generador_drt_sintetico.py --priors hil_afe_rp2\drt_sintetico\priors_drt_atun_c0_c1_c2.json --out-dir hil_afe_rp2\drt_sintetico\results\v0_4p --n-per-class 1000

# 3) Entrenar BiSweep-GRU + auditoria contactos + explicabilidad espectral + pesos Q8.8
C:\Users\rgadea\miniconda3\envs\reflujopyside6\python.exe hil_afe_rp2\drt_sintetico\entrenar_bisweep_gru_drt.py --npz hil_afe_rp2\drt_sintetico\results\v0_4p\dataset_drt_c0_c1_c2_3000m_100f.npz --out-dir hil_afe_rp2\drt_sintetico\results\train_v0_4p

# 4) Verificar cuantizacion bit-accurate Q8.8 + exportar cabeceras .h (HLS) y .svh (RTL)
C:\Users\rgadea\miniconda3\envs\reflujopyside6\python.exe hil_afe_rp2\drt_sintetico\verificar_cuantizacion_q88_bisweep_gru.py

# 5) Generar graficas Bode / Nyquist / DRT de los espectros sinteticos
C:\Users\rgadea\miniconda3\envs\reflujopyside6\python.exe hil_afe_rp2\drt_sintetico\plot_espectros_sinteticos.py
```

### Cómo reutilizar todo el pipeline para detección de **YAKE (`A, B+, B, B-, C`)**
**No requiere modificar código ni RTL/HLS** — la plantilla de 5 niveles ordinales [priors_drt_atun_yake_5niveles.json](hil_afe_rp2/drt_sintetico/priors_drt_atun_yake_5niveles.json) ya está creada y verificada (`964` params en CORAL vs `1 029` en Softmax; 1 producto escalar `g_q88` + 4 comparadores `A|B+`, `B+|B`, `B|B-`, `B-|C`):

```powershell
# 1) Recalibrar con medidas experimentales 4P de YAKE (congelado o fresco/refrigerado)
C:\Users\rgadea\miniconda3\envs\reflujopyside6\python.exe hil_afe_rp2\drt_sintetico\recalibrar_priors_drt_reales.py --base-priors hil_afe_rp2\drt_sintetico\priors_drt_atun_yake_5niveles.json --csv-dir <carpeta_csv_yake_4p> --out-json hil_afe_rp2\drt_sintetico\priors_drt_atun_yake_5niveles_calibrado.json

# 2) Generar lote sintetico (5 000 muestras = 1 000/grado) + tablas HIL 16 polos
C:\Users\rgadea\miniconda3\envs\reflujopyside6\python.exe hil_afe_rp2\drt_sintetico\generador_drt_sintetico.py --priors hil_afe_rp2\drt_sintetico\priors_drt_atun_yake_5niveles.json --n-per-class 1000 --out-dir hil_afe_rp2\drt_sintetico\results\yake_5niveles_v0

# 3) Entrenar BiSweep-GRU en modo Ordinal CORAL y verificar Q8.8 / Q6.10
C:\Users\rgadea\miniconda3\envs\reflujopyside6\python.exe hil_afe_rp2\drt_sintetico\entrenar_bisweep_gru_drt.py --npz hil_afe_rp2\drt_sintetico\results\yake_5niveles_v0\dataset_drt_yake_5niveles_5000m_100f.npz --loss-mode coral --out-dir hil_afe_rp2\drt_sintetico\results\train_yake_5niveles_coral
C:\Users\rgadea\miniconda3\envs\reflujopyside6\python.exe hil_afe_rp2\drt_sintetico\verificar_cuantizacion_q88_bisweep_gru.py --ckpt hil_afe_rp2\drt_sintetico\results\train_yake_5niveles_coral\bisweep_gru_best.pt --npz hil_afe_rp2\drt_sintetico\results\yake_5niveles_v0\dataset_drt_yake_5niveles_5000m_100f.npz --tag yake_5niveles_coral
```
