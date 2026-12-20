# Mapa Técnico Consolidado — Proyecto CIAICO

Documento de arquitectura transversal que conecta el **hardware AFE de referencia** y los **3 repositorios** clonados en `repos/` (con Repo 2 en su rama activa **`feature/modernizacion-ui`**).

---

## 1. Visión Global de Arquitectura y Flujo entre Repositorios

```mermaid
flowchart LR
    subgraph R3["Repo 3: Modelado y Simulación (WSL Rocky 8.10)"]
        TB["Testbenches v3 / Symphony<br/>(Questa RNM + Verilog-AMS)"]
        MOD["Modelo 4P Kelvin: 2-DAC + INA AD8421<br/>+ TIA AD844 + Autoshunt + Atún (Yake/Desh.)"]
        ML3["Prototipos ML/XAI<br/>(GRU+SVM, RF+SHAP)"]
        TB --> MOD
        TB --> ML3
    end

    subgraph R1["Repo 1: FPGA SystemVerilog (Docker + Vivado)"]
        TOP["red_pitaya_top_rafa (Gen 2 / Zynq-7020)"]
        ASG["red_pitaya_asg_..._configurable<br/>sys[2] @ 0x4020_0000"]
        CTRL["Control_path_..._4p_v4_avanzado_configurable<br/>DDS + Correlador I/Q 125 MSPS + Autoshunt"]
        TOP --> ASG --> CTRL
    end

    subgraph HW["Hardware Físico (Referencia AFE_ver05.kicad_sch)"]
        AFE["AFE 4P Kelvin (±5V objetivo)<br/>DAC1/2 diff + AD8421 + AD844 + ADG4612BRUZ<br/>R_shunt: 100, 500, 1k, 2k Ω"]
    end

    subgraph R2["Repo 2: App Python Windows 11 (feature/modernizacion-ui)"]
        GUI["miopatia.py (PySide6 + qfluentwidgets)<br/>MedidaThread + panel_secciones.py"]
        COM["MIOPATIA_visa.py + Mixins<br/>SCPI :5000 + SSH (fpgautil, mmap C++, monitor)"]
        FIT["fit_library.py (Gompertz) + HDF5/CSV<br/>PanelML (esqueleto) + modelos offline"]
        GUI --> COM
        GUI --> FIT
    end

    R3 -- "Mismo núcleo RTL validado<br/>(Control_path + DDS + DSP)" --> R1
    R1 -- "DAC1/2, ADC1/2, E1 exp_n_io[3:0]" --> HW
    R2 -- "Alineación 1:1 en Gen 2<br/>0x4020_0000..0x4022_0000, LED0..4, DIO" --> R1
```

---

## 2. Resumen por Repositorio

### Repo 1 — FPGA / SystemVerilog (`repos/miopatia_4puntas_gen2`, rama `main`)
Contiene los archivos RTL personalizados y tablas `.dat` sobre el proyecto base Red Pitaya Gen 2 (Zynq-7020). Varias variantes históricas comparten nombre de módulo; la **cadena activa más reciente ("configurable")** es:

| Capa | Archivo activo | Rol |
|---|---|---|
| **Top** | `red_pitaya_top_rafa_autoshunt_ampliado_4p.sv` | Relojes (125 MHz), `IDELAYE2` en ADCs, bus AXI `sys[0..7]`, mux de `exp_n_io[3:0]` para autoshunt, enlace `modulo`/`fase` a `red_pitaya_ps`. |
| **ASG Wrapper** | `red_pitaya_asg_rafa_autoshunt_ampliado_4p_configurable.sv` | Decodifica `sys[2]` (`0x4020_0000`) incluyendo `seccion0..4`, **bypassea `red_pitaya_dfilt1`** (`adc_a/b_def = adc_a/b_i`) y genera excitación diferencial **`dac_b_o = -dac_a_o`**. |
| **ASG Canal** | `red_pitaya_asg_ch_rafa_autoshunt_ampliado_4p_avanzado_configurable.sv` | Desempaqueta `seccion0..4` según banda, almacena resultados en `result_buf[0:511]` (`MODULO`) y `resultb_buf[0:511]` (`PHASE`). |
| **DSP / Control** | `Control_path_dds_configurable_mejora_correlacion8_autoshunt_sweep_updown_4p_v4_avanzado_configurable.sv` | Barrido en RAM (`ram[0:511]`, por defecto `freq_log_ideal.dat`, 225 pts, 40.5 Hz–1 MHz), DDS (`DDS_rafa_red_cuarto.sv`), acumuladores coherentes I/Q de 64 bits a 125 MSPS, módulo (`premodulo_generico_best` + `nuevo_radicador_rapido2` + `Divisor_Alg_ali2`) y fase (`arctan8reducido` / `arctan8superbest`). |

- **Autoshunt en RTL:** preprogramado por **5 bandas de frecuencia** (*feed-forward*, etiquetadas en `ram[idx][31:29]`), conmutando combinaciones paralelas de `100 / 500 / 1000 / 2000 Ω` en E1 (`exp_n_io[3:0]`), lo que genera p. ej. `500 || 1000 || 2000 = 285.71 Ω`.

---

### Repo 2 — Aplicación Python Windows 11 (`repos/AI-Impedance-Spectroscopy`, rama `feature/modernizacion-ui`)
Aplicación modernizada en **`PySide6` + `qfluentwidgets`** (`FluentWindow`), adquisición asíncrona en `MedidaThread(QThread)`, 4 modelos hardware seleccionables y ecualizador de 5 secciones ya preparado para **Red Pitaya Gen 2**.

- **Módulos activos principales:**
  - `miopatia.py` (ventana `FluentWindow`, `LogicPanel`, 5 pestañas: `Medida`, `Calibración`, `Análisis`, `Ajuste Gompertz`, `Configuración`, más watchdog `faulthandler` de 15 s).
  - `PanelPrincipal.py` (generado desde `PanelPrincipal.ui`) y **`panel_secciones.py`** (ecualizador de 5 décadas `<100 Hz`, `100–1k`, `1k–10k`, `10k–100k`, `100k–1M`, empaquetado de 32 bits y persistencia en `secciones_defecto.json`).
  - `MIOPATIA_BE.py` (`MedidaThread`, `BACK_END`, `BROWSERS`).
  - `MIOPATIA_visa.py` + mixins `MIOPATIA_visa_configuracion.py` y `MIOPATIA_visa_calibracion.py`.
  - `PROGRAMAS_C_REDPITAYA/` (fuentes C++ ARM `/dev/mem` `mmap`: `incr_writer_sweep_avanzado_def.cpp` → `raf_incr_writer_sweep.good`, `read_mem.cpp` → `read_mem`).
- **4 modelos hardware soportados en GUI (`def_cfg['modelo']`):**
  - `0` (**2P**): `ciaico_2p_version5.bin`, fase `-raw/2°`.
  - `1` (**4P**): `ciaico_4p_version7.bin`, fase `raw/8°`, tramos fijos.
  - `2` (**4P config.**): `ciaico_4p_version8c.bin` + `raf_incr_writer_sweep.good` (código de década en `[31:29]`).
  - `3` (**4P config. plus**): `ciaico_4p_version11cc.bin` + `raf_incr_writer_sweep.good` + pestaña `Secciones` escribiendo `seccion0..4` y toggle **ALTAS FRECUENCIAS** (`LED4`).
- **Comunicación dual con Red Pitaya Gen 2:**
  - **SCPI TCP (`:5000`):** `LED0..LED4`, `DIO0_N..3_N`, sondeo de fin `DIO7_P`, amplitudes/offsets DAC (`SOUR1:VOLT`, `OUTPUT:STATE ON`).
  - **SSH persistente (`ParamikoMachine`, `root`):** carga dinámica de bitstreams con `/opt/redpitaya/bin/fpgautil -b`, escritura rápida de tabla de frecuencias (`raf_incr_writer_sweep.good`), volcado rápido de memoria (`read_mem` + `base64`), y registros individuales vía `monitor`.
- **Almacenamiento, análisis y ML:**
  - Exportación `.csv`, BD `.hdf` (PyTables `zlib`), exportación por lotes `.xlsx`, ajuste Gompertz (`fit_library.py`).
  - **ML/IA:** `PanelML.py` / `ConfigPanel` todavía son esqueletos sin cablear a la medición en vivo, pero el repo ya contiene modelos entrenados (`saved_model/`, `Modelo_2_rafa/`, `modelo_PAOLA_linux/`) y scripts/notebooks offline de entrenamiento y optimización (GRU, MLP, LSTM, SqueezeNet en `notebooks/`, `optimización_*_lomos_agilent.py`, `agrandar_base_datos*.py`).

---

### Repo 3 — Modelado Completo y Banco de Pruebas (`repos/concepto_correlacion_sympony_altas_frecuencias2_dispersiones`, rama activa `v3_symphony`)
Entorno de simulación y validación integral en **Questa** (SystemVerilog RNM `nettype` con `electrical_pkg::w_elec`) y **Solido Symphony Deluxe + AFS** (co-simulación Verilog-AMS en WSL Rocky 8.10), evolucionado en `v3_symphony` hasta las arquitecturas **`v3_plus` y `v4`** (`2f5f564 version4_prueba_final`).

- **Cadena más avanzada (`v4`, RNM y Symphony Verilog-AMS en paralelo):**
  - **Filelists:** `sim/qrun_experimento_ina_2adcs_configurable_to_fpga_v4.f` (Questa RNM) y `sim/qrun_experimento_ina_2adcs_configurable_to_fpga_v4_symphony.f` + `sim/symphony_v4.conf` + `sim/analog_v4.json` (Symphony/AFS).
  - **Testbench unificado:** `src/tb_correlacion_ina_2adcs_configurable_to_fpga_v4.sv` (conmuta entre RNM y AMS mediante `USE_VAMS_MIXED`).
  - **Modelado físico `v4` (`src/bioz_block_portable_to_fpga_ina_v4.sv` y `src/analog_top_4p_portable_to_fpga_ina_v4_ams.vams`):**
    - Excitación balanceada **2-DAC** (`node_gen_p`/`node_gen_n`) con bloqueo DC `10 µF` y descarga `100 kΩ` en **ambos** mundos (RNM y Verilog-AMS).
    - INA `AD8421` (`1 TΩ || 100 MΩ || 3 pF`), TIA `AD844` Nodo TZ (`50 Ω` entrada, `C_f = 2 pF`), 4 contactos independientes con dispersión ±20%, inductancia mutua `250 nH`.
    - **Modelado físico del multiplexor `ADG4612`** (`sw_autoshunt[3:0]` / `ctrl_sw1..4`, `R_SW_ON = 4.5 Ω`, `R_SW_OFF = 1 GΩ`, `C_SW = 10 pF`) sobre banco de 4 resistencias en paralelo (`2000 / 1000 / 500 / 200 Ω` → combinaciones `2000 / 666.67 / 333.33 / 125.0 Ω`).
    - ADCs/DACs Red Pitaya Gen 2 (14 bits, ±1 V, 125 MSPS, ruido `0.5 LSB`).
  - **Triple método de calibración/compensación (`METODO_SUJETO1` en `tb_..._v4.sv:104-127`):**
    - `0` = Inversión analítica pura (INA + TIA + shunt real con `R_SW_ON`).
    - `1` = Calibración por LUT pura (resistencia patrón `R_CAL_PATRON = 10 kΩ`).
    - `2` = **Híbrido acumulado** (LUT instrumental + *de-embedding* de contactos $F_v$).
- **Modelos de tejido de atún congelado, resultados y ML:**
  - Circuito Fricke/Cole $R_{\text{ext}} \parallel (R_{\text{int}} + C_{\text{mem}})$ (`20 kΩ`, `1.5 kΩ`, `5 nF`), contactos `5 kΩ / 50 kΩ / 150 kΩ / 1.5 MΩ`, degradación parametrizada por $k \in (0,1]$ (**Yake / ácido láctico** y **deshidratación**).
  - Batería de resultados `v3` / `v3_plus` / `v4` en `sim/resultados/20260929..20261026_*` y prototipos ML en `sim/` (`entrenar_gru_svm.py`, `shap_analysis.py`).

---

## 3. Alineación Verificada Repo 2 (`feature/modernizacion-ui`) ↔ Repo 1 (`miopatia_4puntas_gen2`)

| Interfaz | Dirección / Pin | Lado Python / ARM (Repo 2) | Lado FPGA RTL (Repo 1) | Estado |
|---|---|---|---|---|
| **Secciones 0..4** | `0x4020_0040`, `48`, `6C`, `74`, `7C` | `panel_secciones.py` + `monitor` (`[27:24]` shunt, `[23:14]` ciclos, `[13:4]` anchura, `[3:0]` decimales) | `asg_configurable.sv:328-332` → `asg_ch:112-124` (`seccion0..4`) | **Exacto** |
| **Control barrido** | `0x4020_0018` / `0x4020_001C` | `monitor` (`n_ciclos`, `muestras_ampliadas`) | `set_a_ncyc` / `set_a_rnum` (`Ucontrol.numero_rep`) | **Exacto** |
| **Tabla frecuencias / Magnitud** | `0x4021_0000` (256 o 512 × `u32`/`i32`) | Escritura: `raf_incr_writer_sweep.good` (`LED2=1`); Lectura: `read_mem` (`LED2=0`) | `sys[2]` `0x1xxxx`: W→`Ucontrol.ram[idx]`, R→`result_buf[idx]` (o debug RAM si `LED2=1`) | **Exacto** |
| **Fase** | `0x4022_0000` (256 o 512 × `i32`) | Lectura: `read_mem` (`raw / 8` deg en 4P) | `sys[2]` `0x2xxxx`: R→`resultb_buf[idx]` (`fasea - faseb`, unidades `1/8°`) | **Exacto** |
| **Señales de control** | `LED0..LED4` (`sys[0]`) | `DIG:PIN LEDx`: `0`=start, `1`=up-down, `2`=RAM debug, `3`=shunt SW/HW, `4`=ALTAS FREC. | `top:442, 539` → `control[4:0]` (`LED4` = `test4`: `arctan8reducido` vs `arctan8superbest`) | **Exacto** |
| **Control Shunt E1** | `DIO0_N..DIO3_N` | Activo-alto 100 / 500 / 1k / 2k Ω (`MIOPATIA_visa_configuracion.py`) | `top:470-475` → `exp_n_io[3:0]` (`led_o[3] ? SW : estado_shunt`) | **Exacto** |
| **Flag fin barrido** | `DIO7_P` | Sondeo `DIG:PIN? DIO7_P == '1'` | `top:446` (`i_asg.fina` → `exp_p_dat_i[7]`) | **Exacto** |
| **Filtros `dfilt1`** | `0x4010_0030..4C` (`sys[1]`) | Aún escritos vía `monitor` en `config_measurement()` | Bypasseados (`adc_a/b_def = adc_a/b_i`) en `asg_configurable.sv:418-419` | **No-op (legacy)** |

---

## 4. Brechas Pendientes y Hallazgos Técnicos Detectados

### A. Pendientes de integración transversal
1. ~~**Calibración en Repo 2:**~~ **IMPLEMENTADA en `feature/modernizacion-ui_antigravity` (`calibracion_analitica.py`, `panel_calibracion.py`)** la autocalibración por inversión matemática 4P (Método 1 de `v4`) + extracción Flash de $R_{\text{contact}}$ vía `MODULOB` (`0x4023_0000`, ya fusionado en `main` de Repo 1) + botón de calibración de `k_adc_flash` con `R11 = 1 kΩ`. Quedan anotadas para cuando esté montada la PCB `AFE_ver05` las ampliaciones con `U8` y modo Híbrido `LUT R11 + Fv` (ver sección 5).
2. **Preprocesado ligero + Inferencia IA en vivo en Repo 2:** falta activar filtrado opcional (mediana de 3 lecturas o Savitzky-Golay) y conectar `PanelML.py` con los modelos entrenados (o despliegue *Edge AI* en el ARM de la Red Pitaya).
3. **Diferencias menores Repo 3 (`v4`) ↔ Hardware/Repo 2:**
   - Las 4 celdas RC coaxiales (`49.9 Ω + 150 pF`, $f_c \approx 21.2\text{ MHz}$) de `AFE_ver05.kicad_sch` (`R12–R15` / `C27–C30`) aún no están modeladas explícitamente en `bioz_block_portable_to_fpga_ina_v4.sv` / `analog_top_..._v4_ams.vams`.
   - En `v4` (`bioz_block_..._v4.sv:101` y `analog_top_..._v4_ams.vams:54`), la 4ª resistencia del banco shunt es **`200 Ω`** (`2000 / 1000 / 500 / 200 Ω`), mientras que en `AFE_ver05.kicad_sch` (`R3–R6`) y en Repo 2 (`panel_secciones.py:63-66`) es **`100 Ω`** (`2000 / 1000 / 500 / 100 Ω`).
4. **Cierre del esquemático de referencia (`AFE_ver05.kicad_sch`, externo):** aún muestra `±9 V` (`NKA0312SC`, `R1/R2 = 90.9 kΩ`) y `U7 = AD845` frente a la decisión de `±5 V` (`49.9 kΩ`) y `ADA4625-1`/`ADA4610-1`.

### B. Bugs / Riesgos concretos detectados en el código actual
- **En Repo 2 (`feature/modernizacion-ui_antigravity`):**
  1. ~~**Doble conversión a radianes en `R`/`X` (`MIOPATIA_visa.py:1413-1414, 1558-1559`)**~~ **CORREGIDO en `feature/modernizacion-ui_antigravity` (`95859a8`)** mediante `recalcular_derivadas_impedancia()`.
  2. **Desfase de 1 muestra con el test unitario:** `_compensar_decimales_4p_paranuevo_modelo()` (`MIOPATIA_visa.py:666`) desplaza 1 posición el vector de índices para compensar la latencia del pipeline FPGA, lo que diverge de `tests/test_4p_configurable.py:35-45`.
- **En Repo 1 (`miopatia_4puntas_gen2`, ya fusionado en `main` `858c112`):**
  1. ~~**Bug en `arctan8superbest.sv:45` (y `arctan8best.sv:45`)**~~ **CORREGIDO y fusionado en `main` (`026bfe2`)** + `arctan8reducido` consolidado por defecto (`28095bd`).
  2. ~~**Ancho de puerto inconsistente (`estado_pasos_cero_dly`)**~~ **CORREGIDO y fusionado en `main` (`27d4013`)** (`[2:0]` en las 4 variantes `4p_v4`).
  3. ~~**PID aún sumado al DAC en `top`**~~ **DESACTIVADO por defecto y fusionado en `main` (`858c112`)** (protegido bajo `` `ifdef USAR_PID `` con `sys_bus_stub` en `sys[3]` y salida directa `asg_dat -> dac_a/b`); quedan como detalles menores el truncado `[51:20]` en `premodulo_best` y asignaciones bloqueantes (`=`) en dos `always_ff`.

---

## 5. Pendientes de Calibración Avanzada (para cuando esté montada la PCB `AFE_ver05`)

1. **Extracción individual de las 4 resistencias de contacto ($R_{f+}, R_{f-}, R_{s+}, R_{s-}$) mediante `U8` (`ADG4612BRUZ`):**
   - Secuencia de 3 medidas rápidas a baja frecuencia (~50 Hz, ~60 ms total) con las agujas ya clavadas en la muestra:
     - `M0` (`U8 = 0000`, 4P normal): $Z_0 = Z_{\text{tej}}$, $B_0 = R_{f+} + Z_{\text{tej}} + R_{f-} + 50$.
     - `M1` (`U8 = 0011`, `Force+` \|\| `Sense+`): $Z_1 = Z_{\text{tej}} + (R_{f+} \parallel R_{s+})$, $B_1 = (R_{f+} \parallel R_{s+}) + Z_{\text{tej}} + R_{f-} + 50$ $\Rightarrow R_{f-} = B_1 - Z_1 - 50$, $R_{\text{par}+} = Z_1 - Z_0$.
     - `M2` (`U8 = 1100`, `Force-` \|\| `Sense-`): $Z_2 = Z_{\text{tej}} + (R_{f-} \parallel R_{s-})$, $B_2 = R_{f+} + Z_{\text{tej}} + (R_{f-} \parallel R_{s-}) + 50$ $\Rightarrow R_{f+} = B_2 - Z_2 - 50$, $R_{\text{par}-} = Z_2 - Z_0$.
   - Despeje de los contactos `Sense` que entran al `AD8421`:
     $$R_{s+} = \frac{R_{f+} R_{\text{par}+}}{R_{f+} - R_{\text{par}+}}, \qquad R_{s-} = \frac{R_{f-} R_{\text{par}-}}{R_{f-} - R_{\text{par}-}}$$
   - Usar $R_{s+}, R_{s-}$ reales en el cálculo de $F_v(\omega)$ (eliminando el error por dispersión entre `Force` y `Sense`), con comprobación de consistencia $R_{f+} + R_{f-} \approx B_0 - Z_0 - 50$.

2. **Modo Híbrido (`LUT instrumental sobre R11 = 1 kΩ` + `Fv` analítico) en `panel_calibracion.py`:**
   - Añadir selector `Analítica pura` vs. `Híbrida (LUT R11 + Fv)`.
   - Con puntas en abierto y `U8 = 1111`, `R11 = 1 kΩ` queda en Kelvin de 4 puntas exacto ($|Z_{4p}| = 1000\,\Omega$, $Z_{\text{bucle}} = 1059\,\Omega$), permitiendo:
     - Calibrar automáticamente `k_adc_flash` sin resistencias externas.
     - Capturar $H_{\text{inst}}(f) = Z_{\text{med},R11}(f)/1000\,\Omega$ por rango de shunt (alta SNR hasta 1 MHz) para absorber retardos reales de `AD8421`/`AD844`, filtros RC de 21 MHz, tolerancias y parásitos de PCB, dejando a $F_v(\omega)$ únicamente el *de-embedding* de contactos variables.

3. **Verificaciones críticas en `AFE_ver05.kicad_sch` antes de fabricar la PCB:**
   - Confirmar alimentación **bipolar `±5 V`** en `VDD`/`VSS` de `U8` (y `U2` si maneja señal bipolar en el nodo TZ) para no recortar semiciclos negativos de `±1 V`.
   - Confirmar que los 4 controles `IN1..IN4` de `U8` van a 4 pines libres de E1 (`J1`), p. ej. `DIO4_N..DIO7_N` (`exp_n_io[7:4]`), controlables por SCPI sin tocar la FPGA.
   - Tener en cuenta `C_S(OFF)` de `U8` (~12 pF en `ADG4612`) en paralelo con `C_in_ina` en `Sense±` (absorbible en `C_in_ina` del panel o evaluable con switches de menor `C_OFF` como `ADG1212` de ~2–3 pF).
