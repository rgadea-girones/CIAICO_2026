# Resumen Ejecutivo de Arranque: Analizador de Bioimpedancia con Red Pitaya y Edge AI

## 1. Objetivos del Proyecto

* **Objetivo principal:** Diseñar, fabricar y validar un sistema portátil de espectroscopía de bioimpedancia eléctrica (EIS) en configuración de 4 puntas Kelvin (rango de $1\text{ kHz}$ a $1\text{ MHz}$) basado en una plataforma **Red Pitaya Gen 2 (Zynq-7020)** y un *Analog Front-End* (AFE) modular propio.
* **Aplicación final:** Clasificar el estado/calidad de muestras de tejido de atún congelado mediante un modelo predictivo basado en redes neuronales desplegado directamente en el sistema embebido (*Edge AI*).
* **Recursos humanos:** Incorporar un/a ingeniero/a electrónico/a de I+D para cubrir el ciclo completo: simulación, diseño de PCB, codiseño FPGA/ARM, pruebas de laboratorio y despliegue del predictor neuronal.

---

## 2. Requisitos y Restricciones Técnicas

| Parámetro | Especificación / Restricción | Observaciones |
| --- | --- | --- |
| **Banda de frecuencia ($f_{\text{exc}}$)** | $1\text{ kHz} – 1\text{ MHz}$ | Barrido espectral paso a paso con excitación senoidal. |
| **Amplitud máxima de señal** | $\pm 1\text{ V}$ pico | Ajustado al rango nativo de los DAC y ADC (modo LV) de la Red Pitaya. |
| **Impedancia de la carga** | $Z > 1\text{ k}\Omega$ en alta frecuencia | Tejido de atún congelado; en baja frecuencia sube a decenas de $\text{k}\Omega$ (corriente de carga $< 2\text{ mA}$ pico). |
| **Alimentación del AFE** | **$\pm 5\text{ V}$** (reducción desde los $\pm 9\text{ V}$ iniciales) | Facilita el stock de convertidores DC-DC aislados y aprovecha el bajo *dropout* ($\sim 300\text{ mV}$) de los LDOs `LT3045`/`LT3094`. |
| **Presupuesto de corriente** | $\sim 23 – 27\text{ mA}$ por raíl analógico | Equivale a $\sim 115 – 175\text{ mA}$ en la línea de $+3.3\text{ V}$ (conector E1), dentro del margen de un DC-DC aislado de $1\text{ W}$. |
| **Frecuencia de muestreo** | $125\text{ MSPS}$ directos | Demodulación síncrona I/Q directa en FPGA compartiendo el mismo DDS entre DAC y ADC. |

---

## 3. Decisiones Técnicas Tomadas

### Arquitectura Analógica (PCB del AFE)

* **Topología de 4 puntas Kelvin (`AFE_ver03` / `ver04`):**
  * **Inyección (`Stage 1+` / `Stage 1-`):** Buffer de inyección positiva (`U7`), condensadores de bloqueo DC ($10\ \mu\text{F}$) y resistencias de descarga a masa ($100\text{ k}\Omega$).
  * **Sensado diferencial de tensión (`Step 2`):** Amplificador de instrumentación **AD8421** (`U6`) con resistencias de polarización de $100\text{ M}\Omega$ hacia `ADC1`.
  * **Lectura de corriente (`Stage 3`):** Amplificador de transimpedancia (TIA) en **Topología B (Nodo TZ)** mediante **AD844** (`U5`) con masa virtual nativa en pin 2 y banco de resistencias *shunt* conmutables (*autoshunt*) mediante dos multiplexores **ADG4612BRUZ** (`U2`, `U8` alimentados a $+3.3\text{ V}$).

* **Aislamiento de masas y alimentación:**
  * Segregación estricta entre masa digital (`GNDD`) y masa analógica (`GND`), unidas en un único punto mediante ferrita (`FB2`, $600\ \Omega\text{ @ }100\text{ MHz}$) bajo el esquema *Star-Ground*.
  * Conversión aislada desde $+3.3\text{ V}$ seguida de LDOs de ultrabajo ruido **LT3045** ($+5\text{ V}$) y **LT3094** ($-5\text{ V}$), ajustando las resistencias `R1` y `R2` de $90.9\text{ k}\Omega$ a **$49.9\text{ k}\Omega$**.

* **Filtrado analógico pasivo en interfaz coaxial:**
  * Incorporación de 4 celdas RC ($49.9\ \Omega + 150\text{ pF}$ NP0, $f_c \approx 21.2\text{ MHz}$): dos filtros de reconstrucción a la salida de `DAC1` y `DAC2` (`R12/C27`, `R15/C30`) y dos filtros *antialiasing* antes de `ADC1` y `ADC2` (`R13/C28`, `R14/C29`) para aislar las salidas de los operacionales frente a la capacidad de los cables coaxiales y evitar *aliasing* de reloj.

* **Actualización de componente obsoleto:**
  * Sustituir el **AD845** (`U7`, marcado por ADI como *Not Recommended for New Designs* y muy justo a $\pm 5\text{ V}$) por un amplificador JFET moderno pin-a-pin en SOIC-8 como el **ADA4625-1** ($18\text{ MHz}$, $I_Q = 4\text{ mA}$) o el **ADA4610-1** ($16.3\text{ MHz}$, $I_Q = 1.5\text{ mA}$).

### Arquitectura Digital y Procesado (FPGA / ARM)

* **Eliminación de filtros previos en ADC:** Al trabajar con demodulación síncrona I/Q directa a $125\text{ MSPS}$ desde el mismo DDS de excitación, se descartan tanto el filtro de ecualización frontal (`red_pitaya_dfilt1`) como un decimador CIC previo a los mezcladores.
* **Filtrado en banda base y calibración:**
  * Uso de acumulación coherente sobre un número entero de periodos de $f_{\text{exc}}$ (y múltiplos de $20\text{ ms}$ en medidas estáticas para rechazar $50\text{ Hz}$ y el armónico $2 f_{\text{exc}}$).
  * Corrección de ganancia y retardo de grupo sistemático del AFE mediante calibración compleja ($Z_{\text{cal}} = V_{\text{cal}}/I_{\text{cal}}$) sobre resistencias patrón en cada rango del *autoshunt*.
  * Preprocesado ligero en software (mediana de 3 lecturas por punto o suavizado Savitzky-Golay) antes de alimentar el espectro a la red neuronal.

---

## 4. Pendientes y Próximos Pasos

1. **Cerrar el esquemático final en KiCad (`AFE_ver04.kicad_sch`):**
   * Confirmar la referencia seleccionada del convertidor DC-DC aislado disponible en stock (ej. `NKA0309SC` / `A0309S-1WR3` de $\pm 9\text{ V}$ o `R1D-3.306` de $\pm 6\text{ V}$) y actualizar `R1`/`R2` a $49.9\text{ k}\Omega$ para fijar $\pm 5\text{ V}$.
   * Actualizar `U7` del `AD845` al `ADA4625-1` (o `ADA4610-1`) en símbolo y huella SOIC-8.
   * Verificar explícitamente el nodo de unión de `S1` (`U8`) con la línea `Force-` (`J6`) y pasar el comprobador ERC (F8) sin errores.

2. **Diseño de PCB y fabricación:**
   * Realizar el *layout* multicapa en KiCad respetando el plano continuo de masa analógica (`GND`), el puente único en `FB2`, el desacoplo junto a pines de alimentación y el enrutado corto/controlado en las líneas de $1\text{ MHz}$.

3. **Publicación de la plaza de ingeniero/a:**
   * Publicar la oferta con el perfil definido (diseño PCB analógico-mixto, Zynq-7000 Vivado/Vitis, C/C++/Python embebido y despliegue de redes neuronales en *Edge*).

4. **Desarrollo Firmware/Software y Edge AI:**
   * Completar los bloques AXI de control del *autoshunt* y lectura de acumuladores I/Q en la Zynq-7020.
   * Realizar campañas de calibración y medida sobre atún congelado para entrenar, cuantizar y desplegar el modelo neuronal en la Red Pitaya.
