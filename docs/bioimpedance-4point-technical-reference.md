# Referencia Técnica del Cuaderno: Transición a Bioimpedancia de Cuatro Puntas y Mitigación de *Shortcut Learning* en Tejidos Congelados

Este documento constituye la referencia técnica integral para incorporar al repositorio de ingeniería el cuerpo de trabajo recopilado en torno a la transición de arquitecturas de medida de bioimpedancia de tres a cuatro puntas en tejidos biológicos congelados. A lo largo de sus secciones se consolidan el alcance científico del manuscrito principal, el inventario completo de los 43 artefactos fuente del cuaderno, la parametrización física y circuital del entorno de verificación mixta, los métodos de calibración evaluados, las métricas cuantitativas obtenidas y las fronteras físicas y metodológicas abiertas para trabajo futuro.

---

## 1. Identificación, Objetivo y Contribuciones Principales del Artículo

El núcleo documental del cuaderno corresponde al manuscrito titulado ***"Mitigation of Interface Artifacts in Bioimpedance Spectroscopy of Frozen Tissues: Impact of Measurement System on AI 'Shortcut Learning'"***, cuya versión más reciente (`articulosensors_2026_ver9.pdf`, fechada el 10 de julio de 2026) está preparada para su envío a la revista *Sensors* (MDPI). La autoría corresponde a Rafael Gadea-Girones, Jose M. Monzo, Ricardo Colom-Palero, Alejandra Lagos-Soto, Marta Castro-Giraldez, Pedro J. Fito y Angel Tebar-Ruiz.

El **objetivo central** del trabajo consiste en demostrar, mediante una metodología multidominio que enlaza adquisición empírica, modelado físico por ecuaciones diferenciales, verificación de señal mixta y aprendizaje profundo interpretable, que las topologías convencionales de tres puntas introducen artefactos inductivos ficticios en alta frecuencia ($>500\text{ kHz}$) al medir tejidos congelados. Estos artefactos contaminan la firma espectral e inducen *Shortcut Learning* en los modelos de Inteligencia Artificial (IA), obligándolos a clasificar en función de la calidad del acoplamiento electrodo-tejido en lugar de atender a los marcadores bioquímicos reales. Frente a ello, el estudio establece la cota teórica de rendimiento de una arquitectura de cuatro puntas (Kelvin) combinada con selección adaptativa de resistencia shunt (*autoshunt*) y un *Analog Front-End* (AFE) modular.

Las **cuatro contribuciones principales** declaradas en la versión final del manuscrito son:

1. **Identificación y cuantificación del artefacto inductivo y del *Shortcut Learning*:** Demostración empírica (sobre 184 muestras de atún sometidas a congelación y descongelación) y matemática de que el colapso de la capacitancia parásita de contacto ($C_p$) en estado congelado provoca fases positivas físicamente imposibles por encima de $500\text{ kHz}$ en configuraciones de tres puntas, desviando el peso predictivo de los modelos basados en árboles de decisión hacia artefactos de montaje.
2. **Verificación de señal mixta mediante Real Number Modeling (RNM):** Implementación de una abstracción digital pura en SystemVerilog mediante declaraciones `nettype` que propaga las variables de estado resueltas por integración Runge-Kutta de cuarto orden (RK4), logrando una aceleración superior a $140\times$ respecto a las simulaciones transitorias en Symphony y viabilizando la generación masiva de conjuntos de datos libres de artefactos (*Golden Model*).
3. **Arquitectura adaptativa *autoshunt* validada en entorno mixto:** Diseño y validación comparativa (`nettype` y Symphony) de una estrategia dinámica de selección de shunt que actúa como un Control Automático de Ganancia (AGC) por hardware para preservar la resolución de magnitud bajo corrientes de retorno débiles, reduciendo el error absoluto medio (MAE) de magnitud en Symphony desde $5882.49\text{ }\Omega$ hasta $49.39\text{ }\Omega$ en la condición de mínima degradación.
4. **Cota teórica algorítmica mediante *BiSweep-GRU* e interpretabilidad SHAP:** Despliegue de una red neuronal recurrente bidireccional asimétrica (*BiSweep-GRU*) que alcanza una convergencia multiclase perfecta ($100\%$) sobre cinco estados de degradación bioquímica simulados en cuatro puntas, junto con un análisis agnóstico al modelo mediante valores SHAP que prueba el anclaje de la IA en el espectro biológico por debajo de $100\text{ kHz}$.

---

## 2. Inventario Completo de Fuentes y Borradores del Cuaderno

El cuaderno reúne **43 fuentes** que trazan la evolución completa de la investigación desde los borradores iniciales enviados a *IEEE Transactions on Instrumentation and Measurement* (TIM) hasta la novena iteración adaptada a *Sensors* (MDPI), incluyendo registros de entrenamiento en Python, datos tabulares de simulación, esquemas eléctricos y gráficas de resultados.

### 2.1. Borradores del Manuscrito, Código Fuente y Notas de Revisión

En la tabla siguiente se recogen los diez borradores en PDF del artículo, los dos archivos de código fuente/plantilla LaTeX, la plantilla de referencia IEEE y los seis bloques de texto y Markdown con notas de revisión y fragmentos de redacción.

| Nombre de la Fuente | Tipo | Fecha de Incorporación | Rol en el Cuaderno |
| :--- | :--- | :--- | :--- |
| `articuloIEEE_TIM.pdf` | PDF | 2026-04-12 | Primer borrador completo para IEEE TIM (umbral 0.72, 5 clases simuladas). |
| `articuloIEEE_TIM_ver2.pdf` | PDF | 2026-04-13 | Segunda versión IEEE TIM con validación Symphony y tablas I y II. |
| `articuloIEEE_TIM_ver3.pdf` | PDF | 2026-04-13 | Tercera versión IEEE TIM previa al rechazo editorial. |
| `bare_jrnl_new_sample4.pdf` | Drive | 2026-04-08 | Plantilla oficial de artículo IEEE de referencia. |
| `articulosensors_2026_ver3.pdf` | PDF | 2026-07-09 | Adaptación inicial a plantilla *Sensors* (MDPI), 17 páginas. |
| `articulosensors_2026_ver4.pdf` | PDF | 2026-07-10 | Versión 4 MDPI (19 páginas) con propuesta de AFE modular y SHAP. |
| `articulosensors_2026_ver5.pdf` | PDF | 2026-07-10 | Versión 5 MDPI con reestructuración de sección 3.5 y gancho de autoshunt. |
| `articulosensors_2026_ver6.pdf` | PDF | 2026-07-10 | Versión 6 MDPI (20 páginas) con justificación AGC de 5882.49 a 49.39 ohmios. |
| `articulosensors_2026_ver7.pdf` | PDF | 2026-07-10 | Versión 7 MDPI con unificación de umbral a 0.82. |
| `articulosensors_2026_ver8.pdf` | PDF | 2026-07-10 | Versión 8 MDPI con secuencia completa de 11 figuras verificada. |
| `articulosensors_2026_ver9.pdf` | PDF | 2026-07-10 | Versión 9 MDPI definitiva (17 páginas) con figuras en paralelo y secciones 3.2, 3.3 y 3.5 refinadas. |
| `main - copia.txt` | Markdown | 2026-04-13 | Código fuente LaTeX intermedio (secciones de autoshunt, Symphony y tablas). |
| `copia_main_latex.txt` | Markdown | 2026-07-10 | Plantilla base LaTeX de MDPI de referencia. |
| `Texto pegado` (2026-02-27 19:53) | Texto | 2026-02-27 | Notas iniciales del estudio de bioimpedancia. |
| `Texto pegado` (2026-02-27 19:55) | Texto | 2026-02-27 | Notas complementarias de fase inicial. |
| `Texto pegado` (2026-02-27 20:24) | Texto | 2026-02-27 | Registro de observaciones experimentales iniciales. |
| `Texto pegado` (2026-03-03 08:39) | Markdown | 2026-03-03 | Documentación intermedia en Markdown sobre simulación y DRT. |
| `Texto pegado` (2026-05-29 10:21) | Markdown | 2026-05-29 | Comentarios de revisión por pares (Revisor 3 de IEEE TIM). |
| `Texto pegado` (2026-07-07 21:17) | Markdown | 2026-07-07 | Fragmentos LaTeX revisados (SHAP, autoshunt, dispersión y tablas). |

### 2.2. Notebooks de Entrenamiento, Datos Tabulares y Capturas de Tablas

Este grupo concentra la evidencia computacional directa de los modelos *BiSweep-GRU* (entonces denominados `rafaGRU` en los notebooks de ejecución), el conjunto tabular de simulación y la captura de las tablas de comparación numérica.

| Nombre de la Fuente | Tipo | Fecha de Incorporación | Rol en el Cuaderno |
| :--- | :--- | :--- | :--- |
| `rafaGRU_modulo_fase_c0.pdf` | Drive | 2026-04-08 | Ejecución de entrenamiento binario (`C0` vs `NO_C0`) con datos reales en 3 puntas (`c0_boost` de 1.0 a 5.0 y umbral 0.72). |
| `rafaGRU_muestras_simuladas.pdf` | Drive | 2026-04-08 | Ejecución de entrenamiento multiclase (5 clases, Sujeto 0) con muestras simuladas ideales hasta 100% de exactitud. |
| `datos_simulacion_nuevo.csv` | CSV | 2026-03-03 | Dataset tabular de simulación con columnas `sujeto` (0, 1, 2), `medida` (0 a 9), `frecuencia` (40.54 Hz a ~1 MHz), `modulo` y `fase`. |
| `Captura de pantalla 2026-04-13 090507.png` | Imagen | 2026-04-13 | Captura renderizada de las Tablas I y II (resultados *autoshunt* en `nettype` y Symphony). |

### 2.3. Esquemas Eléctricos, Arquitectura Hardware y Gráficas de Resultados

Las 20 imágenes restantes documentan los esquemas circuitales de tres y cuatro puntas, el diseño detallado del AFE modular sobre Red Pitaya y todas las figuras de respuesta en frecuencia, tiempos de simulación, validación *autoshunt*, dispersión a $50\text{ k}\Omega$ e importancia de características en Random Forest.

| Nombre de la Fuente | Fecha de Incorporación | Contenido Técnico |
| :--- | :--- | :--- |
| `esquema3y4puntas.jpg` | 2026-03-03 | Esquema eléctrico comparativo inicial de bloques (Contacto, Bioimpedancia, DAC, ADCs y Shunt). |
| `esquema3punta_best.png` | 2026-07-09 | Topología de 3 puntas con parásitos de alta frecuencia ($R_{in} \parallel C_{in}$, $C_{leak}$, $L_{mutual}$). |
| `esquema4punta_best.png` | 2026-07-09 | Topología de 4 puntas (Kelvin) con separación Force/Sense y parásitos de instrumentación. |
| `Esquemadetallado_con_AFE_modular .jpg` | 2026-07-09 | Diseño hardware completo: Red Pitaya + AFE modular (B0512S, LDOs $\pm 9\text{ V}$, AD845, INA111, AD844 Super-TIA). |
| `frequency_response_even_measurements.png` | 2026-02-27 | Respuesta en frecuencia (módulo y fase) de medidas pares (atún congelado): Sujeto 0, Sujeto 1 y Golden Model. |
| `frequency_response_odd_measurements.png` | 2026-02-27 | Respuesta en frecuencia de medidas impares (atún descongelado): Sujeto 0, Sujeto 1 y Golden Model. |
| `frequency_response_golden_model_super_nuevo.png` | 2026-02-27 | Comparativa módulo/fase mostrando la fase positiva ($>500\text{ kHz}$) del Sujeto 1 frente al Golden Model (Sujeto 2). |
| `frequency_response_3p_kdeg.png` | 2026-03-03 | Barrido de degradación por lactato ($k=0.1$ a $1.0$) en 3 puntas frente al Golden Model. |
| `frequency_response_4p_kdeg.png` | 2026-03-03 | Barrido de degradación por lactato ($k=0.1$ a $1.0$) en 4 puntas frente al Golden Model (desplazamiento 8 kHz a 48 kHz). |
| `Salida_RandomForest_features_DRT_extraidos.png` | 2026-02-27 | Comparativa de importancia relativa en Random Forest (4-Puntas vs 3-Puntas, etiquetas en español). |
| `salida_random_forest_estudio degradacion_lactato.png` | 2026-03-03 | Gráfica de importancia relativa en Random Forest en inglés (Peak Frequency, Peak Phase, Maximum Magnitude). |
| `comparacion_tiempos_nettype_vs_symphony_articulo_timing_plots.png` | 2026-04-08 | Comparativa detallada de tiempos de ejecución y ratio de ralentización (`nettype` vs Symphony, ~140x). |
| `comparacion_nettype_vs_symphony_golden_articulo_errors_vs_golden.png` | 2026-04-08 | Errores y sesgos medios de magnitud y fase frente al Golden Model con *autoshunt* activo. |
| `comparacion_nettype_vs_symphony_golden_articulo_responses_vs_golden.png` | 2026-04-08 | Respuestas en frecuencia (`k=0.1` y `k=1.0`) de `nettype` y Symphony con *autoshunt* frente al Golden Model. |
| `comparacion_nettype_vs_symphony_golden_sin_autoshunt_completo_errors_vs_golden.png` | 2026-04-13 | Errores y sesgos de `nettype` vs Symphony frente al Golden Model con *autoshunt* desactivado. |
| `comparacion_nettype_vs_symphony_golden_sin_autoshunt_completo_responses_vs_golden.png` | 2026-04-13 | Respuestas en frecuencia (`k=0.1` y `k=1.0`) de `nettype` y Symphony sin *autoshunt* (picos transitorios en Symphony). |
| `comparacion_autoshunt_reducido_nettype_sujeto0_figure.png` | 2026-04-13 | Experimento reducido `nettype` en Sujeto 0 (Medida 0 y Medida 9) con y sin *autoshunt*. |
| `comparacion_autoshunt_reducido_symphony_sujeto0_figure.png` | 2026-04-13 | Experimento reducido Symphony en Sujeto 0 (Medida 0 y Medida 9) con y sin *autoshunt*. |
| `comparacion_correlacion_vs_calibrada_all_8_subplots_sin_dispersion_50K_10_medidas.png` | 2026-07-09 | Subplots de correlación directa vs calibrada (Sujeto 0 vs 1) con contactos emparejados de $\sim 50\text{ k}\Omega$ sin dispersión. |
| `comparacion_correlacion_vs_calibrada_all_8_subplots_con_dispersion_50K_10_medidas.png` | 2026-07-09 | Subplots de correlación directa vs calibrada (Sujeto 0 vs 1) con dispersión asimétrica en contactos de $\sim 50\text{ k}\Omega$. |

---

## 3. Arquitectura del Sistema y Parámetros Físicos del Modelo Mixto

La metodología articula un flujo de co-diseño que abarca desde la física electroquímica de la interfaz hasta la inferencia secuencial. Cada capa introduce parámetros específicos que determinan la fidelidad de la señal entregada a los algoritmos de clasificación.

### 3.1. Modelo Eléctrico de Tejido y Contacto Electrodo-Tejido

El tejido biológico se modela mediante un circuito equivalente celular de tres elementos compuesto por una resistencia extracelular ($R_{ext}$) en paralelo con la rama intracelular formada por la capacidad de membrana ($C_{mem}$) en serie con la resistencia intracelular ($R_{int}$). El barrido espectral se ejecuta desde aproximadamente $40.54\text{ Hz}$ hasta $1\text{ MHz}$.

Para representar la degradación celular *post-mortem* por acumulación de ácido láctico, el modelo incorpora un parámetro continuo de degradación $k \in [0.1, 1.0]$ (discretizado en 10 medidas de 0 a 9 en los experimentos de barrido). A medida que avanza la degradación, la acumulación de ácido láctico provoca una disminución del $50\%$ en la resistencia extracelular ($R_{ext}$) —pasando la magnitud en baja frecuencia de aproximadamente $19\text{ k}\Omega$ en `k=0.1` a $10\text{ k}\Omega$ en `k=1.0`, y $20\text{ k}\Omega$ en el caso base de referencia— acompañada por el colapso de la membrana, lo que desplaza el pico principal de fase biológica (Pico 1) desde $8\text{ kHz}$ hasta $48\text{ kHz}$.

La interfaz electrodo-tejido se modela como una resistencia de contacto ($R_c$ o $R_{contact}$) en paralelo con una capacitancia parásita ($C_p$ o elemento de fase constante $Q_{contact}$). Este elemento exhibe dos regímenes físicos extremos según el estado térmico:

* **Estado descongelado:** La formación de una doble capa iónica compacta eleva la capacitancia parásita $C_p$ a valores entre $1\text{ nF}$ y $10\text{ nF}$.
* **Estado congelado:** El hielo actúa como un dieléctrico grueso aislante que colapsa $C_p$ hasta valores críticos entre $10\text{ pF}$ y $200\text{ pF}$, mientras que la resistencia base de contacto $R_c$ puede superar fácilmente $1\text{ M}\Omega$ (indicándose $>1.5\text{ M}\Omega$ para la impedancia de carga del atún congelado en el esquema del AFE).

En las simulaciones iniciales idealizadas de barrido por lactato (Figura 7 del manuscrito), se excluyeron los parásitos de alta frecuencia de instrumentación y cableado ($L_{mutual}$, $C_{leak}$ e impedancia de entrada del instrumento $R_{in} \parallel C_{in}$) y se fijaron resistencias de contacto bajas y estrictamente simétricas en cada barrido ($R_{contact1} = R_{contact2} = R_{contact3} = R_{contact4} \in [1\text{ k}\Omega, 5\text{ k}\Omega]$). Por el contrario, en el análisis realista de dispersión en alta frecuencia (Figura 11), se evaluó un escenario térmicamente relajado (equivalente a calentar las puntas entre medidas) con $R_c \approx 50\text{ k}\Omega$, comparando contactos idénticos frente a micro-diferencias asimétricas entre `Sense+` y `Sense-`.

### 3.2. Verificación Mixta: RNM (`nettype`) frente a Symphony

Para evitar el coste prohibitivo de resolver transitorios analógicos continuos en simuladores SPICE tradicionales al generar grandes volúmenes de datos de entrenamiento, el estudio implementa una jerarquía de verificación dual:

* **Dominio Digital RNM (`nettype`):** Los modelos de la interfaz ($R_c \parallel C_p$) y de degradación celular se mapean en un *testbench* puro en SystemVerilog mediante *Real Number Modeling* (RNM) con declaraciones `nettype`. En lugar de invertir matrices nodales en tiempo continuo, las variables de estado reactivas ($V_{cmem}, V_{cp1}, V_{cp2}$) integradas numéricamente mediante Runge-Kutta de cuarto orden (RK4) se propagan a través de la jerarquía digital como redes discretas de valor real. Esto evita las inversiones matriciales de SPICE manteniendo equivalencia numérica de forma de onda.
* **Dominio Mixto Symphony:** Replica la evaluación en el simulador de señal mixta Symphony co-simulando el dominio digital con la dinámica transitoria analógica completa. A diferencia de `nettype`, Symphony expone efectos analógicos de bajo nivel invisibles en la abstracción discreta ideal: transitorios de conmutación, retardos de inyección, no linealidades en la interfaz electrodo-tejido, suelo de ruido térmico y límites de cuantización de los convertidores analógico-digitales (ADC).

### 3.3. Diseño del *Analog Front-End* (AFE) Modular

Para trasladar la arquitectura ideal de cuatro puntas al dominio físico sobre una plataforma digital **Red Pitaya** (DAC de excitación y canales ADC1 y ADC2), el artículo propone una PCB personalizada para alta frecuencia (hasta $1\text{ MHz}$) estructurada en tres etapas funcionales y aislamiento galvánico:

* **Aislamiento y Alimentación:** Convertidor DC-DC aislado (`B0512S`, de $+5\text{ V}$ digitales a $\pm 12\text{ V}$ con foso de aislamiento) seguido de reguladores de baja caída (LDOs a $+9\text{ V}$ y $-9\text{ V}$) referenciados a un plano de masa analógico limpio en estrella (*Clean Star Ground*) con mallas BNC conectadas a GND.
* **Etapa 1 — Inyección de Corriente:** Buffer ultrarrápido `AD845` con acoplamiento de bloqueo DC mediante condensador de $10\text{ }\mu\text{F}$ y resistencia de $10\text{ k}\Omega$ a masa analógica, encargado de forzar la sinusoide AC hacia el terminal `Force+` con independencia de la impedancia de la fuente.
* **Etapa 2 — Lectura de Voltaje Diferencial:** Amplificador de instrumentación `INA111` con entradas FET de alta velocidad, corrientes de polarización del orden de picoamperios y elevado ancho de banda. Mide el voltaje diferencial puro ($V_{tejido}$) entre `Sense+` y `Sense-` minimizando la fuga de corriente parásita y protegiendo el rechazo en modo común (CMRR), con ruta de retorno de polarización (*Bias Return Path*).
* **Etapa 3 — Lectura de Corriente (Super-TIA):** Amplificador de transimpedancia basado en `AD844` con resistencia de realimentación $R_{shunt} = 10\text{ k}\Omega$ y condensador de realimentación $C_f = 2\text{ pF}$. Absorbe la corriente de retorno de `Force-` en una tierra virtual ($0\text{ V}$), entregando a `ADC2` una tensión $V_I$ proporcional a la corriente sin las limitaciones de rango dinámico de los shunts pasivos convencionales.

### 3.4. Estrategia *Autoshunt* (AGC por Hardware)

En tejido congelado, la impedancia ultraelevada atenúa severamente la corriente que retorna por `Force-`. Al circular esta corriente minúscula por una resistencia shunt fija y baja (por ejemplo, $100\text{ }\Omega$), la caída de tensión $V = I \times R_{shunt}$ cae cerca del suelo de ruido térmico o por debajo de la resolución de cuantización del ADC. La estrategia *autoshunt* resuelve este problema actuando como un **Control Automático de Ganancia (AGC)** por hardware: ajusta dinámicamente el valor de la resistencia shunt a lo largo del barrido de frecuencia (con cambios por década visibles en $10^1, 10^2, 10^3, 10^4$ y $10^5\text{ Hz}$), incrementándola en las regiones de corriente débil para amplificar la caída de tensión y llenar óptimamente el rango dinámico del ADC.

### 3.5. Procesamiento de Señal (DRT) y Arquitectura *BiSweep-GRU*

Dado que la respuesta de fase presenta múltiples procesos de relajación solapados, se descartan modelos Cole-Cole simples en favor de un análisis de **Distribución de Tiempos de Relajación (DRT)** resuelto mediante regresión Ridge (regularización de Tikhonov con parámetro $\alpha \approx 10^{-5}$) para separar picos físicos sin amplificar el ruido experimental.

Para la clasificación secuencial sobre los barridos de frecuencia se diseñó la red **BiSweep-GRU** (implementada en los notebooks como `rafaGRU`). Su topología procesa cada secuencia espectral de forma bidireccional y asimétrica:

1. Una capa *Gated Recurrent Unit* (GRU) actúa como codificador directo (*forward encoder*) procesando el barrido en orden original para extraer 8 características temporales.
2. Simultáneamente, la secuencia se invierte matemáticamente y alimenta una segunda capa GRU (*backward encoder*) que extrae otras 8 características complementarias.
3. Ambas salidas se concatenan en un *embedding* de 16 dimensiones antes de la etapa de clasificación final.

---

## 4. Métodos de Calibración y Compensación Evaluados

El cuaderno evalúa y contrasta cuatro niveles de compensación —física, matemática por correlación, de rango dinámico y algorítmica— para determinar cuáles logran recuperar la señal biológica pura.

### 4.1. Aislamiento Topológico (3 Puntas frente a 4 Puntas Kelvin)

En la topología de **3 puntas**, el electrodo negativo comparte la función de inyección y sensado (`Force-/Sense-`), integrando directamente la caída de tensión sobre $R_c \parallel C_p$ y las capacitancias de fuga ($C_{leak}$) en la ruta de medida. En tejido congelado, el colapso de $C_p$ ($10\text{–}200\text{ pF}$) impide compensar el desfase, generando un segundo pico artificial y fases positivas por encima de $500\text{ kHz}$. La arquitectura de **4 puntas (Kelvin)** separa físicamente los canales `Force+`/`Force-` de los canales `Sense+`/`Sense-` mediante voltímetros de alta impedancia, anulando en el modelo ideal el error de contacto.

### 4.2. Estimador por Correlación (Sujeto 0) frente a Correlación Calibrada a 40 Hz (Sujeto 1)

En el análisis de señal y dispersión se evaluaron dos variantes de reconstrucción frente al *Golden Model* teórico (Sujeto 2):

* **Sujeto 0 (Correlación directa):** Estimación directa de módulo y fase mediante correlación sin corrección matemática posterior.
* **Sujeto 1 (Correlación calibrada):** Post-corrección matemática basada en la impedancia de contacto estimada a una frecuencia fija de $40\text{ Hz}$.

Los resultados (Figura 11 del manuscrito y `comparacion_correlacion_vs_calibrada_all_8_subplots_*.png`) demuestran que, cuando existen contactos de alta impedancia ($\sim 50\text{ k}\Omega$) y especialmente bajo dispersión asimétrica, la calibración matemática a $40\text{ Hz}$ no logra corregir la degradación del CMRR en alta frecuencia ($>100\text{ kHz}$), llegando incluso a exhibir errores de fase superiores a los de la correlación directa en la banda de $100\text{ kHz}\text{–}1\text{ MHz}$.

### 4.3. Compensación de Rango Dinámico (*Autoshunt* frente a Shunt Fijo de $100\text{ }\Omega$)

Se contrastó el comportamiento del estimador por correlación en Sujeto 0 usando un shunt fijo de $100\text{ }\Omega$ (*Autoshunt OFF*) frente al ajuste dinámico por décadas (*Autoshunt ON*). Esta compensación demostró ser crítica para la precisión del módulo (que aporta el $28\%$ de la importancia predictiva en Random Forest), mientras que la fase se mantuvo prácticamente invariante y actuó como métrica de consistencia.

### 4.4. Calibración de Umbral de Decisión y Anclaje Espectral en IA

Al operar sobre datos empíricos contaminados de 3 puntas en clasificación binaria (`C0` congelado frente a `NO_C0` descongelado), el modelo *BiSweep-GRU* requirió forzar manualmente un **umbral de decisión conservador** ($0.72$ en el registro de ejecución `rafaGRU_modulo_fase_c0.pdf` y en los borradores IEEE TIM, actualizado a $0.82$ en las versiones finales de *Sensors* `ver7`–`ver9`) para garantizar cero falsos positivos de producto descongelado por seguridad alimentaria, sacrificando la tasa de acierto sobre la clase `C0`. En contraste, sobre datos purificados en 4 puntas no se requiere calibración restrictiva de umbral, y el análisis **SHAP** confirma que la red evita naturalmente la zona distorsionada ($>100\text{ kHz}$) anclándose en el espectro sub-$100\text{ kHz}$ y priorizando las variables de la ruta de voltaje diferencial (`Sense+`/`Sense-`).

---

## 5. Resumen de Métricas Cuantitativas Clave

A continuación se consolidan las métricas numéricas reportadas en las simulaciones, tablas y figuras del manuscrito definitivo (`articulosensors_2026_ver9.pdf`) y en los registros de entrenamiento.

### 5.1. Aceleración Computacional: RNM (`nettype`) frente a Symphony

La comparación temporal detallada (`comparacion_tiempos_nettype_vs_symphony_articulo_timing_plots.png`, Figura 4 del manuscrito) demuestra que la abstracción RNM en SystemVerilog `nettype` reduce drásticamente el tiempo real de cómputo frente a la co-simulación transitoria en Symphony:

| Condición de Degradación | Slowdown Medio (Symphony / `nettype`) | Slowdown Mediano (Symphony / `nettype`) |
| :--- | :--- | :--- |
| Mínima degradación (`k` mínimo) | $138.28\times$ | $139.29\times$ |
| Máxima degradación (`k` máximo) | $140.74\times$ | $141.02\times$ |

En términos globales, el flujo `nettype` alcanza un factor de aceleración superior a **$140\times$** (con picos de hasta $141.02\times$ en mediana) respecto a Symphony, habilitando la síntesis de conjuntos de datos masivos para entrenamiento profundo.

### 5.2. Errores de Módulo y Fase: Experimento Reducido *Autoshunt* (Tablas 1 y 2)

Los experimentos reducidos sobre Sujeto 0 evalúan las medidas extremas de degradación (**Measure 0** como mínima degradación y **Measure 9** como máxima degradación) frente al Golden Model (Sujeto 2). En el dominio puramente digital **`nettype`** (Tabla 1), el efecto principal del *autoshunt* recae sobre el módulo, mientras que la diferencia media absoluta de fase entre *Autoshunt ON* y *OFF* es de solo $0.047^\circ$ (y frente al Golden Model pasa de $0.120^\circ$ con *autoshunt* a $0.126^\circ$ sin él). En el dominio mixto **Symphony** (Tabla 2), desactivar el *autoshunt* provoca un colapso de resolución en Measure 0 que dispara el error a $5882.493\text{ }\Omega$ (con pico máximo directo de $1117203.906\text{ }\Omega$), el cual se corrige hasta $49.395\text{ }\Omega$ al activarlo.

| Dominio | Caso | MAE Directo ($\Omega$) | Max MAE Directo ($\Omega$) | MAE vs Golden: Autoshunt ON ($\Omega$) | MAE vs Golden: Autoshunt OFF ($\Omega$) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `nettype` (Tabla 1) | Global | $12.835$ | $100.781$ | $4.707$ | $15.483$ |
| `nettype` (Tabla 1) | Measure 0 | $17.344$ | $100.781$ | $2.460$ | $18.217$ |
| `nettype` (Tabla 1) | Measure 9 | $8.325$ | $29.688$ | $6.953$ | $12.750$ |
| Symphony (Tabla 2) | Global | $3010.535$ | $1117203.906$ | $40.240$ | $3047.810$ |
| Symphony (Tabla 2) | Measure 0 | $5839.029$ | $1117203.906$ | $49.395$ | $5882.493$ |
| Symphony (Tabla 2) | Measure 9 | $182.042$ | $325.000$ | $31.085$ | $213.127$ |

### 5.3. Desempeño de IA, Importancia de Características y Análisis SHAP

La transición de tres a cuatro puntas transforma tanto la distribución de importancia de características en modelos de árboles como la capacidad de convergencia de la red recurrente:

* **Importancia Relativa en Random Forest (Figura 8):** En **3 puntas**, el modelo exhibe *Shortcut Learning* al concentrar el **$43\%$** ($0.43$) de su peso en la Frecuencia del Pico (contaminada por el Pico 2 del contacto), **$34\%$** ($0.34$) en el Módulo Máximo y solo **$22\%$** ($0.22$) en la Fase del Pico. En **4 puntas**, el peso se equilibra sobre marcadores biológicos reales: **$36\%$** ($0.36$) en Frecuencia del Pico, **$36\%$** ($0.36$) en Fase del Pico y **$28\%$** ($0.28$) en Módulo Máximo.
* **Clasificación Binaria Empírica en 3 Puntas (`BiSweep-GRU`, 184 muestras de atún, 400 ventanas en test):** En el registro `rafaGRU_modulo_fase_c0.pdf` para la ejecución `c0boost_1_0` con umbral conservador de $0.72$, el modelo alcanza una exactitud global (*accuracy*) de **$95.5\%$** ($0.955$), con precisión de $1.000$ y *recall* de $0.775$ en `C0` (62 aciertos, 18 falsos negativos), y precisión de $0.9467$ con *recall* de $1.000$ en `NO_C0` (320 aciertos, 0 falsos positivos). En la figura embebida en los manuscritos (correspondiente a la corrida `c0boost_3_0`, cuyo título interno indica umbral $0.72$ mientras que las versiones `ver7`–`ver9` reportan umbral $0.82$ en texto y pie de figura), la matriz de confusión muestra 58 aciertos y 22 falsos negativos en `C0` frente a 4 falsos positivos y 316 aciertos en `NO_C0`.
* **Cota Teórica Multiclase en 4 Puntas (`BiSweep-GRU`, 5 clases simuladas RK4):** Al entrenarse con los datos purificados de 4 puntas (`rafaGRU_muestras_simuladas.pdf` y Figura 9b), la red converge sin calibración restrictiva logrando **$100\%$ de exactitud** y **F1-score de $1.0$** (matriz diagonal perfecta: 8/8 muestras en cada una de las 5 clases, 0 a 4, alcanzando $1.0000$ en validación desde la época 98 y en entrenamiento desde la época 146).
* **Interpretabilidad SHAP (Sección 3.6):** Confirma cuatro hallazgos clave: (1) el peso predictivo de $K$ se distribuye entre la impedancia reconstruida y las rutas descompuestas; (2) la **ruta de voltaje diferencial** (`Sense+`/`Sense-`) iguala en importancia a la impedancia reconstruida y domina sobre la ruta de corriente (`Force+`/`Force-`); (3) ante dispersión asimétrica, la IA incrementa su dependencia de las variables de **fase** frente a las distorsiones de módulo; y (4) la práctica totalidad de la información predictiva útil se concentra **por debajo de $100\text{ kHz}$**.

### 5.4. Mapa Trazable de Figuras en `articulosensors_2026_ver9.pdf`

La tabla siguiente resume la correspondencia exacta de las 11 figuras de la versión 9 del manuscrito para facilitar la trazabilidad con los archivos gráficos del repositorio.

| Figura (ver9) | Descripción y Resultado Principal Documentado |
| :--- | :--- |
| Figura 1 | Diagrama de flujo metodológico completo en 5 fases (Empírico $\rightarrow$ RK4 $\rightarrow$ RNM/Symphony $\rightarrow$ AFE $\rightarrow$ BiSweep-GRU/SHAP). |
| Figura 2 | Topología convencional de 3 puntas con parásitos de interfaz ($R_{contact} \parallel Q_{contact}$), $C_{leak}$, $L_{mutual}$ e impedancia de entrada. |
| Figura 3 | Topología propuesta de 4 puntas (Kelvin Golden Model) aislando la lectura diferencial de voltaje de las líneas de fuerza. |
| Figura 4 | Comparativa de tiempos `nettype` vs Symphony demostrando la aceleración $>140\times$ ($138.28\times$ a $141.02\times$). |
| Figura 5 | Arquitectura del AFE modular sobre Red Pitaya (B0512S, LDOs $\pm 9\text{ V}$, AD845, INA111, AD844 Super-TIA). |
| Figura 6 | Respuesta en frecuencia (módulo y fase): fase positiva físicamente imposible ($>500\text{ kHz}$) en 3 puntas frente al perfil capacitivo/resistivo del Golden Model. |
| Figura 7 | Comparativa en paralelo de barrido por ácido láctico ($k \in [0.1, 1.0]$, $R_c=1\text{–}5\text{ k}\Omega$ simétrico): (a) 3 puntas enmascara el cambio; (b) 4 puntas aísla el desplazamiento de fase de $8\text{ kHz}$ a $48\text{ kHz}$. |
| Figura 8 | Importancia relativa de características en Random Forest: *Shortcut Learning* en 3 puntas ($43\%$ Pico 2) vs equilibrio biológico en 4 puntas ($36\% / 36\% / 28\%$). |
| Figura 9 | Matrices de confusión de *BiSweep-GRU* en paralelo: (a) 3 puntas empírico binario con umbral manual $0.82$; (b) 4 puntas simulado multiclase (5 clases, $100\%$). |
| Figura 10 | Jerarquía de verificación definitiva (6 vistas): validación cruzada `nettype` vs Symphony con y sin *autoshunt* y recuperación de integridad de señal. |
| Figura 11 | Impacto de la dispersión de contacto en el modelo AFE en paralelo: (a) contactos emparejados ($\sim 50\text{ k}\Omega$) estables; (b) micro-desajuste asimétrico degradando el CMRR del INA111 por encima de $100\text{ kHz}$. |

---

## 6. Limitaciones Identificadas y Trabajo Futuro

El propio manuscrito y la documentación de revisión adjunta delimitan con precisión las fronteras actuales del estudio y los pasos necesarios para su despliegue industrial:

1. **Naturaleza simulada de la cota multiclase en 4 puntas:** Mientras que la evaluación en 3 puntas se sustenta en 184 muestras empíricas reales de atún, la convergencia perfecta del $100\%$ en 5 clases de degradación por ácido láctico con *BiSweep-GRU* en 4 puntas se obtuvo sobre conjuntos de datos deterministas generados por simulación RK4 (Golden Model). La validación empírica directa con muestras biológicas reales medidas mediante el prototipo físico de 4 puntas constituye el siguiente paso indispensable para confirmar estos límites bajo variabilidad biológica real.
2. **Degradación del CMRR en alta frecuencia bajo dispersión asimétrica:** Incluso incorporando el AFE modular con `INA111` y `AD844`, las micro-diferencias asimétricas entre electrodos `Sense+` y `Sense-` con resistencias base del orden de $50\text{ k}\Omega$ (un escenario ya térmicamente relajado frente a los $>1\text{ M}\Omega$ habituales en tejido congelado sin calentar las puntas) saturan el CMRR del amplificador por encima de $100\text{ kHz}$ y generan errores residuales de módulo y fase hacia $1\text{ MHz}$. El acondicionamiento analógico por sí solo no elimina completamente la dispersión extrema en el rango superior de megahercios, lo que hace obligatorio combinar el hardware con el anclaje espectral sub-$100\text{ kHz}$ de la IA.
3. **Caracterización a nivel de componente para el despliegue físico del *autoshunt*:** La comparación entre `nettype` y Symphony revela efectos transitorios analógicos, retardos de inyección y no linealidades en la interfaz que no aparecen en la abstracción digital. Para replicar en hardware real las cotas teóricas validadas en Symphony (MAE global de $40.24\text{ }\Omega$ frente a $4.71\text{ }\Omega$ en `nettype`), se requiere un análisis detallado a nivel de componente que incluya el suelo de ruido térmico, la latencia de conmutación de multiplexores de estado sólido, los tiempos de establecimiento y la dinámica del lazo de control del *autoshunt*.
4. **Estandarización hardware en cadena de frío:** Como conclusión estratégica, el artículo establece que seguir invirtiendo recursos algorítmicos sobre datos adquiridos con sondas de 3 puntas condena a los sistemas de IA a actuar como detectores costosos de la calidad del acoplamiento de los electrodos. El desarrollo futuro en monitorización de cadena de frío y degradación tisular debe pivotar obligatoriamente hacia la estandarización de sondas de 4 puntas acopladas a etapas de acondicionamiento adaptativo.
