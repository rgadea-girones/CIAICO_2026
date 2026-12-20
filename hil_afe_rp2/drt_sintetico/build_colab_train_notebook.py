"""
Genera el notebook 100% autocontenido de entrenamiento BiSweep-GRU + SHAP para Colab Enterprise:
    hil_afe_rp2/Fase1c_Entrenamiento_BiSweep_GRU_SHAP_DRT_Colab.ipynb

Caracteristicas:
  - 1-clic sin necesidad de subir nada: incrusta `entrenar_bisweep_gru_drt.py`,
    `generador_drt_sintetico.py` y los dos JSON de priors (`v0_4p` y `calibrado_ale`).
  - Tambien detecta automaticamente cualquier `.npz` subido al panel izquierdo (p. ej. futuro YAKE).
  - Entrena BiSweep-GRU (8+8 unidades) en GPU T4 o CPU, audita Shortcut Learning frente a
    resistencia de contacto 4P, calcula importancia espectral (<100 kHz vs >=100 kHz),
    exporta pesos Q8.8 para Red Pitaya y empaqueta todo en un .zip descargable.
"""

import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
NB_PATH = BASE_DIR.parent / "Fase1c_Entrenamiento_BiSweep_GRU_SHAP_DRT_Colab.ipynb"

TRAIN_TXT = (BASE_DIR / "entrenar_bisweep_gru_drt.py").read_text(encoding="utf-8")
GEN_TXT = (BASE_DIR / "generador_drt_sintetico.py").read_text(encoding="utf-8")
PRIORS_V0_TXT = (BASE_DIR / "priors_drt_atun_c0_c1_c2.json").read_text(encoding="utf-8")
PRIORS_ALE_TXT = (BASE_DIR / "priors_drt_atun_c0_c1_c2_calibrado_ale.json").read_text(encoding="utf-8")


def md_cell(text: str) -> dict:
    lines = text.splitlines()
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in lines[:-1]] + [lines[-1]],
    }


def code_cell(code: str) -> dict:
    lines = code.splitlines()
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in lines[:-1]] + [lines[-1]],
    }


CELL_INTRO = """# Proyecto CIAICO — Fase 1c: Entrenamiento `BiSweep-GRU` + Explicabilidad Espectral (`SHAP` / Integrated Gradients)

Notebook **100 % autocontenido** para Colab Enterprise (**GPU Tesla T4** o **CPU**). Totalmente agnóstico a la tarea: hoy entrena sobre `C0`/`C1`/`C2` (3 000 muestras DRT × 100 frecuencias) y mañana sirve sin cambios para cualquier `.npz` de **YAKE**.

### Qué ejecuta cada celda
1. **Celda 1:** Detecta GPU/CPU (`MACHINE_TAG`), opcionalmente instala `shap` (si `USE_PIP_SHAP = True`) y despliega `entrenar_bisweep_gru_drt.py` + `generador_drt_sintetico.py` + ambos JSON de *priors* (`v0_4p` y `calibrado_ale`).
2. **Celda 2:** Si subes uno o varios `.npz` al panel izquierdo, los usa directamente. Si no subes nada, regenera automáticamente en < 0.1 s los **2 datasets de 3 000 muestras** (`v0_4p` limpio 4P y `calibrado_ale` calibrado con `basedatos_ale1140325.hdf`).
3. **Celda 3:** Entrena **`BiSweep-GRU` (8 + 8 unidades)** con Early Stopping, evalúa matriz de confusión, audita ***Shortcut Learning* frente a contactos 4P (`R_sp`)** y calcula la importancia espectral (`< 100 kHz` vs `>= 100 kHz`).
4. **Celda 4:** Muestra las gráficas 2×2 y la tabla comparativa entre escenarios.
5. **Celda 5:** Exporta checkpoints `.pt`, pesos cuantizados **Q8.8** para Red Pitaya, JSONs de métricas y figuras PNG en un único `.zip` descargable."""


CELL_1 = f"""# === CELDA 1: Entorno GPU/CPU y despliegue de scripts + priors ===
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

USE_PIP_SHAP = False  # Cambia a True si quieres instalar `shap` ademas de Integrated Gradients nativo
if USE_PIP_SHAP:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "shap"], check=False)

import torch

cpu_cores = os.cpu_count() or 1
cuda_ok = torch.cuda.is_available()
gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "NONE (solo CPU)"
if cuda_ok:
    short_gpu = gpu_name.replace("NVIDIA ", "").replace("Tesla ", "").replace(" ", "_")
    MACHINE_TAG = f"GPU_{{short_gpu}}_{{cpu_cores}}vCPU"
else:
    MACHINE_TAG = f"CPU_{{cpu_cores}}vCPU"

print("=" * 72)
print(f"Entorno detectado : {{MACHINE_TAG}}")
print(f"Python / PyTorch  : {{platform.python_version()}} / {{torch.__version__}}")
print(f"GPU CUDA          : {{gpu_name}}")
print("=" * 72)

WORK_DIR = Path("ciaico_train_workspace")
DATA_DIR = WORK_DIR / "datasets"
OUT_DIR = WORK_DIR / "resultados"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PY_SRC = {TRAIN_TXT!r}
GEN_PY_SRC = {GEN_TXT!r}
PRIORS_V0_SRC = {PRIORS_V0_TXT!r}
PRIORS_ALE_SRC = {PRIORS_ALE_TXT!r}

(WORK_DIR / "entrenar_bisweep_gru_drt.py").write_text(TRAIN_PY_SRC, encoding="utf-8")
(WORK_DIR / "generador_drt_sintetico.py").write_text(GEN_PY_SRC, encoding="utf-8")
(WORK_DIR / "priors_drt_atun_c0_c1_c2.json").write_text(PRIORS_V0_SRC, encoding="utf-8")
(WORK_DIR / "priors_drt_atun_c0_c1_c2_calibrado_ale.json").write_text(PRIORS_ALE_SRC, encoding="utf-8")

sys.path.insert(0, str(WORK_DIR.resolve()))
import generador_drt_sintetico as gdrt
import entrenar_bisweep_gru_drt as trn

print("Workspace listo en:", WORK_DIR.resolve())
"""


CELL_2 = """# === CELDA 2: Localizar datasets .npz subidos o regenerar los 3 000 muestras (v0_4p y calibrado_ale) ===
uploaded_npz = sorted(Path(".").glob("*.npz"))
DATASETS_TO_RUN = {}

if uploaded_npz:
    print(f"Detectados {len(uploaded_npz)} archivo(s) .npz subidos en la raiz:")
    for p in uploaded_npz:
        DATASETS_TO_RUN[p.stem] = p
        print("  -", p.name)
else:
    print("No hay .npz subidos -> generando ambos datasets de 3 000 muestras (1 000/clase) en memoria/disco...")
    for tag, pfile in [
        ("v0_4p", WORK_DIR / "priors_drt_atun_c0_c1_c2.json"),
        ("calibrado_ale", WORK_DIR / "priors_drt_atun_c0_c1_c2_calibrado_ale.json"),
    ]:
        res = gdrt.run_full_pipeline(
            priors_path=pfile,
            out_dir=DATA_DIR / tag,
            n_per_class=1000,
            n_freqs=100,
            use_gpu=cuda_ok,
            seed=2026,
        )
        DATASETS_TO_RUN[tag] = Path(res["npz_path"])

print("\\nDatasets listos para entrenar:", {k: str(v) for k, v in DATASETS_TO_RUN.items()})
"""


CELL_3 = """# === CELDA 3: Entrenamiento BiSweep-GRU (8+8) + Auditoria Contactos 4P + Explicabilidad ===
FEATURE_MODE = "mag_phase_re_im"  # Opciones: "mag_phase", "mag_phase_re_im", "raw_mag_phase"
EPOCHS = 120
BATCH_SIZE = 64

SUMMARIES = {}
for tag, npz_file in DATASETS_TO_RUN.items():
    print("\\n" + "#" * 76)
    print(f"ESCENARIO: {tag}")
    print("#" * 76)
    SUMMARIES[tag] = trn.train_and_evaluate(
        npz_path=npz_file,
        out_dir=OUT_DIR / tag,
        feature_mode=FEATURE_MODE,
        hidden_dim=8,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        lr=1e-3,
        patience=20,
        seed=42,
    )
"""


CELL_4 = """# === CELDA 4: Tabla comparativa y figuras de convergencia / confusion / SHAP espectral ===
import pandas as pd
from IPython.display import Image, display

rows = []
for tag, s in SUMMARIES.items():
    ca = s.get("contact_shortcut_audit", {})
    ex = s.get("spectral_explainability", {})
    rows.append({
        "Escenario": tag,
        "Test Acc (%)": round(s["test_metrics"]["accuracy"] * 100, 2),
        "Macro-F1 (%)": round(s["test_metrics"]["macro_f1"] * 100, 2),
        "Acc R_sp bajo (%)": round(ca.get("acc_low_contact", 0) * 100, 2),
        "Acc R_sp alto (%)": round(ca.get("acc_high_contact", 0) * 100, 2),
        "Importancia <100 kHz (%)": ex.get("importance_sub_100kHz_pct", 0),
        "Top-3 frec (kHz)": ex.get("top5_freqs_kHz", [])[:3],
        "Tiempo (s)": s["train_time_s"],
    })

display(pd.DataFrame(rows))

for tag in SUMMARIES:
    fig_p = OUT_DIR / tag / "fig_bisweep_gru_resultados_y_shap.png"
    if fig_p.exists():
        print(f"\\n--- Grafica de resultados: {tag} ---")
        display(Image(filename=str(fig_p)))
"""


CELL_5 = """# === CELDA 5: Empaquetar modelos (.pt + pesos Q8.8 Red Pitaya) + figuras + JSON en ZIP ===
import zipfile

(OUT_DIR / f"comparativa_global_{MACHINE_TAG}.json").write_text(
    json.dumps(SUMMARIES, indent=2, ensure_ascii=False), encoding="utf-8"
)

zip_name = Path(f"ciaico_fase1c_bisweep_gru_shap_{MACHINE_TAG}.zip")
with zipfile.ZipFile(zip_name, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for fpath in sorted(OUT_DIR.rglob("*")):
        if fpath.is_file():
            zf.write(fpath, arcname=fpath.relative_to(OUT_DIR))

print("=" * 72)
print(f"ZIP listo para descargar: {zip_name.resolve()} ({zip_name.stat().st_size / 1024:.1f} KB)")
with zipfile.ZipFile(zip_name, "r") as zf:
    for info in zf.infolist():
        print(f"  - {info.filename:54s} ({info.file_size/1024:7.1f} KB)")
print("=" * 72)
print("Recuerda DETENER/ELIMINAR el runtime de Colab Enterprise al terminar.")
"""


def main():
    nb = {
        "cells": [
            md_cell(CELL_INTRO),
            code_cell(CELL_1),
            code_cell(CELL_2),
            code_cell(CELL_3),
            code_cell(CELL_4),
            code_cell(CELL_5),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NB_PATH.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Notebook de entrenamiento generado: {NB_PATH} ({NB_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
