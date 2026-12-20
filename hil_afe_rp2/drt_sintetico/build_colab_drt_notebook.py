"""
Genera el notebook 100% autocontenido para Colab Enterprise (CPU / GPU T4):
    hil_afe_rp2/Fase1b_DRT_Sintetico_C0_C1_C2_Colab.ipynb
Incrusta exactamente priors_drt_atun_c0_c1_c2.json, generador_drt_sintetico.py
y recalibrar_priors_drt_reales.py para garantizar sincronia total.
"""

import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
NB_PATH = BASE_DIR.parent / "Fase1b_DRT_Sintetico_C0_C1_C2_Colab.ipynb"

PRIORS_TXT = (BASE_DIR / "priors_drt_atun_c0_c1_c2.json").read_text(encoding="utf-8")
GEN_TXT = (BASE_DIR / "generador_drt_sintetico.py").read_text(encoding="utf-8")
RECAL_TXT = (BASE_DIR / "recalibrar_priors_drt_reales.py").read_text(encoding="utf-8")


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()[:-1]] + [text.splitlines()[-1]],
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


CELL_INTRO = """# Proyecto CIAICO — Fase 1b: Generador Sintético DRT (`C0`, `C1`, `C2`) + Validación HIL 16 Polos (CPU vs GPU)

Notebook **100 % autocontenido** para Colab Enterprise (CPU o GPU NVIDIA T4). Extiende el generador de Fase 1 del modelo Fricke de 1 polo al **modelo DRT bimodal (Fuoss-Kirkwood Cole-Cole $\\beta_1$ + interfaz hielo $\\beta_2$ + cola $\\alpha$)** desacoplado mediante un fichero JSON editable de *priors*.

### Qué ejecuta cada celda
1. **Celda 1:** Detecta máquina (`CPU` vs `GPU CUDA`), despliega `priors_drt_atun_c0_c1_c2.json`, `generador_drt_sintetico.py` y `recalibrar_priors_drt_reales.py`.
2. **Celda 2 (Opcional):** Si subes `DATA_ML.h5` (Zenodo `10.5281/zenodo.21629154`) o una carpeta `csvs_4p/` al panel izquierdo, recalibra automáticamente los *priors* con filtro `Lin-KK` y $\\lambda$ GCV uniforme. Si no subes nada, continúa con los *priors* provisionales v0.
3. **Celda 3:** Genera **300 muestras (`100 C0 + 100 C1 + 100 C2` × 100 frec)** a través de `AFE_ver06` (Tustin 125 MSPS + autoshunt + contactos 4P + ruido 14b) y ejecuta un benchmark de escalado a **50 000 muestras** en CPU o GPU CUDA.
4. **Celda 4:** Valida la **compresión a 16 polos HIL** (banco compartido Operador Delta 18 bits para Canal V + Canal I en RP#2) y la **inversión DRT (Tikhonov NNLS + GCV)** frente a $\\gamma_{\\text{true}}(\\ln\\tau)$, mostrando las figuras.
5. **Celda 5:** Empaqueta todo (`.npz` PyTorch, `.csv`, `hil_16poles_coeffs_c0_c1_c2.json`, *priors* usados, figuras PNG y `benchmark_<MAQUINA>.json`) en un `.zip` descargable."""


CELL_1 = f"""# === CELDA 1: Deteccion de entorno (CPU vs GPU T4) y despliegue de modulos DRT ===
import json
import os
import platform
from datetime import datetime
from pathlib import Path

cpu_cores = os.cpu_count() or 1
cpu_model = platform.processor() or "desconocido"
if Path("/proc/cpuinfo").exists():
    for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
        if "model name" in line:
            cpu_model = line.split(":", 1)[1].strip()
            break

gpu_name = "NONE (solo CPU)"
cuda_ok = False
torch_ver = "no instalado"
try:
    import torch
    torch_ver = torch.__version__
    cuda_ok = torch.cuda.is_available()
    if cuda_ok:
        gpu_name = torch.cuda.get_device_name(0)
except ImportError:
    pass

if cuda_ok:
    short_gpu = gpu_name.replace("NVIDIA ", "").replace("Tesla ", "").replace(" ", "_")
    MACHINE_TAG = f"GPU_{{short_gpu}}_{{cpu_cores}}vCPU"
else:
    MACHINE_TAG = f"CPU_{{cpu_cores}}vCPU"

print("=" * 72)
print(f"Entorno detectado  : {{MACHINE_TAG}}")
print(f"Python / PyTorch   : {{platform.python_version()}} / {{torch_ver}}")
print(f"CPU                : {{cpu_model}} ({{cpu_cores}} vCPUs)")
print(f"GPU CUDA           : {{gpu_name}}")
print("=" * 72)

WORK_DIR = Path("ciaico_drt_workspace")
EXPORT_DIR = WORK_DIR / "export_zip"
WORK_DIR.mkdir(parents=True, exist_ok=True)
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

PRIORS_JSON_SRC = {PRIORS_TXT!r}
GEN_PY_SRC = {GEN_TXT!r}
RECAL_PY_SRC = {RECAL_TXT!r}

(WORK_DIR / "priors_drt_atun_c0_c1_c2.json").write_text(PRIORS_JSON_SRC, encoding="utf-8")
(WORK_DIR / "generador_drt_sintetico.py").write_text(GEN_PY_SRC, encoding="utf-8")
(WORK_DIR / "recalibrar_priors_drt_reales.py").write_text(RECAL_PY_SRC, encoding="utf-8")

BENCHMARK_LOG = {{
    "timestamp": datetime.now().isoformat(timespec="seconds"),
    "machine_tag": MACHINE_TAG,
    "python": platform.python_version(),
    "pytorch": torch_ver,
    "cpu_model": cpu_model,
    "cpu_cores": cpu_cores,
    "cuda_available": cuda_ok,
    "gpu_name": gpu_name,
    "timings_s": {{}},
}}
print("Modulos DRT desplegados en:", WORK_DIR.resolve())
"""


CELL_2 = """# === CELDA 2 (OPCIONAL): Recalibracion de priors desde *.hdf / DATA_ML.h5 o CSVs 4P ===
# Si subes `basedatos_ale1140325.hdf` (u otro .hdf/.h5) o una carpeta `csvs_4p/` al panel izquierdo,
# esta celda recalibra automaticamente los priors C0/C1/C2 pasando Lin-KK + GCV.
# Si no hay datos reales subidos, usa directamente `priors_drt_atun_c0_c1_c2.json` (v0).
import json
import sys
from pathlib import Path

sys.path.insert(0, str(WORK_DIR.resolve()))
import recalibrar_priors_drt_reales as rec
import generador_drt_sintetico as gdrt

ACTIVE_PRIORS_PATH = WORK_DIR / "priors_drt_atun_c0_c1_c2.json"
STATE_MAP_HDF = {"0": "C0", "2": "C1", "4": "C2"}  # Estados pares congelados en basedatos_ale*.hdf

csv4p_candidate = Path("csvs_4p")
hdf_candidates = sorted(list(Path(".").glob("*.hdf")) + list(Path(".").glob("*.h5")))

if csv4p_candidate.exists() and any(csv4p_candidate.rglob("*.csv")):
    print("Detectados CSVs experimentales 4P -> recalibrando priors en banda completa...")
    sweeps = rec.load_sweeps_from_4p_csv_dir(csv4p_candidate, fmin_hz=100.0, fmax_hz=1_000_000.0)
    updated, rep = rec.calibrate_priors_from_sweeps(
        sweeps, gdrt.load_priors(ACTIVE_PRIORS_PATH),
        max_kk_rms_pct=2.0, status_tag="calibrated_4p_experimental", source_note="csvs_4p/"
    )
    ACTIVE_PRIORS_PATH = WORK_DIR / "priors_drt_atun_c0_c1_c2_calibrado.json"
    ACTIVE_PRIORS_PATH.write_text(json.dumps(updated, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Recalibracion 4P completada:", json.dumps(rep, indent=2))
elif hdf_candidates:
    hdf_file = hdf_candidates[0]
    print(f"Detectado {hdf_file.name} -> recalibrando priors provisionales en [500 Hz, 100 kHz] (map={STATE_MAP_HDF})...")
    sweeps = rec.load_sweeps_from_h5(hdf_file, fmin_hz=500.0, fmax_hz=100_000.0, state_map=STATE_MAP_HDF)
    updated, rep = rec.calibrate_priors_from_sweeps(
        sweeps, gdrt.load_priors(ACTIVE_PRIORS_PATH),
        max_kk_rms_pct=2.5, status_tag=f"provisional_3p_lowfreq_prior_from_{hdf_file.stem}",
        source_note=f"{hdf_file.name} (<100 kHz)"
    )
    ACTIVE_PRIORS_PATH = WORK_DIR / "priors_drt_atun_c0_c1_c2_calibrado.json"
    ACTIVE_PRIORS_PATH.write_text(json.dumps(updated, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Recalibracion provisional <100 kHz completada:", json.dumps(rep, indent=2))
else:
    print("No se detectaron *.hdf/*.h5 ni csvs_4p/ -> usando priors provisionales v0 (Fuoss-Kirkwood + beta1/beta2).")
    rec.run_self_test()

print("Fichero de priors activo:", ACTIVE_PRIORS_PATH)
"""


CELL_3 = """# === CELDA 3: Generacion de 3 000 muestras DRT (1 000/clase) + Benchmark 50 000 muestras (CPU vs GPU) ===
import numpy as np
import pandas as pd

N_EXPORT_PER_CLASS = 1000  # 1 000 x 3 clases = 3 000 muestras listas para entrenar BiSweep-GRU
priors = gdrt.load_priors(ACTIVE_PRIORS_PATH)
FREQS_100 = np.logspace(3, 6, 100)  # 1 kHz - 1 MHz (100 frecuencias log)

# 1) Dataset de entrenamiento: 1 000 muestras por clase (3 000 total)
pop_train = gdrt.sample_drt_population(priors, n_per_class=N_EXPORT_PER_CLASS, seed=2026)
sim_train = gdrt.simulate_drt_through_afe_ver06(pop_train, FREQS_100, priors, use_gpu=cuda_ok, noise_seed=2026)

# 2) Benchmark de escalado masivo: 50 001 muestras DRT (96 nodos tau -> AFE_ver06 Tustin 125 MSPS)
pop_50k = gdrt.sample_drt_population(priors, n_per_class=16_667, seed=2027)
sim_50k = gdrt.simulate_drt_through_afe_ver06(pop_50k, FREQS_100, priors, use_gpu=cuda_ok, noise_seed=2027)

n_tot_train = len(pop_train["class_id"])
BENCHMARK_LOG["priors_status"] = priors["metadata"].get("status", "unknown")
BENCHMARK_LOG["timings_s"][f"drt_afe_{n_tot_train}m_100f_s"] = round(sim_train["elapsed_s"], 5)
BENCHMARK_LOG["timings_s"]["drt_afe_50001m_100f_s"] = round(sim_50k["elapsed_s"], 4)

print(f"[Backend: {sim_train['backend']}]")
print(f"   {n_tot_train:5d} muestras DRT x 100 frec : {sim_train['elapsed_s']*1e3:7.2f} ms ({n_tot_train/sim_train['elapsed_s']:,.0f} muestras/s)")
print(f"  50 001 muestras DRT x 100 frec : {sim_50k['elapsed_s']:7.3f} s  ({50001/sim_50k['elapsed_s']:,.0f} muestras/s)")
"""


CELL_4 = """# === CELDA 4: Validacion completa (HIL 16 polos compartido + Inversion DRT GCV) y graficas ===
import time
from IPython.display import Image, display

t0 = time.perf_counter()
res_pipe = gdrt.run_full_pipeline(
    priors_path=ACTIVE_PRIORS_PATH,
    out_dir=EXPORT_DIR,
    n_per_class=N_EXPORT_PER_CLASS,
    n_freqs=100,
    use_gpu=cuda_ok,
    seed=2026,
)
BENCHMARK_LOG["timings_s"]["pipeline_completo_hil16_gcv_s"] = round(time.perf_counter() - t0, 3)

display(Image(filename=res_pipe["fig_path"]))
df_bench = pd.DataFrame([{"Prueba": k, "Tiempo (s)": v} for k, v in BENCHMARK_LOG["timings_s"].items()])
display(df_bench)
"""


CELL_5 = """# === CELDA 5: Exportacion CSV muestra (300m) + NPZ completo (3 000m) + priors + ZIP descargable ===
import shutil
import zipfile

# Guardar CSV de inspeccion compacto (100 muestras/clase = 300 muestras; el dataset completo de 3 000 va en .npz)
task_name = str(priors["metadata"].get("task_name", "drt")).strip()
id_to_cls = {int(v["class_id"]): k for k, v in priors["classes"].items()}
rows = []
for cid, cname in id_to_cls.items():
    idxs_cls = np.where(pop_train["class_id"] == cid)[0][:100]
    for i in idxs_cls:
        for j, f_hz in enumerate(FREQS_100):
            z = sim_train["Z_meas"][i, j]
            zi = sim_train["Z_ideal"][i, j]
            rows.append({
                "sample_id": int(i),
                "cycle_class": cname,
                "class_id": cid,
                "freq_Hz": round(float(f_hz), 3),
                "shunt_ohm": float(sim_train["shunt_ohm"][i, j]),
                "Z_re_Ohm": round(float(z.real), 4),
                "Z_im_Ohm": round(float(z.imag), 4),
                "Z_mag_Ohm": round(float(abs(z)), 4),
                "Z_phase_deg": round(float(np.degrees(np.angle(z))), 4),
                "Z_ideal_mag_Ohm": round(float(abs(zi)), 4),
                "R_inf_true": round(float(pop_train["R_inf"][i]), 2),
                "b1_dR_true": round(float(pop_train["b1_dR"][i]), 2),
                "b1_alpha_true": round(float(pop_train["b1_alpha"][i]), 4),
            })
pd.DataFrame(rows).to_csv(EXPORT_DIR / f"muestra_inspeccion_drt_{task_name}_300m_100f.csv", index=False)

shutil.copy2(ACTIVE_PRIORS_PATH, EXPORT_DIR / "priors_drt_usados.json")
(EXPORT_DIR / f"benchmark_drt_{task_name}_{MACHINE_TAG}.json").write_text(
    json.dumps(BENCHMARK_LOG, indent=2, ensure_ascii=False), encoding="utf-8"
)

zip_name = Path(f"ciaico_fase1b_drt_{task_name}_{n_tot_train}m_{MACHINE_TAG}.zip")
with zipfile.ZipFile(zip_name, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for fpath in sorted(EXPORT_DIR.rglob("*")):
        if fpath.is_file():
            zf.write(fpath, arcname=fpath.relative_to(EXPORT_DIR))

print("=" * 72)
print(f"ZIP DRT listo para descargar: {zip_name.resolve()} ({zip_name.stat().st_size / 1024:.1f} KB)")
with zipfile.ZipFile(zip_name, "r") as zf:
    for info in zf.infolist():
        print(f"  - {info.filename:48s} ({info.file_size/1024:7.1f} KB)")
print("=" * 72)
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
    print(f"Notebook Colab Enterprise generado: {NB_PATH} ({NB_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
