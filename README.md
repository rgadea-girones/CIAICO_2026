# CIAICO 2026 - Experiment Reproducibility

This repository contains the source code, Jupyter Notebooks, and Python scripts required to reproduce the experiments presented in the paper.

To ensure reproducibility, the codebase is structured to load data automatically from the local `DATOS/` directory.

## Project Data

The datasets required to run the code are not stored directly in this repository due to their size. They are published in open access on Zenodo:

**Download link (DOI):** [https://doi.org/10.5281/zenodo.21629154](https://doi.org/10.5281/zenodo.21629154)

### Setup Instructions
1. Download the data files from the Zenodo link above.
2. Create a folder named `DATOS` in the root directory of this project (if it does not already exist).
3. Place the downloaded files inside the `DATOS/` folder. The expected files are:
   - `DATA_ML.h5`
   - `datos_simulacion_dataset_k20x11_ina_2adcs_k20x11_ideal_disp.csv`
   - `datos_simulacion_dataset_k20x11_ina_2adcs_k20x11_ideal_disp_parcial.csv`
   - `datos_simulacion_experimento_1000_5K.csv`
   - `datos_simulacion_muestras_gru.csv`

Once the files are placed inside `DATOS/`, all Jupyter Notebooks and Python scripts will be fully operational and load the data automatically.

---

## Directory Structure

The organizational structure of the repository is outlined below:

```text
CIAICO_2026/
│
├── DATOS/                               # Directory containing the datasets downloaded from Zenodo
│   ├── DATA_ML.h5
│   ├── datos_simulacion_dataset_k20x11_ina_2adcs_k20x11_ideal_disp.csv
│   └── (other downloaded files...)
│
├── ANALISIS_SHAP/                       # Output plots and assets from SHAP analysis
│
├── resultados_.../                      # Directories with saved training and simulation results
│   ├── resultados_bigru_c0/
│   ├── resultados_bisweep_gru_c0/
│   ├── resultados_gru_svm/
│   └── (other simulation results...)
│
├── tensorflow_2027_def.yml              # Conda environment configuration file
│
├── leer_datos.py                        # Basic helper script to verify HDF5 data loading
├── entrenar_gru_svm.py                  # Python script for training GRU and SVM models
│
├── Modeling & Experiment Notebooks:
│   ├── bigru_modulo_fase_c0.ipynb                                         # BiGRU model (Module & Phase)
│   ├── bisweep_gru_modulo_fase_c0.ipynb                                   # Bidirectional sweep (Bisweep) with GRU
│   ├── bisweep_gru_modulo_fase_c0_para_articulo.ipynb                    # Version of the notebook tailored for the paper
│   ├── bisweep_gru_muestras_simuladas_experimento1.ipynb                  # Experiment 1 with simulated samples
│   ├── bisweep_gru_muestras_simuladas_experimento2_dispersion_5K.ipynb    # Experiment 2 with 5K dispersion
│   ├── bisweep_gru_muestras_simuladas_experimento2_altas_frecuencias_dispersion_50K.ipynb # Experiment 2 (50K)
│   └── entrenar_gru_svm.ipynb                                             # GRU + SVM training notebook
│
└── Explainability & Visualization Notebooks:
    ├── SHAP_Analysis.ipynb                                                # Feature importance analysis with SHAP
    └── SHAP_XGboost_Analysis.ipynb                                        # SHAP analysis using XGBoost
```

---

## Environment Setup

To recreate the virtual environment with the exact package versions used in the experiments, you can use the `tensorflow_2027_def.yml` file with Anaconda/Conda:

```bash
conda env create -f tensorflow_2027_def.yml
conda activate tensorflow_2027_def
```
