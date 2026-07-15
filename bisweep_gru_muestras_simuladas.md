# BiSweep-GRU para muestras simuladas

Este notebook implementa la arquitectura `BiSweep-GRU`.

## Idea del modelo
- una `GRU` normal procesa la secuencia en el orden original y produce 8 features
- otra `GRU` normal procesa la misma secuencia al revés y produce otras 8 features
- ambas salidas se concatenan para formar un embedding final de 16 features

## Objetivo
Distinguir 5 clases diferentes de la variable `medida` para el `sujeto == 0` usando `modulo`, `fase`, `fase_a` y `fase_b`.



```python
 from __future__ import annotations

import os
# Desactivar logs de información y operaciones oneDNN de TensorFlow
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import json
import unicodedata
from pathlib import Path
from typing import Iterable

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import tensorflow as tf
from tensorflow import keras
```


```python
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATA_PATH = Path('datos_simulacion_muestras_gru.csv')
OUTPUT_DIR = Path('resultados_bisweep_gru_muestras_simuladas')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEQ_LEN = 200 # según indicado por la cantidad de secuencias y frecuencias
TEST_SIZE = 0.20
VAL_SIZE = 0.20
BATCH_SIZE = 32
EPOCHS = 150
PATIENCE = 20
FORWARD_DIM = 8
BACKWARD_DIM = 8

FEATURE_NAMES = ['modulo', 'fase', 'fase_a', 'fase_b']
TARGET_COL = 'clase'
```


```python
def load_and_filter_data(data_path: Path) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    # Filtrar solo secuencias del sujeto 0
    df = df[df['sujeto'] == 0].copy()
    return df

def build_sequences(
    df: pd.DataFrame,
    feature_names: list[str],
    target_col: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Asumiendo que las secuencias están agrupadas por clase y medida para este sujeto
    work = df[['medida', target_col, 'frecuencia'] + feature_names].copy()
    work = work.dropna()
    work = work.sort_values(['medida', target_col, 'frecuencia'])

    sequences = []
    labels = []
    medida_ids = []

    grouped = work.groupby(['medida', target_col], sort=False)
    for (medida_value, target_value), group in grouped:
        sequence = group[feature_names].to_numpy(dtype=np.float32)
        sequences.append(sequence)
        labels.append(target_value)
        medida_ids.append(medida_value)

    print(f'Secuencias válidas extraídas: {len(sequences)}')

    return (
        np.asarray(sequences, dtype=np.float32),
        np.asarray(labels),
        np.asarray(medida_ids),
    )

def split_data(
    X: np.ndarray,
    y: np.ndarray,
    medida_ids: np.ndarray,
    test_size: float,
    val_size: float,
    random_state: int,
) -> tuple[np.ndarray, ...]:
    # Separación simple estratificada por la clase a predecir
    X_train_val, X_test, y_train_val, y_test, med_train_val, med_test = train_test_split(
        X, y, medida_ids,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    
    relative_val_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val, med_train, med_val = train_test_split(
        X_train_val, y_train_val, med_train_val,
        test_size=relative_val_size,
        random_state=random_state,
        stratify=y_train_val
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def scale_sequences(X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray):
    scaler = StandardScaler()
    n_features = X_train.shape[-1]
    X_train_scaled = scaler.fit_transform(X_train.reshape(-1, n_features)).reshape(X_train.shape)
    X_val_scaled = scaler.transform(X_val.reshape(-1, n_features)).reshape(X_val.shape)
    X_test_scaled = scaler.transform(X_test.reshape(-1, n_features)).reshape(X_test.shape)
    return X_train_scaled, X_val_scaled, X_test_scaled, scaler

def build_bisweep_gru_model(seq_len: int, n_features: int, n_classes: int) -> keras.Model:
    inputs = keras.Input(shape=(seq_len, n_features), name='sequence')

    forward_features = keras.layers.GRU(FORWARD_DIM, name='forward_encoder')(inputs)

    reversed_sequence = keras.layers.Lambda(
        lambda x: tf.reverse(x, axis=[1]),
        name='reverse_sequence',
    )(inputs)
    backward_features = keras.layers.GRU(BACKWARD_DIM, name='backward_encoder')(reversed_sequence)

    merged = keras.layers.Concatenate(name='rafa_embedding')([forward_features, backward_features])
    merged = keras.layers.Dense(16, activation='tanh', name='dense_intermedia')(merged)
    merged = keras.layers.Dropout(0.25, name='dropout')(merged)
    outputs = keras.layers.Dense(n_classes, activation='softmax', name='classifier')(merged)

    model = keras.Model(inputs=inputs, outputs=outputs, name='BiSweep-GRU_classifier')
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )
    return model

def get_report(y_true: np.ndarray, y_pred: np.ndarray, label_encoder: LabelEncoder) -> dict[str, object]:
    return classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(label_encoder.classes_)),
        target_names=label_encoder.classes_.astype(str),
        zero_division=0,
        output_dict=True,
    )

def plot_training_curves(history: keras.callbacks.History, title_suffix: str = '') -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history['loss'], label='train')
    axes[0].plot(history.history['val_loss'], label='validación')
    axes[0].set_title(f'Pérdida {title_suffix}'.strip())
    axes[0].set_xlabel('Época')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history['accuracy'], label='train')
    axes[1].plot(history.history['val_accuracy'], label='validación')
    axes[1].set_title(f'Accuracy {title_suffix}'.strip())
    axes[1].set_xlabel('Época')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    plt.show()

def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, class_names: np.ndarray, title: str) -> list[list[int]]:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 6))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names).plot(
        ax=ax, cmap='Blues', colorbar=False, values_format='d'
    )
    ax.set_title(title)
    fig.tight_layout()
    plt.show()
    return cm.tolist()
```


```python
print(f'Cargando datos desde: {DATA_PATH.resolve()}')
df = load_and_filter_data(DATA_PATH)
print(f'Forma tras filtrar sujeto==0: {df.shape}')

X, y_raw, medida_ids = build_sequences(
    df=df,
    feature_names=FEATURE_NAMES,
    target_col=TARGET_COL
)

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y_raw)
print('Clases detectadas:', label_encoder.classes_)

X_train, X_val, X_test, y_train, y_val, y_test = split_data(
    X=X,
    y=y,
    medida_ids=medida_ids,
    test_size=TEST_SIZE,
    val_size=VAL_SIZE,
    random_state=SEED,
)

print(f'Train: {len(X_train)} secuencias')
print(f'Val:   {len(X_val)} secuencias')
print(f'Test:  {len(X_test)} secuencias')

X_train, X_val, X_test, scaler = scale_sequences(X_train, X_val, X_test)
joblib.dump(scaler, OUTPUT_DIR / 'sequence_scaler_bisweep_gru_simuladas.joblib')
```

    Cargando datos desde: D:\Tesis_alejandra\datos_Pedro\datos_simulacion_muestras_gru.csv
    Forma tras filtrar sujeto==0: (45000, 10)
    Secuencias válidas extraídas: 200
    Clases detectadas: [0 1 2 3 4]
    Train: 120 secuencias
    Val:   40 secuencias
    Test:  40 secuencias
    




    ['resultados_bisweep_gru_muestras_simuladas\\sequence_scaler_bisweep_gru_simuladas.joblib']




```python
run_name = "bisweep_gru_muestras_simuladas"
print('\n' + '=' * 90)
print(f'Entrenando experimento: {run_name}')
print('=' * 90)

model = build_bisweep_gru_model(
    seq_len=X_train.shape[1],
    n_features=X_train.shape[2],
    n_classes=len(label_encoder.classes_),
)

callbacks = [
    keras.callbacks.EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=8, min_lr=1e-5),
    keras.callbacks.ModelCheckpoint(
        filepath=str(OUTPUT_DIR / f'{run_name}.keras'),
        monitor='val_loss',
        save_best_only=True,
    ),
]

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1,
)

plot_training_curves(history, title_suffix=f'({run_name})')

val_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)
test_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

val_report = get_report(y_val, val_pred, label_encoder)
test_report = get_report(y_test, test_pred, label_encoder)

trained_model_info = {
    'model': model,
    'history': history,
    'val_report': val_report,
    'test_report': test_report,
    'val_pred': val_pred,
    'test_pred': test_pred,
}

```

    
    ==========================================================================================
    Entrenando experimento: bisweep_gru_muestras_simuladas
    ==========================================================================================
    WARNING:tensorflow:From c:\Users\rgadea\AppData\Local\miniconda3\envs\yakepyside6\Lib\site-packages\keras\src\backend\tensorflow\core.py:232: The name tf.placeholder is deprecated. Please use tf.compat.v1.placeholder instead.
    
    Epoch 1/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 261ms/step - accuracy: 0.1750 - loss: 1.7511 - val_accuracy: 0.1750 - val_loss: 1.7040 - learning_rate: 0.0010
    Epoch 2/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 89ms/step - accuracy: 0.2333 - loss: 1.7752 - val_accuracy: 0.1750 - val_loss: 1.6813 - learning_rate: 0.0010
    Epoch 3/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 100ms/step - accuracy: 0.2083 - loss: 1.7141 - val_accuracy: 0.2000 - val_loss: 1.6639 - learning_rate: 0.0010
    Epoch 4/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 111ms/step - accuracy: 0.2500 - loss: 1.6776 - val_accuracy: 0.2500 - val_loss: 1.6495 - learning_rate: 0.0010
    Epoch 5/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 122ms/step - accuracy: 0.1750 - loss: 1.7046 - val_accuracy: 0.2250 - val_loss: 1.6381 - learning_rate: 0.0010
    Epoch 6/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 99ms/step - accuracy: 0.1833 - loss: 1.6838 - val_accuracy: 0.2500 - val_loss: 1.6292 - learning_rate: 0.0010
    Epoch 7/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 109ms/step - accuracy: 0.1917 - loss: 1.6675 - val_accuracy: 0.2750 - val_loss: 1.6219 - learning_rate: 0.0010
    Epoch 8/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 103ms/step - accuracy: 0.2000 - loss: 1.6856 - val_accuracy: 0.2750 - val_loss: 1.6158 - learning_rate: 0.0010
    Epoch 9/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 122ms/step - accuracy: 0.1833 - loss: 1.6238 - val_accuracy: 0.2500 - val_loss: 1.6101 - learning_rate: 0.0010
    Epoch 10/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 98ms/step - accuracy: 0.2750 - loss: 1.5947 - val_accuracy: 0.2500 - val_loss: 1.6044 - learning_rate: 0.0010
    Epoch 11/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 88ms/step - accuracy: 0.2167 - loss: 1.6618 - val_accuracy: 0.2250 - val_loss: 1.5991 - learning_rate: 0.0010
    Epoch 12/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 87ms/step - accuracy: 0.2167 - loss: 1.6465 - val_accuracy: 0.2750 - val_loss: 1.5940 - learning_rate: 0.0010
    Epoch 13/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 86ms/step - accuracy: 0.2833 - loss: 1.5918 - val_accuracy: 0.2750 - val_loss: 1.5888 - learning_rate: 0.0010
    Epoch 14/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 90ms/step - accuracy: 0.2250 - loss: 1.6186 - val_accuracy: 0.3250 - val_loss: 1.5836 - learning_rate: 0.0010
    Epoch 15/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 84ms/step - accuracy: 0.2583 - loss: 1.6172 - val_accuracy: 0.3250 - val_loss: 1.5782 - learning_rate: 0.0010
    Epoch 16/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 94ms/step - accuracy: 0.3167 - loss: 1.5979 - val_accuracy: 0.3250 - val_loss: 1.5725 - learning_rate: 0.0010
    Epoch 17/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 92ms/step - accuracy: 0.2667 - loss: 1.5716 - val_accuracy: 0.3250 - val_loss: 1.5664 - learning_rate: 0.0010
    Epoch 18/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 91ms/step - accuracy: 0.3167 - loss: 1.5600 - val_accuracy: 0.3750 - val_loss: 1.5597 - learning_rate: 0.0010
    Epoch 19/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 90ms/step - accuracy: 0.2500 - loss: 1.5981 - val_accuracy: 0.3500 - val_loss: 1.5523 - learning_rate: 0.0010
    Epoch 20/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 92ms/step - accuracy: 0.2500 - loss: 1.5874 - val_accuracy: 0.3750 - val_loss: 1.5443 - learning_rate: 0.0010
    Epoch 21/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 91ms/step - accuracy: 0.3583 - loss: 1.5245 - val_accuracy: 0.4000 - val_loss: 1.5355 - learning_rate: 0.0010
    Epoch 22/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 89ms/step - accuracy: 0.3750 - loss: 1.4903 - val_accuracy: 0.4000 - val_loss: 1.5257 - learning_rate: 0.0010
    Epoch 23/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 99ms/step - accuracy: 0.2833 - loss: 1.5094 - val_accuracy: 0.4250 - val_loss: 1.5152 - learning_rate: 0.0010
    Epoch 24/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 105ms/step - accuracy: 0.3083 - loss: 1.5236 - val_accuracy: 0.4500 - val_loss: 1.5038 - learning_rate: 0.0010
    Epoch 25/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 92ms/step - accuracy: 0.3250 - loss: 1.5294 - val_accuracy: 0.4500 - val_loss: 1.4906 - learning_rate: 0.0010
    Epoch 26/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 90ms/step - accuracy: 0.4000 - loss: 1.4649 - val_accuracy: 0.4500 - val_loss: 1.4756 - learning_rate: 0.0010
    Epoch 27/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 94ms/step - accuracy: 0.3333 - loss: 1.4752 - val_accuracy: 0.5250 - val_loss: 1.4591 - learning_rate: 0.0010
    Epoch 28/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 96ms/step - accuracy: 0.4000 - loss: 1.4581 - val_accuracy: 0.5000 - val_loss: 1.4412 - learning_rate: 0.0010
    Epoch 29/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 87ms/step - accuracy: 0.4417 - loss: 1.4110 - val_accuracy: 0.5000 - val_loss: 1.4213 - learning_rate: 0.0010
    Epoch 30/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 113ms/step - accuracy: 0.3750 - loss: 1.4314 - val_accuracy: 0.4250 - val_loss: 1.3994 - learning_rate: 0.0010
    Epoch 31/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 84ms/step - accuracy: 0.4000 - loss: 1.4252 - val_accuracy: 0.4000 - val_loss: 1.3754 - learning_rate: 0.0010
    Epoch 32/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 87ms/step - accuracy: 0.3917 - loss: 1.3919 - val_accuracy: 0.4000 - val_loss: 1.3495 - learning_rate: 0.0010
    Epoch 33/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 110ms/step - accuracy: 0.4000 - loss: 1.3500 - val_accuracy: 0.4000 - val_loss: 1.3225 - learning_rate: 0.0010
    Epoch 34/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 99ms/step - accuracy: 0.4750 - loss: 1.3146 - val_accuracy: 0.4000 - val_loss: 1.2944 - learning_rate: 0.0010
    Epoch 35/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 93ms/step - accuracy: 0.4417 - loss: 1.3166 - val_accuracy: 0.4500 - val_loss: 1.2650 - learning_rate: 0.0010
    Epoch 36/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 89ms/step - accuracy: 0.4250 - loss: 1.3084 - val_accuracy: 0.4500 - val_loss: 1.2350 - learning_rate: 0.0010
    Epoch 37/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 93ms/step - accuracy: 0.4833 - loss: 1.2310 - val_accuracy: 0.4750 - val_loss: 1.2042 - learning_rate: 0.0010
    Epoch 38/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 89ms/step - accuracy: 0.5500 - loss: 1.1861 - val_accuracy: 0.4750 - val_loss: 1.1731 - learning_rate: 0.0010
    Epoch 39/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 88ms/step - accuracy: 0.4917 - loss: 1.1694 - val_accuracy: 0.4750 - val_loss: 1.1430 - learning_rate: 0.0010
    Epoch 40/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 83ms/step - accuracy: 0.4500 - loss: 1.1447 - val_accuracy: 0.4750 - val_loss: 1.1144 - learning_rate: 0.0010
    Epoch 41/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 82ms/step - accuracy: 0.4833 - loss: 1.1287 - val_accuracy: 0.4750 - val_loss: 1.0872 - learning_rate: 0.0010
    Epoch 42/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 91ms/step - accuracy: 0.4667 - loss: 1.0859 - val_accuracy: 0.4750 - val_loss: 1.0616 - learning_rate: 0.0010
    Epoch 43/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 94ms/step - accuracy: 0.4667 - loss: 1.0512 - val_accuracy: 0.4750 - val_loss: 1.0389 - learning_rate: 0.0010
    Epoch 44/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 92ms/step - accuracy: 0.5417 - loss: 1.0125 - val_accuracy: 0.4750 - val_loss: 1.0194 - learning_rate: 0.0010
    Epoch 45/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 91ms/step - accuracy: 0.5167 - loss: 1.0132 - val_accuracy: 0.4750 - val_loss: 1.0019 - learning_rate: 0.0010
    Epoch 46/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 83ms/step - accuracy: 0.4167 - loss: 1.0597 - val_accuracy: 0.4500 - val_loss: 0.9861 - learning_rate: 0.0010
    Epoch 47/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 87ms/step - accuracy: 0.5083 - loss: 0.9924 - val_accuracy: 0.4500 - val_loss: 0.9713 - learning_rate: 0.0010
    Epoch 48/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 85ms/step - accuracy: 0.4667 - loss: 0.9829 - val_accuracy: 0.4500 - val_loss: 0.9580 - learning_rate: 0.0010
    Epoch 49/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 87ms/step - accuracy: 0.4417 - loss: 0.9798 - val_accuracy: 0.5750 - val_loss: 0.9460 - learning_rate: 0.0010
    Epoch 50/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 97ms/step - accuracy: 0.5000 - loss: 0.9885 - val_accuracy: 0.6250 - val_loss: 0.9347 - learning_rate: 0.0010
    Epoch 51/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 83ms/step - accuracy: 0.5333 - loss: 0.9434 - val_accuracy: 0.7000 - val_loss: 0.9240 - learning_rate: 0.0010
    Epoch 52/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 94ms/step - accuracy: 0.5333 - loss: 0.9304 - val_accuracy: 0.7500 - val_loss: 0.9134 - learning_rate: 0.0010
    Epoch 53/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 86ms/step - accuracy: 0.5667 - loss: 0.9107 - val_accuracy: 0.7000 - val_loss: 0.9023 - learning_rate: 0.0010
    Epoch 54/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 85ms/step - accuracy: 0.6583 - loss: 0.8899 - val_accuracy: 0.7000 - val_loss: 0.8910 - learning_rate: 0.0010
    Epoch 55/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 79ms/step - accuracy: 0.6500 - loss: 0.8630 - val_accuracy: 0.7250 - val_loss: 0.8796 - learning_rate: 0.0010
    Epoch 56/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 89ms/step - accuracy: 0.6667 - loss: 0.8622 - val_accuracy: 0.7500 - val_loss: 0.8677 - learning_rate: 0.0010
    Epoch 57/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 92ms/step - accuracy: 0.5500 - loss: 0.8949 - val_accuracy: 0.7750 - val_loss: 0.8556 - learning_rate: 0.0010
    Epoch 58/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 92ms/step - accuracy: 0.5750 - loss: 0.8810 - val_accuracy: 0.8000 - val_loss: 0.8424 - learning_rate: 0.0010
    Epoch 59/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 91ms/step - accuracy: 0.6000 - loss: 0.8596 - val_accuracy: 0.8000 - val_loss: 0.8288 - learning_rate: 0.0010
    Epoch 60/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 98ms/step - accuracy: 0.6083 - loss: 0.8497 - val_accuracy: 0.8000 - val_loss: 0.8150 - learning_rate: 0.0010
    Epoch 61/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 95ms/step - accuracy: 0.6250 - loss: 0.8662 - val_accuracy: 0.7750 - val_loss: 0.8010 - learning_rate: 0.0010
    Epoch 62/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 89ms/step - accuracy: 0.6417 - loss: 0.8768 - val_accuracy: 0.8000 - val_loss: 0.7864 - learning_rate: 0.0010
    Epoch 63/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 89ms/step - accuracy: 0.6833 - loss: 0.7962 - val_accuracy: 0.7750 - val_loss: 0.7721 - learning_rate: 0.0010
    Epoch 64/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 90ms/step - accuracy: 0.7333 - loss: 0.7915 - val_accuracy: 0.8250 - val_loss: 0.7587 - learning_rate: 0.0010
    Epoch 65/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 88ms/step - accuracy: 0.7333 - loss: 0.7737 - val_accuracy: 0.8250 - val_loss: 0.7447 - learning_rate: 0.0010
    Epoch 66/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 85ms/step - accuracy: 0.7667 - loss: 0.7508 - val_accuracy: 0.8250 - val_loss: 0.7295 - learning_rate: 0.0010
    Epoch 67/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 85ms/step - accuracy: 0.7167 - loss: 0.7679 - val_accuracy: 0.8250 - val_loss: 0.7156 - learning_rate: 0.0010
    Epoch 68/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 95ms/step - accuracy: 0.7333 - loss: 0.7440 - val_accuracy: 0.8500 - val_loss: 0.7020 - learning_rate: 0.0010
    Epoch 69/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 95ms/step - accuracy: 0.7333 - loss: 0.7171 - val_accuracy: 0.8500 - val_loss: 0.6880 - learning_rate: 0.0010
    Epoch 70/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 84ms/step - accuracy: 0.7500 - loss: 0.6979 - val_accuracy: 0.8500 - val_loss: 0.6745 - learning_rate: 0.0010
    Epoch 71/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 89ms/step - accuracy: 0.7417 - loss: 0.7463 - val_accuracy: 0.8750 - val_loss: 0.6617 - learning_rate: 0.0010
    Epoch 72/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 88ms/step - accuracy: 0.7583 - loss: 0.6922 - val_accuracy: 0.8500 - val_loss: 0.6504 - learning_rate: 0.0010
    Epoch 73/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 87ms/step - accuracy: 0.7583 - loss: 0.7095 - val_accuracy: 0.8750 - val_loss: 0.6399 - learning_rate: 0.0010
    Epoch 74/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 87ms/step - accuracy: 0.8417 - loss: 0.6456 - val_accuracy: 0.8750 - val_loss: 0.6286 - learning_rate: 0.0010
    Epoch 75/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 89ms/step - accuracy: 0.7750 - loss: 0.6635 - val_accuracy: 0.8750 - val_loss: 0.6167 - learning_rate: 0.0010
    Epoch 76/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 89ms/step - accuracy: 0.8250 - loss: 0.6195 - val_accuracy: 0.9000 - val_loss: 0.6077 - learning_rate: 0.0010
    Epoch 77/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 89ms/step - accuracy: 0.8000 - loss: 0.6370 - val_accuracy: 0.9500 - val_loss: 0.5992 - learning_rate: 0.0010
    Epoch 78/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 84ms/step - accuracy: 0.7750 - loss: 0.6159 - val_accuracy: 0.9000 - val_loss: 0.5890 - learning_rate: 0.0010
    Epoch 79/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 87ms/step - accuracy: 0.8083 - loss: 0.6241 - val_accuracy: 0.9500 - val_loss: 0.5786 - learning_rate: 0.0010
    Epoch 80/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 94ms/step - accuracy: 0.8083 - loss: 0.5838 - val_accuracy: 0.9500 - val_loss: 0.5720 - learning_rate: 0.0010
    Epoch 81/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 97ms/step - accuracy: 0.8083 - loss: 0.5997 - val_accuracy: 0.9500 - val_loss: 0.5614 - learning_rate: 0.0010
    Epoch 82/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 95ms/step - accuracy: 0.8417 - loss: 0.5691 - val_accuracy: 0.9500 - val_loss: 0.5544 - learning_rate: 0.0010
    Epoch 83/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 108ms/step - accuracy: 0.8333 - loss: 0.5853 - val_accuracy: 0.9000 - val_loss: 0.5526 - learning_rate: 0.0010
    Epoch 84/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 88ms/step - accuracy: 0.8167 - loss: 0.5861 - val_accuracy: 0.9500 - val_loss: 0.5392 - learning_rate: 0.0010
    Epoch 85/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 91ms/step - accuracy: 0.8167 - loss: 0.5801 - val_accuracy: 0.9750 - val_loss: 0.5304 - learning_rate: 0.0010
    Epoch 86/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 92ms/step - accuracy: 0.8667 - loss: 0.5315 - val_accuracy: 0.9500 - val_loss: 0.5270 - learning_rate: 0.0010
    Epoch 87/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 96ms/step - accuracy: 0.8083 - loss: 0.5465 - val_accuracy: 0.9250 - val_loss: 0.5173 - learning_rate: 0.0010
    Epoch 88/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 94ms/step - accuracy: 0.8417 - loss: 0.5590 - val_accuracy: 0.9250 - val_loss: 0.5082 - learning_rate: 0.0010
    Epoch 89/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 83ms/step - accuracy: 0.8917 - loss: 0.5198 - val_accuracy: 0.9500 - val_loss: 0.5034 - learning_rate: 0.0010
    Epoch 90/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 90ms/step - accuracy: 0.8417 - loss: 0.5271 - val_accuracy: 0.9750 - val_loss: 0.4909 - learning_rate: 0.0010
    Epoch 91/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 88ms/step - accuracy: 0.9083 - loss: 0.5034 - val_accuracy: 1.0000 - val_loss: 0.4846 - learning_rate: 0.0010
    Epoch 92/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 75ms/step - accuracy: 0.8333 - loss: 0.5256 - val_accuracy: 1.0000 - val_loss: 0.4851 - learning_rate: 0.0010
    Epoch 93/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 103ms/step - accuracy: 0.8667 - loss: 0.5224 - val_accuracy: 1.0000 - val_loss: 0.4662 - learning_rate: 0.0010
    Epoch 94/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 94ms/step - accuracy: 0.8583 - loss: 0.5012 - val_accuracy: 1.0000 - val_loss: 0.4616 - learning_rate: 0.0010
    Epoch 95/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 91ms/step - accuracy: 0.8500 - loss: 0.5403 - val_accuracy: 1.0000 - val_loss: 0.4502 - learning_rate: 0.0010
    Epoch 96/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 97ms/step - accuracy: 0.9000 - loss: 0.4733 - val_accuracy: 1.0000 - val_loss: 0.4445 - learning_rate: 0.0010
    Epoch 97/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 89ms/step - accuracy: 0.8667 - loss: 0.4609 - val_accuracy: 1.0000 - val_loss: 0.4353 - learning_rate: 0.0010
    Epoch 98/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 89ms/step - accuracy: 0.8917 - loss: 0.4743 - val_accuracy: 1.0000 - val_loss: 0.4253 - learning_rate: 0.0010
    Epoch 99/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 82ms/step - accuracy: 0.9417 - loss: 0.4640 - val_accuracy: 1.0000 - val_loss: 0.4177 - learning_rate: 0.0010
    Epoch 100/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 86ms/step - accuracy: 0.9500 - loss: 0.4511 - val_accuracy: 1.0000 - val_loss: 0.4098 - learning_rate: 0.0010
    Epoch 101/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 91ms/step - accuracy: 0.9333 - loss: 0.4557 - val_accuracy: 1.0000 - val_loss: 0.3999 - learning_rate: 0.0010
    Epoch 102/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 90ms/step - accuracy: 0.9000 - loss: 0.4507 - val_accuracy: 1.0000 - val_loss: 0.3987 - learning_rate: 0.0010
    Epoch 103/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 96ms/step - accuracy: 0.9417 - loss: 0.4289 - val_accuracy: 1.0000 - val_loss: 0.3834 - learning_rate: 0.0010
    Epoch 104/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 113ms/step - accuracy: 0.9250 - loss: 0.4229 - val_accuracy: 1.0000 - val_loss: 0.3748 - learning_rate: 0.0010
    Epoch 105/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 72ms/step - accuracy: 0.9583 - loss: 0.4035 - val_accuracy: 1.0000 - val_loss: 0.3765 - learning_rate: 0.0010
    Epoch 106/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 92ms/step - accuracy: 0.9250 - loss: 0.4279 - val_accuracy: 1.0000 - val_loss: 0.3599 - learning_rate: 0.0010
    Epoch 107/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 102ms/step - accuracy: 0.9583 - loss: 0.4069 - val_accuracy: 1.0000 - val_loss: 0.3536 - learning_rate: 0.0010
    Epoch 108/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 89ms/step - accuracy: 0.9417 - loss: 0.3978 - val_accuracy: 1.0000 - val_loss: 0.3447 - learning_rate: 0.0010
    Epoch 109/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 94ms/step - accuracy: 0.9750 - loss: 0.3654 - val_accuracy: 1.0000 - val_loss: 0.3359 - learning_rate: 0.0010
    Epoch 110/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 91ms/step - accuracy: 0.9667 - loss: 0.3603 - val_accuracy: 1.0000 - val_loss: 0.3339 - learning_rate: 0.0010
    Epoch 111/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 88ms/step - accuracy: 0.9500 - loss: 0.3688 - val_accuracy: 1.0000 - val_loss: 0.3213 - learning_rate: 0.0010
    Epoch 112/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 95ms/step - accuracy: 0.9750 - loss: 0.3633 - val_accuracy: 1.0000 - val_loss: 0.3134 - learning_rate: 0.0010
    Epoch 113/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 86ms/step - accuracy: 0.9750 - loss: 0.3446 - val_accuracy: 1.0000 - val_loss: 0.3083 - learning_rate: 0.0010
    Epoch 114/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 87ms/step - accuracy: 0.9667 - loss: 0.3665 - val_accuracy: 1.0000 - val_loss: 0.3047 - learning_rate: 0.0010
    Epoch 115/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 92ms/step - accuracy: 0.9667 - loss: 0.3389 - val_accuracy: 1.0000 - val_loss: 0.2928 - learning_rate: 0.0010
    Epoch 116/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 87ms/step - accuracy: 0.9833 - loss: 0.3154 - val_accuracy: 1.0000 - val_loss: 0.2879 - learning_rate: 0.0010
    Epoch 117/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 88ms/step - accuracy: 1.0000 - loss: 0.3009 - val_accuracy: 1.0000 - val_loss: 0.2813 - learning_rate: 0.0010
    Epoch 118/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 84ms/step - accuracy: 0.9750 - loss: 0.3035 - val_accuracy: 1.0000 - val_loss: 0.2759 - learning_rate: 0.0010
    Epoch 119/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 109ms/step - accuracy: 0.9917 - loss: 0.3120 - val_accuracy: 1.0000 - val_loss: 0.2694 - learning_rate: 0.0010
    Epoch 120/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 88ms/step - accuracy: 0.9750 - loss: 0.3138 - val_accuracy: 1.0000 - val_loss: 0.2610 - learning_rate: 0.0010
    Epoch 121/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 113ms/step - accuracy: 0.9583 - loss: 0.3587 - val_accuracy: 1.0000 - val_loss: 0.2603 - learning_rate: 0.0010
    Epoch 122/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 95ms/step - accuracy: 0.9917 - loss: 0.2965 - val_accuracy: 1.0000 - val_loss: 0.2506 - learning_rate: 0.0010
    Epoch 123/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 95ms/step - accuracy: 0.9750 - loss: 0.3035 - val_accuracy: 1.0000 - val_loss: 0.2456 - learning_rate: 0.0010
    Epoch 124/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 97ms/step - accuracy: 0.9917 - loss: 0.2734 - val_accuracy: 1.0000 - val_loss: 0.2413 - learning_rate: 0.0010
    Epoch 125/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 90ms/step - accuracy: 0.9833 - loss: 0.2508 - val_accuracy: 1.0000 - val_loss: 0.2351 - learning_rate: 0.0010
    Epoch 126/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 88ms/step - accuracy: 0.9833 - loss: 0.2738 - val_accuracy: 1.0000 - val_loss: 0.2321 - learning_rate: 0.0010
    Epoch 127/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 91ms/step - accuracy: 0.9667 - loss: 0.2759 - val_accuracy: 1.0000 - val_loss: 0.2244 - learning_rate: 0.0010
    Epoch 128/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 80ms/step - accuracy: 0.9833 - loss: 0.2448 - val_accuracy: 1.0000 - val_loss: 0.2210 - learning_rate: 0.0010
    Epoch 129/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 81ms/step - accuracy: 0.9833 - loss: 0.2681 - val_accuracy: 1.0000 - val_loss: 0.2167 - learning_rate: 0.0010
    Epoch 130/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 85ms/step - accuracy: 0.9917 - loss: 0.2536 - val_accuracy: 1.0000 - val_loss: 0.2128 - learning_rate: 0.0010
    Epoch 131/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 83ms/step - accuracy: 0.9833 - loss: 0.2470 - val_accuracy: 1.0000 - val_loss: 0.2102 - learning_rate: 0.0010
    Epoch 132/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 80ms/step - accuracy: 0.9917 - loss: 0.2416 - val_accuracy: 1.0000 - val_loss: 0.2025 - learning_rate: 0.0010
    Epoch 133/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 88ms/step - accuracy: 0.9917 - loss: 0.2146 - val_accuracy: 1.0000 - val_loss: 0.1987 - learning_rate: 0.0010
    Epoch 134/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 89ms/step - accuracy: 0.9833 - loss: 0.2498 - val_accuracy: 1.0000 - val_loss: 0.1953 - learning_rate: 0.0010
    Epoch 135/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 93ms/step - accuracy: 1.0000 - loss: 0.2649 - val_accuracy: 1.0000 - val_loss: 0.1905 - learning_rate: 0.0010
    Epoch 136/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 90ms/step - accuracy: 0.9917 - loss: 0.2268 - val_accuracy: 1.0000 - val_loss: 0.1889 - learning_rate: 0.0010
    Epoch 137/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 85ms/step - accuracy: 0.9750 - loss: 0.2634 - val_accuracy: 1.0000 - val_loss: 0.1852 - learning_rate: 0.0010
    Epoch 138/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 90ms/step - accuracy: 0.9917 - loss: 0.2428 - val_accuracy: 1.0000 - val_loss: 0.1802 - learning_rate: 0.0010
    Epoch 139/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 86ms/step - accuracy: 1.0000 - loss: 0.2076 - val_accuracy: 1.0000 - val_loss: 0.1777 - learning_rate: 0.0010
    Epoch 140/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 99ms/step - accuracy: 0.9833 - loss: 0.2148 - val_accuracy: 1.0000 - val_loss: 0.1729 - learning_rate: 0.0010
    Epoch 141/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 84ms/step - accuracy: 0.9917 - loss: 0.2520 - val_accuracy: 1.0000 - val_loss: 0.1699 - learning_rate: 0.0010
    Epoch 142/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 85ms/step - accuracy: 0.9750 - loss: 0.2371 - val_accuracy: 1.0000 - val_loss: 0.1665 - learning_rate: 0.0010
    Epoch 143/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 87ms/step - accuracy: 0.9833 - loss: 0.2247 - val_accuracy: 1.0000 - val_loss: 0.1627 - learning_rate: 0.0010
    Epoch 144/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 83ms/step - accuracy: 0.9917 - loss: 0.2182 - val_accuracy: 1.0000 - val_loss: 0.1600 - learning_rate: 0.0010
    Epoch 145/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 90ms/step - accuracy: 0.9833 - loss: 0.2228 - val_accuracy: 1.0000 - val_loss: 0.1585 - learning_rate: 0.0010
    Epoch 146/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 94ms/step - accuracy: 1.0000 - loss: 0.1954 - val_accuracy: 1.0000 - val_loss: 0.1537 - learning_rate: 0.0010
    Epoch 147/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 103ms/step - accuracy: 1.0000 - loss: 0.1644 - val_accuracy: 1.0000 - val_loss: 0.1525 - learning_rate: 0.0010
    Epoch 148/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 86ms/step - accuracy: 1.0000 - loss: 0.1936 - val_accuracy: 1.0000 - val_loss: 0.1485 - learning_rate: 0.0010
    Epoch 149/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 86ms/step - accuracy: 1.0000 - loss: 0.1815 - val_accuracy: 1.0000 - val_loss: 0.1450 - learning_rate: 0.0010
    Epoch 150/150
    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 78ms/step - accuracy: 1.0000 - loss: 0.1613 - val_accuracy: 1.0000 - val_loss: 0.1482 - learning_rate: 0.0010
    


    
![png](BiSweep-GRU_muestras_simuladas_files/BiSweep-GRU_muestras_simuladas_5_1.png)
    



```python
print(f'Resultados del experimento: {run_name}')
print('\nReporte en validación:')
display(pd.DataFrame(trained_model_info['val_report']).T)
print('\nReporte en test:')
display(pd.DataFrame(trained_model_info['test_report']).T)

_ = plot_confusion(
    y_true=y_test,
    y_pred=trained_model_info['test_pred'],
    class_names=label_encoder.classes_.astype(str),
    title=f'Matriz de confusión test - {run_name}',
)

summary = {
    'problem_type': 'multiclass_medida',
    'classes': label_encoder.classes_.astype(str).tolist(),
    'run_name': run_name,
    'feature_names': FEATURE_NAMES,
    'epochs': EPOCHS,
    'patience': PATIENCE,
    'forward_dim': FORWARD_DIM,
    'backward_dim': BACKWARD_DIM,
    'val_accuracy': val_report['accuracy'],
    'test_accuracy': test_report['accuracy'],
}

with open(OUTPUT_DIR / 'resumen_bisweep_gru_simuladas.json', 'w', encoding='utf-8') as file:
    json.dump(summary, file, ensure_ascii=False, indent=2)

print(f'Resumen guardado en: {OUTPUT_DIR.resolve()}')

```

    Resultados del experimento: bisweep_gru_muestras_simuladas
    
    Reporte en validación:
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>precision</th>
      <th>recall</th>
      <th>f1-score</th>
      <th>support</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>8.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>8.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>8.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>8.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>8.0</td>
    </tr>
    <tr>
      <th>accuracy</th>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>macro avg</th>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>40.0</td>
    </tr>
    <tr>
      <th>weighted avg</th>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>40.0</td>
    </tr>
  </tbody>
</table>
</div>


    
    Reporte en test:
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>precision</th>
      <th>recall</th>
      <th>f1-score</th>
      <th>support</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>8.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>8.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>8.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>8.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>8.0</td>
    </tr>
    <tr>
      <th>accuracy</th>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>macro avg</th>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>40.0</td>
    </tr>
    <tr>
      <th>weighted avg</th>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>40.0</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](BiSweep-GRU_muestras_simuladas_files/BiSweep-GRU_muestras_simuladas_6_4.png)
    


    Resumen guardado en: D:\Tesis_alejandra\datos_Pedro\resultados_bisweep_gru_muestras_simuladas
    
