# BiSweep-GRU binario con Z, FA, e1 y e2

Este notebook implementa una arquitectura personalizada llamada `BiSweep-GRU`.

## Idea del modelo
- una `GRU` normal procesa la secuencia en el orden original y produce 8 features
- otra `GRU` normal procesa la misma secuencia al revés y produce otras 8 features
- ambas salidas se concatenan para formar un embedding final de 16 features

## Objetivo
Distinguir `C0` frente a `NO_C0`, donde `NO_C0 = C1 + C2 + C3 + C4`, usando `Z`, `FA`, `e1` y `e2`, manteniendo la partición por `lomo`.
La prioridad es maximizar la seguridad al detectar producto no descongelado, por lo que se monitoriza especialmente la `precision` de `C0`.


```python
from __future__ import annotations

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

DATA_PATH = Path('DATA_ML.h5')
HDF_KEY = 'data'
OUTPUT_DIR = Path('resultados_bisweep_gru_binario_z_fa_e1_e2')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEQ_LEN = 401
TEST_SIZE = 0.20
VAL_SIZE = 0.20
BATCH_SIZE = 32
EPOCHS = 150
PATIENCE = 20
FORWARD_DIM = 8
BACKWARD_DIM = 8
TREATMENTS_TO_KEEP = ['C0', 'C1', 'C2', 'C3', 'C4']
BINARY_LABELS = ['C0', 'NO_C0']
FEATURE_NAMES = ['modulo', 'fase', 'e1', 'e2']
C0_BOOST_VALUES = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0]

COLUMN_CANDIDATES = {
    'lomo': ['lomo'],
    'repeticion': ['repeticion', 'repetición', 'repetition'],
    'frecuencia': ['f', 'frecuencia', 'frequency'],
    'modulo': ['z', 'modulo', 'módulo', 'modulo_z'],
    'fase': ['fa', 'fase', 'phase'],
    'e1': ['e1'],
    'e2': ['e2'],
    'target': ['tratamiento_cod', 'tratamiento', 'target', 'y'],
}
```


```python
def normalize_name(text: str) -> str:
    text = unicodedata.normalize('NFKD', str(text))
    text = ''.join(ch for ch in text if not unicodedata.combining(ch))
    return text.strip().lower().replace(' ', '_')


def resolve_columns(columns: Iterable[str]) -> dict[str, str]:
    normalized_map = {normalize_name(col): col for col in columns}
    resolved: dict[str, str] = {}

    for logical_name, candidates in COLUMN_CANDIDATES.items():
        for candidate in candidates:
            real_column = normalized_map.get(normalize_name(candidate))
            if real_column is not None:
                resolved[logical_name] = real_column
                break

    missing = [key for key in COLUMN_CANDIDATES if key not in resolved]
    if missing:
        raise ValueError(
            'No se pudieron localizar estas columnas obligatorias: ' +
            f'{missing}. Columnas disponibles: {list(columns)}'
        )

    return resolved


def load_dataframe(data_path: Path, hdf_key: str) -> pd.DataFrame:
    if data_path.suffix.lower() in {'.h5', '.hdf5'}:
        return pd.read_hdf(data_path, key=hdf_key)
    if data_path.suffix.lower() == '.parquet':
        return pd.read_parquet(data_path)
    raise ValueError(f'Formato no soportado: {data_path.suffix}')


def filter_treatments(df: pd.DataFrame, target_column: str, allowed_treatments: list[str]) -> pd.DataFrame:
    work = df.copy()
    work[target_column] = work[target_column].astype(str).str.strip()
    work = work[work[target_column].isin(allowed_treatments)].copy()
    return work


def collapse_to_binary(labels: np.ndarray | list[str]) -> np.ndarray:
    labels = np.asarray(labels, dtype=object).astype(str)
    return np.where(labels == 'C0', 'C0', 'NO_C0')


def build_sequences(
    df: pd.DataFrame,
    columns: dict[str, str],
    seq_len: int,
    feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    work = df[[
        columns['lomo'],
        columns['repeticion'],
        columns['frecuencia'],
        columns['target'],
        *[columns[name] for name in feature_names],
    ]].copy()

    work = work.dropna()
    work = work.sort_values([columns['lomo'], columns['repeticion'], columns['frecuencia']])

    sequences = []
    labels = []
    lomo_ids = []
    repetition_ids = []
    treatment_ids = []
    skipped_by_length = 0

    grouped = work.groupby([columns['lomo'], columns['repeticion'], columns['target']], sort=False)
    for (lomo_value, repetition_value, treatment_value), group in grouped:
        if len(group) != seq_len:
            skipped_by_length += 1
            continue

        sequence = group[[columns[name] for name in feature_names]].to_numpy(dtype=np.float32)
        sequences.append(sequence)
        labels.append(treatment_value)
        lomo_ids.append(lomo_value)
        repetition_ids.append(repetition_value)
        treatment_ids.append(treatment_value)

    print(f'Secuencias válidas: {len(sequences)}')
    print(f'Secuencias descartadas por longitud != {seq_len}: {skipped_by_length}')

    return (
        np.asarray(sequences, dtype=np.float32),
        np.asarray(labels),
        np.asarray(lomo_ids),
        np.asarray(repetition_ids),
        np.asarray(treatment_ids),
    )


def split_by_lomo(
    X: np.ndarray,
    y: np.ndarray,
    lomo_ids: np.ndarray,
    test_size: float,
    val_size: float,
    random_state: int,
) -> tuple[tuple[np.ndarray, ...], dict[str, np.ndarray]]:
    unique_lomos = pd.DataFrame({'lomo': lomo_ids, 'y': y}).drop_duplicates('lomo')

    stratify_main = unique_lomos['y']
    if stratify_main.value_counts().min() < 2:
        stratify_main = None

    train_lomos, test_lomos = train_test_split(
        unique_lomos['lomo'],
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_main,
    )

    remaining = unique_lomos[unique_lomos['lomo'].isin(train_lomos)].copy()
    relative_val_size = val_size / (1.0 - test_size)
    stratify_val = remaining['y']
    if len(remaining) < 2 or stratify_val.value_counts().min() < 2:
        stratify_val = None

    train_lomos, val_lomos = train_test_split(
        remaining['lomo'],
        test_size=relative_val_size,
        random_state=random_state,
        stratify=stratify_val,
    )

    train_mask = np.isin(lomo_ids, train_lomos)
    val_mask = np.isin(lomo_ids, val_lomos)
    test_mask = np.isin(lomo_ids, test_lomos)

    split_data = (
        X[train_mask], X[val_mask], X[test_mask],
        y[train_mask], y[val_mask], y[test_mask],
        lomo_ids[train_mask], lomo_ids[val_mask], lomo_ids[test_mask],
    )
    split_lomos = {
        'train': np.unique(train_lomos),
        'val': np.unique(val_lomos),
        'test': np.unique(test_lomos),
    }
    return split_data, split_lomos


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


def make_class_weight(label_encoder: LabelEncoder, c0_boost: float) -> dict[int, float]:
    weights = {int(idx): 1.0 for idx in range(len(label_encoder.classes_))}
    c0_index = int(label_encoder.transform(['C0'])[0])
    weights[c0_index] = float(c0_boost)
    return weights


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
df = load_dataframe(DATA_PATH, HDF_KEY)
print(f'Forma original: {df.shape}')

columns = resolve_columns(df.columns)
print('Columnas resueltas:')
for logical_name, real_name in columns.items():
    print(f'  - {logical_name}: {real_name}')

df = filter_treatments(df, columns['target'], TREATMENTS_TO_KEEP)
print(f'Forma tras filtrar congelaciones: {df.shape}')

X, y_raw, lomo_ids, repetition_ids, treatment_ids = build_sequences(
    df=df,
    columns=columns,
    seq_len=SEQ_LEN,
    feature_names=FEATURE_NAMES,
)

y_binary = collapse_to_binary(y_raw)
print('Distribución binaria total:')
display(pd.Series(y_binary).value_counts().rename_axis('clase').to_frame('n_secuencias'))

label_encoder = LabelEncoder()
label_encoder.fit(np.array(BINARY_LABELS, dtype=object))
y = label_encoder.transform(y_binary)

(X_train, X_val, X_test, y_train, y_val, y_test, lomo_train, lomo_val, lomo_test), split_lomos = split_by_lomo(
    X=X,
    y=y,
    lomo_ids=lomo_ids,
    test_size=TEST_SIZE,
    val_size=VAL_SIZE,
    random_state=SEED,
)

print(f'Train: {len(X_train)} secuencias, {len(np.unique(lomo_train))} lomos')
print(f'Val:   {len(X_val)} secuencias, {len(np.unique(lomo_val))} lomos')
print(f'Test:  {len(X_test)} secuencias, {len(np.unique(lomo_test))} lomos')

X_train, X_val, X_test, scaler = scale_sequences(X_train, X_val, X_test)
joblib.dump(scaler, OUTPUT_DIR / 'sequence_scaler_bisweep_gru_binario_z_fa_e1_e2.joblib')
```

    Cargando datos desde: D:\Tesis_alejandra\datos_Pedro\DATA_ML.h5
    Forma original: (1602396, 11)
    Columnas resueltas:
      - lomo: Lomo
      - repeticion: Repeticion
      - frecuencia: F
      - modulo: Z
      - fase: FA
      - e1: e1
      - e2: e2
      - target: Tratamiento_cod
    Forma tras filtrar congelaciones: (801198, 11)
    Secuencias válidas: 1996
    Secuencias descartadas por longitud != 401: 1
    Distribución binaria total:
    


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
      <th>n_secuencias</th>
    </tr>
    <tr>
      <th>clase</th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>NO_C0</th>
      <td>1597</td>
    </tr>
    <tr>
      <th>C0</th>
      <td>399</td>
    </tr>
  </tbody>
</table>
</div>


    Train: 1198 secuencias, 24 lomos
    Val:   398 secuencias, 8 lomos
    Test:  400 secuencias, 8 lomos
    




    ['resultados_bisweep_gru_binario_z_fa_e1_e2\\sequence_scaler_bisweep_gru_binario_z_fa_e1_e2.joblib']




```python
results = []
trained_models = {}

for c0_boost in C0_BOOST_VALUES:
    run_name = f"bisweep_gru_binario_z_fa_e1_e2_c0boost_{str(c0_boost).replace('.', '_')}"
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
        class_weight=make_class_weight(label_encoder, c0_boost),
        callbacks=callbacks,
        verbose=1,
    )

    plot_training_curves(history, title_suffix=f'({run_name})')

    val_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)
    test_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

    val_report = get_report(y_val, val_pred, label_encoder)
    test_report = get_report(y_test, test_pred, label_encoder)

    results.append({
        'run_name': run_name,
        'c0_boost': c0_boost,
        'val_accuracy': val_report['accuracy'],
        'val_c0_precision': val_report['C0']['precision'],
        'val_c0_recall': val_report['C0']['recall'],
        'val_c0_f1': val_report['C0']['f1-score'],
        'val_no_c0_precision': val_report['NO_C0']['precision'],
        'val_no_c0_recall': val_report['NO_C0']['recall'],
        'val_no_c0_f1': val_report['NO_C0']['f1-score'],
        'test_accuracy': test_report['accuracy'],
        'test_c0_precision': test_report['C0']['precision'],
        'test_c0_recall': test_report['C0']['recall'],
        'test_c0_f1': test_report['C0']['f1-score'],
        'test_no_c0_precision': test_report['NO_C0']['precision'],
        'test_no_c0_recall': test_report['NO_C0']['recall'],
        'test_no_c0_f1': test_report['NO_C0']['f1-score'],
        'epochs_trained': len(history.history['loss']),
    })

    trained_models[run_name] = {
        'model': model,
        'history': history,
        'val_report': val_report,
        'test_report': test_report,
        'val_pred': val_pred,
        'test_pred': test_pred,
    }

results_df = pd.DataFrame(results).sort_values(
    ['val_c0_precision', 'val_no_c0_recall', 'val_c0_f1', 'test_c0_precision'],
    ascending=False,
    kind='mergesort',
)
results_df.to_csv(OUTPUT_DIR / 'comparacion_bisweep_gru_binario_z_fa_e1_e2.csv', index=False)
display(results_df)
```

    
    ==========================================================================================
    Entrenando experimento: bisweep_gru_binario_z_fa_e1_e2_c0boost_1_0
    ==========================================================================================
    WARNING:tensorflow:From c:\Users\rgadea\AppData\Local\miniconda3\envs\yakepyside6\Lib\site-packages\keras\src\backend\tensorflow\core.py:232: The name tf.placeholder is deprecated. Please use tf.compat.v1.placeholder instead.
    
    Epoch 1/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m8s[0m 112ms/step - accuracy: 0.7471 - loss: 0.5244 - val_accuracy: 0.8065 - val_loss: 0.4717 - learning_rate: 0.0010
    Epoch 2/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.8389 - loss: 0.4222 - val_accuracy: 0.8065 - val_loss: 0.4488 - learning_rate: 0.0010
    Epoch 3/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8447 - loss: 0.3889 - val_accuracy: 0.8241 - val_loss: 0.4263 - learning_rate: 0.0010
    Epoch 4/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8523 - loss: 0.3773 - val_accuracy: 0.8417 - val_loss: 0.4086 - learning_rate: 0.0010
    Epoch 5/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8639 - loss: 0.3559 - val_accuracy: 0.8367 - val_loss: 0.3944 - learning_rate: 0.0010
    Epoch 6/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8614 - loss: 0.3509 - val_accuracy: 0.8392 - val_loss: 0.3833 - learning_rate: 0.0010
    Epoch 7/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8589 - loss: 0.3422 - val_accuracy: 0.8317 - val_loss: 0.3635 - learning_rate: 0.0010
    Epoch 8/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8623 - loss: 0.3299 - val_accuracy: 0.8342 - val_loss: 0.3495 - learning_rate: 0.0010
    Epoch 9/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8706 - loss: 0.3326 - val_accuracy: 0.8342 - val_loss: 0.3452 - learning_rate: 0.0010
    Epoch 10/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8698 - loss: 0.3241 - val_accuracy: 0.8593 - val_loss: 0.3344 - learning_rate: 0.0010
    Epoch 11/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8723 - loss: 0.3179 - val_accuracy: 0.8317 - val_loss: 0.3324 - learning_rate: 0.0010
    Epoch 12/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 124ms/step - accuracy: 0.8706 - loss: 0.3211 - val_accuracy: 0.8568 - val_loss: 0.3268 - learning_rate: 0.0010
    Epoch 13/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8765 - loss: 0.3246 - val_accuracy: 0.8618 - val_loss: 0.3244 - learning_rate: 0.0010
    Epoch 14/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.8831 - loss: 0.3072 - val_accuracy: 0.8769 - val_loss: 0.3232 - learning_rate: 0.0010
    Epoch 15/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8790 - loss: 0.3111 - val_accuracy: 0.8744 - val_loss: 0.3227 - learning_rate: 0.0010
    Epoch 16/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8815 - loss: 0.3111 - val_accuracy: 0.8769 - val_loss: 0.3185 - learning_rate: 0.0010
    Epoch 17/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8881 - loss: 0.3005 - val_accuracy: 0.8719 - val_loss: 0.3188 - learning_rate: 0.0010
    Epoch 18/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8848 - loss: 0.3045 - val_accuracy: 0.8719 - val_loss: 0.3174 - learning_rate: 0.0010
    Epoch 19/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8873 - loss: 0.3056 - val_accuracy: 0.8744 - val_loss: 0.3162 - learning_rate: 0.0010
    Epoch 20/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8907 - loss: 0.2946 - val_accuracy: 0.8693 - val_loss: 0.3168 - learning_rate: 0.0010
    Epoch 21/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8890 - loss: 0.2985 - val_accuracy: 0.8719 - val_loss: 0.3152 - learning_rate: 0.0010
    Epoch 22/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8865 - loss: 0.2910 - val_accuracy: 0.8744 - val_loss: 0.3135 - learning_rate: 0.0010
    Epoch 23/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8923 - loss: 0.2945 - val_accuracy: 0.8769 - val_loss: 0.3115 - learning_rate: 0.0010
    Epoch 24/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8973 - loss: 0.2834 - val_accuracy: 0.8769 - val_loss: 0.3082 - learning_rate: 0.0010
    Epoch 25/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8898 - loss: 0.2945 - val_accuracy: 0.8769 - val_loss: 0.3049 - learning_rate: 0.0010
    Epoch 26/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8948 - loss: 0.2806 - val_accuracy: 0.8869 - val_loss: 0.2876 - learning_rate: 0.0010
    Epoch 27/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9048 - loss: 0.2714 - val_accuracy: 0.9020 - val_loss: 0.2725 - learning_rate: 0.0010
    Epoch 28/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.7730 - loss: 0.4784 - val_accuracy: 0.8191 - val_loss: 0.5598 - learning_rate: 0.0010
    Epoch 29/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8573 - loss: 0.4162 - val_accuracy: 0.8241 - val_loss: 0.4808 - learning_rate: 0.0010
    Epoch 30/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8598 - loss: 0.3798 - val_accuracy: 0.8266 - val_loss: 0.4103 - learning_rate: 0.0010
    Epoch 31/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8856 - loss: 0.3042 - val_accuracy: 0.9045 - val_loss: 0.2761 - learning_rate: 0.0010
    Epoch 32/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.9032 - loss: 0.2689 - val_accuracy: 0.9121 - val_loss: 0.2686 - learning_rate: 0.0010
    Epoch 33/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9007 - loss: 0.2638 - val_accuracy: 0.9095 - val_loss: 0.2660 - learning_rate: 0.0010
    Epoch 34/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8965 - loss: 0.2582 - val_accuracy: 0.9020 - val_loss: 0.2773 - learning_rate: 0.0010
    Epoch 35/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8940 - loss: 0.2784 - val_accuracy: 0.8945 - val_loss: 0.3048 - learning_rate: 0.0010
    Epoch 36/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9015 - loss: 0.2665 - val_accuracy: 0.8945 - val_loss: 0.2995 - learning_rate: 0.0010
    Epoch 37/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8948 - loss: 0.2550 - val_accuracy: 0.8945 - val_loss: 0.2989 - learning_rate: 0.0010
    Epoch 38/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8998 - loss: 0.2498 - val_accuracy: 0.8970 - val_loss: 0.2954 - learning_rate: 0.0010
    Epoch 39/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8998 - loss: 0.2530 - val_accuracy: 0.8970 - val_loss: 0.2886 - learning_rate: 0.0010
    Epoch 40/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9023 - loss: 0.2506 - val_accuracy: 0.8970 - val_loss: 0.2827 - learning_rate: 0.0010
    Epoch 41/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9115 - loss: 0.2345 - val_accuracy: 0.8995 - val_loss: 0.2825 - learning_rate: 0.0010
    Epoch 42/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9107 - loss: 0.2439 - val_accuracy: 0.9020 - val_loss: 0.2768 - learning_rate: 5.0000e-04
    Epoch 43/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9107 - loss: 0.2362 - val_accuracy: 0.9070 - val_loss: 0.2756 - learning_rate: 5.0000e-04
    Epoch 44/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9124 - loss: 0.2395 - val_accuracy: 0.9095 - val_loss: 0.2725 - learning_rate: 5.0000e-04
    Epoch 45/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9073 - loss: 0.2310 - val_accuracy: 0.9070 - val_loss: 0.2702 - learning_rate: 5.0000e-04
    Epoch 46/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9174 - loss: 0.2389 - val_accuracy: 0.9070 - val_loss: 0.2669 - learning_rate: 5.0000e-04
    Epoch 47/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9140 - loss: 0.2292 - val_accuracy: 0.9070 - val_loss: 0.2643 - learning_rate: 5.0000e-04
    Epoch 48/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9132 - loss: 0.2249 - val_accuracy: 0.9095 - val_loss: 0.2630 - learning_rate: 5.0000e-04
    Epoch 49/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9140 - loss: 0.2351 - val_accuracy: 0.9095 - val_loss: 0.2624 - learning_rate: 5.0000e-04
    Epoch 50/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9140 - loss: 0.2260 - val_accuracy: 0.9095 - val_loss: 0.2563 - learning_rate: 5.0000e-04
    Epoch 51/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9174 - loss: 0.2269 - val_accuracy: 0.9121 - val_loss: 0.2517 - learning_rate: 5.0000e-04
    Epoch 52/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9190 - loss: 0.2199 - val_accuracy: 0.9121 - val_loss: 0.2499 - learning_rate: 5.0000e-04
    Epoch 53/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9190 - loss: 0.2216 - val_accuracy: 0.9121 - val_loss: 0.2484 - learning_rate: 5.0000e-04
    Epoch 54/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9224 - loss: 0.2143 - val_accuracy: 0.9121 - val_loss: 0.2468 - learning_rate: 5.0000e-04
    Epoch 55/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9265 - loss: 0.2133 - val_accuracy: 0.9146 - val_loss: 0.2441 - learning_rate: 5.0000e-04
    Epoch 56/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9257 - loss: 0.2162 - val_accuracy: 0.9146 - val_loss: 0.2433 - learning_rate: 5.0000e-04
    Epoch 57/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9190 - loss: 0.2145 - val_accuracy: 0.9146 - val_loss: 0.2412 - learning_rate: 5.0000e-04
    Epoch 58/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9215 - loss: 0.2075 - val_accuracy: 0.9146 - val_loss: 0.2402 - learning_rate: 5.0000e-04
    Epoch 59/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9265 - loss: 0.2069 - val_accuracy: 0.9146 - val_loss: 0.2389 - learning_rate: 5.0000e-04
    Epoch 60/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9324 - loss: 0.2098 - val_accuracy: 0.9146 - val_loss: 0.2380 - learning_rate: 5.0000e-04
    Epoch 61/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9282 - loss: 0.2069 - val_accuracy: 0.9146 - val_loss: 0.2370 - learning_rate: 5.0000e-04
    Epoch 62/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9249 - loss: 0.2009 - val_accuracy: 0.9146 - val_loss: 0.2355 - learning_rate: 5.0000e-04
    Epoch 63/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9240 - loss: 0.2078 - val_accuracy: 0.9171 - val_loss: 0.2344 - learning_rate: 5.0000e-04
    Epoch 64/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9282 - loss: 0.2010 - val_accuracy: 0.9146 - val_loss: 0.2349 - learning_rate: 5.0000e-04
    Epoch 65/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9249 - loss: 0.2058 - val_accuracy: 0.9171 - val_loss: 0.2335 - learning_rate: 5.0000e-04
    Epoch 66/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9232 - loss: 0.2079 - val_accuracy: 0.9146 - val_loss: 0.2324 - learning_rate: 5.0000e-04
    Epoch 67/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9249 - loss: 0.2044 - val_accuracy: 0.9171 - val_loss: 0.2316 - learning_rate: 5.0000e-04
    Epoch 68/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9299 - loss: 0.1988 - val_accuracy: 0.9171 - val_loss: 0.2318 - learning_rate: 5.0000e-04
    Epoch 69/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9282 - loss: 0.1991 - val_accuracy: 0.9171 - val_loss: 0.2308 - learning_rate: 5.0000e-04
    Epoch 70/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9299 - loss: 0.1981 - val_accuracy: 0.9171 - val_loss: 0.2308 - learning_rate: 5.0000e-04
    Epoch 71/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9282 - loss: 0.1960 - val_accuracy: 0.9196 - val_loss: 0.2308 - learning_rate: 5.0000e-04
    Epoch 72/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9307 - loss: 0.1976 - val_accuracy: 0.9196 - val_loss: 0.2294 - learning_rate: 5.0000e-04
    Epoch 73/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9324 - loss: 0.1930 - val_accuracy: 0.9171 - val_loss: 0.2301 - learning_rate: 5.0000e-04
    Epoch 74/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9215 - loss: 0.2053 - val_accuracy: 0.9196 - val_loss: 0.2311 - learning_rate: 5.0000e-04
    Epoch 75/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9307 - loss: 0.2105 - val_accuracy: 0.9171 - val_loss: 0.2314 - learning_rate: 5.0000e-04
    Epoch 76/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9265 - loss: 0.2045 - val_accuracy: 0.9171 - val_loss: 0.2320 - learning_rate: 5.0000e-04
    Epoch 77/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9215 - loss: 0.2098 - val_accuracy: 0.9171 - val_loss: 0.2286 - learning_rate: 5.0000e-04
    Epoch 78/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9265 - loss: 0.1951 - val_accuracy: 0.9171 - val_loss: 0.2269 - learning_rate: 5.0000e-04
    Epoch 79/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9324 - loss: 0.1936 - val_accuracy: 0.9196 - val_loss: 0.2265 - learning_rate: 5.0000e-04
    Epoch 80/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9332 - loss: 0.1920 - val_accuracy: 0.9171 - val_loss: 0.2286 - learning_rate: 5.0000e-04
    Epoch 81/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9324 - loss: 0.1931 - val_accuracy: 0.9221 - val_loss: 0.2144 - learning_rate: 5.0000e-04
    Epoch 82/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9240 - loss: 0.2194 - val_accuracy: 0.9296 - val_loss: 0.2168 - learning_rate: 5.0000e-04
    Epoch 83/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9290 - loss: 0.2061 - val_accuracy: 0.9171 - val_loss: 0.2261 - learning_rate: 5.0000e-04
    Epoch 84/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9374 - loss: 0.1977 - val_accuracy: 0.9246 - val_loss: 0.2272 - learning_rate: 5.0000e-04
    Epoch 85/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9349 - loss: 0.1907 - val_accuracy: 0.9171 - val_loss: 0.2206 - learning_rate: 5.0000e-04
    Epoch 86/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9374 - loss: 0.1954 - val_accuracy: 0.9196 - val_loss: 0.2218 - learning_rate: 5.0000e-04
    Epoch 87/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9324 - loss: 0.1891 - val_accuracy: 0.9196 - val_loss: 0.2175 - learning_rate: 5.0000e-04
    Epoch 88/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9324 - loss: 0.1923 - val_accuracy: 0.9196 - val_loss: 0.2229 - learning_rate: 5.0000e-04
    Epoch 89/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9341 - loss: 0.1928 - val_accuracy: 0.9196 - val_loss: 0.2252 - learning_rate: 5.0000e-04
    Epoch 90/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9366 - loss: 0.1898 - val_accuracy: 0.9196 - val_loss: 0.2199 - learning_rate: 2.5000e-04
    Epoch 91/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9349 - loss: 0.1859 - val_accuracy: 0.9196 - val_loss: 0.2189 - learning_rate: 2.5000e-04
    Epoch 92/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9366 - loss: 0.1871 - val_accuracy: 0.9196 - val_loss: 0.2149 - learning_rate: 2.5000e-04
    Epoch 93/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9349 - loss: 0.1851 - val_accuracy: 0.9196 - val_loss: 0.2166 - learning_rate: 2.5000e-04
    Epoch 94/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9341 - loss: 0.1858 - val_accuracy: 0.9221 - val_loss: 0.2157 - learning_rate: 2.5000e-04
    Epoch 95/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9391 - loss: 0.1843 - val_accuracy: 0.9196 - val_loss: 0.2160 - learning_rate: 2.5000e-04
    Epoch 96/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9382 - loss: 0.1842 - val_accuracy: 0.9196 - val_loss: 0.2149 - learning_rate: 2.5000e-04
    Epoch 97/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9382 - loss: 0.1791 - val_accuracy: 0.9196 - val_loss: 0.2133 - learning_rate: 2.5000e-04
    Epoch 98/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9374 - loss: 0.1794 - val_accuracy: 0.9196 - val_loss: 0.2143 - learning_rate: 2.5000e-04
    Epoch 99/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9416 - loss: 0.1825 - val_accuracy: 0.9196 - val_loss: 0.2147 - learning_rate: 2.5000e-04
    Epoch 100/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9399 - loss: 0.1801 - val_accuracy: 0.9196 - val_loss: 0.2138 - learning_rate: 2.5000e-04
    Epoch 101/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9382 - loss: 0.1790 - val_accuracy: 0.9221 - val_loss: 0.2132 - learning_rate: 2.5000e-04
    Epoch 102/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9407 - loss: 0.1801 - val_accuracy: 0.9196 - val_loss: 0.2125 - learning_rate: 2.5000e-04
    Epoch 103/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9399 - loss: 0.1752 - val_accuracy: 0.9221 - val_loss: 0.2127 - learning_rate: 2.5000e-04
    Epoch 104/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9316 - loss: 0.1895 - val_accuracy: 0.9196 - val_loss: 0.2126 - learning_rate: 2.5000e-04
    Epoch 105/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9357 - loss: 0.1780 - val_accuracy: 0.9296 - val_loss: 0.2116 - learning_rate: 2.5000e-04
    Epoch 106/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9391 - loss: 0.1793 - val_accuracy: 0.9196 - val_loss: 0.2101 - learning_rate: 2.5000e-04
    Epoch 107/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9374 - loss: 0.1859 - val_accuracy: 0.9221 - val_loss: 0.2116 - learning_rate: 2.5000e-04
    Epoch 108/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9299 - loss: 0.1891 - val_accuracy: 0.9221 - val_loss: 0.2114 - learning_rate: 2.5000e-04
    Epoch 109/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9357 - loss: 0.1841 - val_accuracy: 0.9296 - val_loss: 0.2131 - learning_rate: 2.5000e-04
    Epoch 110/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.9374 - loss: 0.1737 - val_accuracy: 0.9196 - val_loss: 0.2084 - learning_rate: 2.5000e-04
    Epoch 111/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9424 - loss: 0.1744 - val_accuracy: 0.9296 - val_loss: 0.2093 - learning_rate: 2.5000e-04
    Epoch 112/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9374 - loss: 0.1812 - val_accuracy: 0.9296 - val_loss: 0.2104 - learning_rate: 2.5000e-04
    Epoch 113/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 103ms/step - accuracy: 0.9416 - loss: 0.1750 - val_accuracy: 0.9296 - val_loss: 0.2079 - learning_rate: 2.5000e-04
    Epoch 114/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.9441 - loss: 0.1720 - val_accuracy: 0.9296 - val_loss: 0.2095 - learning_rate: 2.5000e-04
    Epoch 115/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 104ms/step - accuracy: 0.9374 - loss: 0.1694 - val_accuracy: 0.9296 - val_loss: 0.2077 - learning_rate: 2.5000e-04
    Epoch 116/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.9416 - loss: 0.1754 - val_accuracy: 0.9296 - val_loss: 0.2067 - learning_rate: 2.5000e-04
    Epoch 117/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9432 - loss: 0.1796 - val_accuracy: 0.9296 - val_loss: 0.2072 - learning_rate: 2.5000e-04
    Epoch 118/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9391 - loss: 0.1752 - val_accuracy: 0.9296 - val_loss: 0.2081 - learning_rate: 2.5000e-04
    Epoch 119/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9407 - loss: 0.1743 - val_accuracy: 0.9296 - val_loss: 0.2079 - learning_rate: 2.5000e-04
    Epoch 120/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 97ms/step - accuracy: 0.9407 - loss: 0.1753 - val_accuracy: 0.9322 - val_loss: 0.2063 - learning_rate: 2.5000e-04
    Epoch 121/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9432 - loss: 0.1718 - val_accuracy: 0.9296 - val_loss: 0.2085 - learning_rate: 2.5000e-04
    Epoch 122/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9391 - loss: 0.1768 - val_accuracy: 0.9296 - val_loss: 0.2072 - learning_rate: 2.5000e-04
    Epoch 123/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9474 - loss: 0.1717 - val_accuracy: 0.9296 - val_loss: 0.2065 - learning_rate: 2.5000e-04
    Epoch 124/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9432 - loss: 0.1750 - val_accuracy: 0.9296 - val_loss: 0.2056 - learning_rate: 2.5000e-04
    Epoch 125/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 104ms/step - accuracy: 0.9399 - loss: 0.1749 - val_accuracy: 0.9322 - val_loss: 0.2029 - learning_rate: 2.5000e-04
    Epoch 126/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9382 - loss: 0.1713 - val_accuracy: 0.9322 - val_loss: 0.2034 - learning_rate: 2.5000e-04
    Epoch 127/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9399 - loss: 0.1751 - val_accuracy: 0.9296 - val_loss: 0.2052 - learning_rate: 2.5000e-04
    Epoch 128/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9466 - loss: 0.1669 - val_accuracy: 0.9322 - val_loss: 0.2040 - learning_rate: 2.5000e-04
    Epoch 129/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9457 - loss: 0.1658 - val_accuracy: 0.9322 - val_loss: 0.2045 - learning_rate: 2.5000e-04
    Epoch 130/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9416 - loss: 0.1702 - val_accuracy: 0.9322 - val_loss: 0.2037 - learning_rate: 2.5000e-04
    Epoch 131/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9457 - loss: 0.1690 - val_accuracy: 0.9322 - val_loss: 0.2039 - learning_rate: 2.5000e-04
    Epoch 132/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9466 - loss: 0.1675 - val_accuracy: 0.9322 - val_loss: 0.2019 - learning_rate: 2.5000e-04
    Epoch 133/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9482 - loss: 0.1663 - val_accuracy: 0.9322 - val_loss: 0.2010 - learning_rate: 2.5000e-04
    Epoch 134/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9432 - loss: 0.1626 - val_accuracy: 0.9322 - val_loss: 0.1999 - learning_rate: 2.5000e-04
    Epoch 135/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9441 - loss: 0.1674 - val_accuracy: 0.9322 - val_loss: 0.1986 - learning_rate: 2.5000e-04
    Epoch 136/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.9508 - loss: 0.1702 - val_accuracy: 0.9322 - val_loss: 0.2008 - learning_rate: 2.5000e-04
    Epoch 137/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9508 - loss: 0.1724 - val_accuracy: 0.9322 - val_loss: 0.2023 - learning_rate: 2.5000e-04
    Epoch 138/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9457 - loss: 0.1619 - val_accuracy: 0.9322 - val_loss: 0.2020 - learning_rate: 2.5000e-04
    Epoch 139/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9449 - loss: 0.1595 - val_accuracy: 0.9322 - val_loss: 0.1995 - learning_rate: 2.5000e-04
    Epoch 140/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9457 - loss: 0.1623 - val_accuracy: 0.9322 - val_loss: 0.2012 - learning_rate: 2.5000e-04
    Epoch 141/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9508 - loss: 0.1642 - val_accuracy: 0.9322 - val_loss: 0.2009 - learning_rate: 2.5000e-04
    Epoch 142/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9499 - loss: 0.1570 - val_accuracy: 0.9322 - val_loss: 0.2002 - learning_rate: 2.5000e-04
    Epoch 143/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9466 - loss: 0.1692 - val_accuracy: 0.9322 - val_loss: 0.2002 - learning_rate: 2.5000e-04
    Epoch 144/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9499 - loss: 0.1619 - val_accuracy: 0.9322 - val_loss: 0.1987 - learning_rate: 1.2500e-04
    Epoch 145/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9491 - loss: 0.1655 - val_accuracy: 0.9322 - val_loss: 0.1984 - learning_rate: 1.2500e-04
    Epoch 146/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9499 - loss: 0.1548 - val_accuracy: 0.9322 - val_loss: 0.1988 - learning_rate: 1.2500e-04
    Epoch 147/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9524 - loss: 0.1606 - val_accuracy: 0.9322 - val_loss: 0.2001 - learning_rate: 1.2500e-04
    Epoch 148/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9482 - loss: 0.1611 - val_accuracy: 0.9322 - val_loss: 0.1986 - learning_rate: 1.2500e-04
    Epoch 149/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9491 - loss: 0.1556 - val_accuracy: 0.9322 - val_loss: 0.1974 - learning_rate: 1.2500e-04
    Epoch 150/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9508 - loss: 0.1602 - val_accuracy: 0.9322 - val_loss: 0.1975 - learning_rate: 1.2500e-04
    


    
![png](BiSweep-GRU_modulo_fase_c0_files/BiSweep-GRU_modulo_fase_c0_5_1.png)
    


    
    ==========================================================================================
    Entrenando experimento: bisweep_gru_binario_z_fa_e1_e2_c0boost_1_5
    ==========================================================================================
    Epoch 1/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m7s[0m 107ms/step - accuracy: 0.7237 - loss: 0.6614 - val_accuracy: 0.8090 - val_loss: 0.4618 - learning_rate: 0.0010
    Epoch 2/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8314 - loss: 0.5670 - val_accuracy: 0.8166 - val_loss: 0.4362 - learning_rate: 0.0010
    Epoch 3/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8489 - loss: 0.5107 - val_accuracy: 0.8442 - val_loss: 0.4100 - learning_rate: 0.0010
    Epoch 4/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8589 - loss: 0.4830 - val_accuracy: 0.8367 - val_loss: 0.3887 - learning_rate: 0.0010
    Epoch 5/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8623 - loss: 0.4573 - val_accuracy: 0.8367 - val_loss: 0.3688 - learning_rate: 0.0010
    Epoch 6/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8589 - loss: 0.4471 - val_accuracy: 0.8568 - val_loss: 0.3555 - learning_rate: 0.0010
    Epoch 7/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8548 - loss: 0.4473 - val_accuracy: 0.8543 - val_loss: 0.3473 - learning_rate: 0.0010
    Epoch 8/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8681 - loss: 0.4262 - val_accuracy: 0.8593 - val_loss: 0.3445 - learning_rate: 0.0010
    Epoch 9/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8573 - loss: 0.4217 - val_accuracy: 0.8643 - val_loss: 0.3394 - learning_rate: 0.0010
    Epoch 10/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8623 - loss: 0.4241 - val_accuracy: 0.8744 - val_loss: 0.3408 - learning_rate: 0.0010
    Epoch 11/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8648 - loss: 0.4164 - val_accuracy: 0.8643 - val_loss: 0.3311 - learning_rate: 0.0010
    Epoch 12/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8748 - loss: 0.4094 - val_accuracy: 0.8819 - val_loss: 0.3290 - learning_rate: 0.0010
    Epoch 13/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.8598 - loss: 0.4222 - val_accuracy: 0.8668 - val_loss: 0.3307 - learning_rate: 0.0010
    Epoch 14/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.8765 - loss: 0.3980 - val_accuracy: 0.8693 - val_loss: 0.3295 - learning_rate: 0.0010
    Epoch 15/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8765 - loss: 0.3967 - val_accuracy: 0.8769 - val_loss: 0.3240 - learning_rate: 0.0010
    Epoch 16/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.8756 - loss: 0.4007 - val_accuracy: 0.8719 - val_loss: 0.3220 - learning_rate: 0.0010
    Epoch 17/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8781 - loss: 0.3940 - val_accuracy: 0.8769 - val_loss: 0.3212 - learning_rate: 0.0010
    Epoch 18/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8856 - loss: 0.3847 - val_accuracy: 0.8719 - val_loss: 0.3155 - learning_rate: 0.0010
    Epoch 19/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.8815 - loss: 0.3933 - val_accuracy: 0.8769 - val_loss: 0.3191 - learning_rate: 0.0010
    Epoch 20/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8815 - loss: 0.3850 - val_accuracy: 0.8744 - val_loss: 0.3142 - learning_rate: 0.0010
    Epoch 21/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8831 - loss: 0.3800 - val_accuracy: 0.8719 - val_loss: 0.3125 - learning_rate: 0.0010
    Epoch 22/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8873 - loss: 0.3753 - val_accuracy: 0.8744 - val_loss: 0.3107 - learning_rate: 0.0010
    Epoch 23/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.8890 - loss: 0.3860 - val_accuracy: 0.8744 - val_loss: 0.3065 - learning_rate: 0.0010
    Epoch 24/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 119ms/step - accuracy: 0.8865 - loss: 0.3778 - val_accuracy: 0.8744 - val_loss: 0.3085 - learning_rate: 0.0010
    Epoch 25/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8957 - loss: 0.3666 - val_accuracy: 0.8744 - val_loss: 0.3046 - learning_rate: 0.0010
    Epoch 26/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8881 - loss: 0.3711 - val_accuracy: 0.8744 - val_loss: 0.2990 - learning_rate: 0.0010
    Epoch 27/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8973 - loss: 0.3532 - val_accuracy: 0.8769 - val_loss: 0.2983 - learning_rate: 0.0010
    Epoch 28/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8915 - loss: 0.3651 - val_accuracy: 0.8794 - val_loss: 0.2940 - learning_rate: 0.0010
    Epoch 29/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8856 - loss: 0.3576 - val_accuracy: 0.8769 - val_loss: 0.2899 - learning_rate: 0.0010
    Epoch 30/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 92ms/step - accuracy: 0.8856 - loss: 0.3468 - val_accuracy: 0.8794 - val_loss: 0.2847 - learning_rate: 0.0010
    Epoch 31/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8965 - loss: 0.3482 - val_accuracy: 0.8869 - val_loss: 0.2889 - learning_rate: 0.0010
    Epoch 32/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8998 - loss: 0.3422 - val_accuracy: 0.8920 - val_loss: 0.2833 - learning_rate: 0.0010
    Epoch 33/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8965 - loss: 0.3279 - val_accuracy: 0.8945 - val_loss: 0.2826 - learning_rate: 0.0010
    Epoch 34/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9015 - loss: 0.3145 - val_accuracy: 0.9045 - val_loss: 0.2597 - learning_rate: 0.0010
    Epoch 35/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9032 - loss: 0.3302 - val_accuracy: 0.9095 - val_loss: 0.2539 - learning_rate: 0.0010
    Epoch 36/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9132 - loss: 0.2937 - val_accuracy: 0.9095 - val_loss: 0.2515 - learning_rate: 0.0010
    Epoch 37/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9165 - loss: 0.2917 - val_accuracy: 0.9146 - val_loss: 0.2373 - learning_rate: 0.0010
    Epoch 38/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.9157 - loss: 0.2978 - val_accuracy: 0.9171 - val_loss: 0.2388 - learning_rate: 0.0010
    Epoch 39/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.9165 - loss: 0.2878 - val_accuracy: 0.9171 - val_loss: 0.2313 - learning_rate: 0.0010
    Epoch 40/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9098 - loss: 0.3092 - val_accuracy: 0.9020 - val_loss: 0.2654 - learning_rate: 0.0010
    Epoch 41/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9132 - loss: 0.3049 - val_accuracy: 0.9095 - val_loss: 0.2505 - learning_rate: 0.0010
    Epoch 42/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9132 - loss: 0.2929 - val_accuracy: 0.9095 - val_loss: 0.2512 - learning_rate: 0.0010
    Epoch 43/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9140 - loss: 0.2882 - val_accuracy: 0.9095 - val_loss: 0.2418 - learning_rate: 0.0010
    Epoch 44/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9190 - loss: 0.2729 - val_accuracy: 0.9171 - val_loss: 0.2291 - learning_rate: 0.0010
    Epoch 45/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9157 - loss: 0.2959 - val_accuracy: 0.9221 - val_loss: 0.2370 - learning_rate: 0.0010
    Epoch 46/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9157 - loss: 0.2945 - val_accuracy: 0.9246 - val_loss: 0.2288 - learning_rate: 0.0010
    Epoch 47/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9199 - loss: 0.2803 - val_accuracy: 0.9196 - val_loss: 0.2248 - learning_rate: 0.0010
    Epoch 48/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.9140 - loss: 0.2912 - val_accuracy: 0.9146 - val_loss: 0.2301 - learning_rate: 0.0010
    Epoch 49/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9157 - loss: 0.2985 - val_accuracy: 0.9221 - val_loss: 0.2298 - learning_rate: 0.0010
    Epoch 50/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 92ms/step - accuracy: 0.9190 - loss: 0.2825 - val_accuracy: 0.9171 - val_loss: 0.2274 - learning_rate: 0.0010
    Epoch 51/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9140 - loss: 0.2806 - val_accuracy: 0.9246 - val_loss: 0.2279 - learning_rate: 0.0010
    Epoch 52/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9157 - loss: 0.2918 - val_accuracy: 0.9221 - val_loss: 0.2310 - learning_rate: 0.0010
    Epoch 53/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.9132 - loss: 0.2786 - val_accuracy: 0.9221 - val_loss: 0.2307 - learning_rate: 0.0010
    Epoch 54/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.9115 - loss: 0.2818 - val_accuracy: 0.9221 - val_loss: 0.2254 - learning_rate: 0.0010
    Epoch 55/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9182 - loss: 0.2846 - val_accuracy: 0.9246 - val_loss: 0.2257 - learning_rate: 0.0010
    Epoch 56/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9157 - loss: 0.2726 - val_accuracy: 0.9221 - val_loss: 0.2243 - learning_rate: 5.0000e-04
    Epoch 57/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9157 - loss: 0.2697 - val_accuracy: 0.9246 - val_loss: 0.2231 - learning_rate: 5.0000e-04
    Epoch 58/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.9132 - loss: 0.2687 - val_accuracy: 0.9271 - val_loss: 0.2238 - learning_rate: 5.0000e-04
    Epoch 59/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9190 - loss: 0.2695 - val_accuracy: 0.9221 - val_loss: 0.2228 - learning_rate: 5.0000e-04
    Epoch 60/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9190 - loss: 0.2632 - val_accuracy: 0.9246 - val_loss: 0.2231 - learning_rate: 5.0000e-04
    Epoch 61/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.9299 - loss: 0.2585 - val_accuracy: 0.9246 - val_loss: 0.2315 - learning_rate: 5.0000e-04
    Epoch 62/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.9274 - loss: 0.2504 - val_accuracy: 0.9246 - val_loss: 0.2318 - learning_rate: 5.0000e-04
    Epoch 63/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.9224 - loss: 0.2592 - val_accuracy: 0.9246 - val_loss: 0.2276 - learning_rate: 5.0000e-04
    Epoch 64/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.9240 - loss: 0.2575 - val_accuracy: 0.9121 - val_loss: 0.2274 - learning_rate: 5.0000e-04
    Epoch 65/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.9215 - loss: 0.2566 - val_accuracy: 0.9246 - val_loss: 0.2316 - learning_rate: 5.0000e-04
    Epoch 66/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9282 - loss: 0.2539 - val_accuracy: 0.9246 - val_loss: 0.2301 - learning_rate: 5.0000e-04
    Epoch 67/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9240 - loss: 0.2529 - val_accuracy: 0.9246 - val_loss: 0.2284 - learning_rate: 5.0000e-04
    Epoch 68/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9265 - loss: 0.2562 - val_accuracy: 0.9121 - val_loss: 0.2359 - learning_rate: 2.5000e-04
    Epoch 69/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9290 - loss: 0.2429 - val_accuracy: 0.9121 - val_loss: 0.2356 - learning_rate: 2.5000e-04
    Epoch 70/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9299 - loss: 0.2491 - val_accuracy: 0.9121 - val_loss: 0.2354 - learning_rate: 2.5000e-04
    Epoch 71/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9316 - loss: 0.2392 - val_accuracy: 0.9121 - val_loss: 0.2360 - learning_rate: 2.5000e-04
    Epoch 72/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9332 - loss: 0.2429 - val_accuracy: 0.9121 - val_loss: 0.2323 - learning_rate: 2.5000e-04
    Epoch 73/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.9299 - loss: 0.2432 - val_accuracy: 0.9121 - val_loss: 0.2344 - learning_rate: 2.5000e-04
    Epoch 74/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9265 - loss: 0.2450 - val_accuracy: 0.9121 - val_loss: 0.2324 - learning_rate: 2.5000e-04
    Epoch 75/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.9341 - loss: 0.2398 - val_accuracy: 0.9121 - val_loss: 0.2351 - learning_rate: 2.5000e-04
    Epoch 76/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.9282 - loss: 0.2413 - val_accuracy: 0.9121 - val_loss: 0.2359 - learning_rate: 1.2500e-04
    Epoch 77/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.9307 - loss: 0.2499 - val_accuracy: 0.9121 - val_loss: 0.2344 - learning_rate: 1.2500e-04
    Epoch 78/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 92ms/step - accuracy: 0.9257 - loss: 0.2488 - val_accuracy: 0.9121 - val_loss: 0.2358 - learning_rate: 1.2500e-04
    Epoch 79/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 92ms/step - accuracy: 0.9299 - loss: 0.2464 - val_accuracy: 0.9121 - val_loss: 0.2343 - learning_rate: 1.2500e-04
    


    
![png](BiSweep-GRU_modulo_fase_c0_files/BiSweep-GRU_modulo_fase_c0_5_3.png)
    


    
    ==========================================================================================
    Entrenando experimento: bisweep_gru_binario_z_fa_e1_e2_c0boost_2_0
    ==========================================================================================
    Epoch 1/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m7s[0m 104ms/step - accuracy: 0.5451 - loss: 0.9391 - val_accuracy: 0.7990 - val_loss: 0.5071 - learning_rate: 0.0010
    Epoch 2/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.8122 - loss: 0.6921 - val_accuracy: 0.8392 - val_loss: 0.4508 - learning_rate: 0.0010
    Epoch 3/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8439 - loss: 0.5860 - val_accuracy: 0.8442 - val_loss: 0.4097 - learning_rate: 0.0010
    Epoch 4/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8381 - loss: 0.5555 - val_accuracy: 0.8518 - val_loss: 0.3839 - learning_rate: 0.0010
    Epoch 5/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.8481 - loss: 0.5224 - val_accuracy: 0.8618 - val_loss: 0.3773 - learning_rate: 0.0010
    Epoch 6/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8497 - loss: 0.5103 - val_accuracy: 0.8568 - val_loss: 0.3665 - learning_rate: 0.0010
    Epoch 7/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8456 - loss: 0.5058 - val_accuracy: 0.8593 - val_loss: 0.3604 - learning_rate: 0.0010
    Epoch 8/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8531 - loss: 0.4917 - val_accuracy: 0.8593 - val_loss: 0.3521 - learning_rate: 0.0010
    Epoch 9/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8606 - loss: 0.4731 - val_accuracy: 0.8593 - val_loss: 0.3541 - learning_rate: 0.0010
    Epoch 10/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8556 - loss: 0.4820 - val_accuracy: 0.8593 - val_loss: 0.3504 - learning_rate: 0.0010
    Epoch 11/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8523 - loss: 0.4752 - val_accuracy: 0.8568 - val_loss: 0.3461 - learning_rate: 0.0010
    Epoch 12/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8548 - loss: 0.4757 - val_accuracy: 0.8643 - val_loss: 0.3423 - learning_rate: 0.0010
    Epoch 13/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8573 - loss: 0.4756 - val_accuracy: 0.8568 - val_loss: 0.3391 - learning_rate: 0.0010
    Epoch 14/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.8514 - loss: 0.4647 - val_accuracy: 0.8568 - val_loss: 0.3374 - learning_rate: 0.0010
    Epoch 15/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8656 - loss: 0.4641 - val_accuracy: 0.8518 - val_loss: 0.3378 - learning_rate: 0.0010
    Epoch 16/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8681 - loss: 0.4535 - val_accuracy: 0.8744 - val_loss: 0.3280 - learning_rate: 0.0010
    Epoch 17/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8631 - loss: 0.4563 - val_accuracy: 0.8719 - val_loss: 0.3290 - learning_rate: 0.0010
    Epoch 18/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8715 - loss: 0.4423 - val_accuracy: 0.8769 - val_loss: 0.3253 - learning_rate: 0.0010
    Epoch 19/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8723 - loss: 0.4445 - val_accuracy: 0.8769 - val_loss: 0.3215 - learning_rate: 0.0010
    Epoch 20/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8706 - loss: 0.4434 - val_accuracy: 0.8794 - val_loss: 0.3146 - learning_rate: 0.0010
    Epoch 21/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8740 - loss: 0.4370 - val_accuracy: 0.8794 - val_loss: 0.3129 - learning_rate: 0.0010
    Epoch 22/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8765 - loss: 0.4271 - val_accuracy: 0.8769 - val_loss: 0.3098 - learning_rate: 0.0010
    Epoch 23/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8790 - loss: 0.4172 - val_accuracy: 0.8819 - val_loss: 0.3012 - learning_rate: 0.0010
    Epoch 24/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.8881 - loss: 0.3998 - val_accuracy: 0.8970 - val_loss: 0.2651 - learning_rate: 0.0010
    Epoch 25/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.8097 - loss: 0.5453 - val_accuracy: 0.8241 - val_loss: 0.4124 - learning_rate: 0.0010
    Epoch 26/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.8681 - loss: 0.5194 - val_accuracy: 0.8945 - val_loss: 0.3012 - learning_rate: 0.0010
    Epoch 27/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8898 - loss: 0.4287 - val_accuracy: 0.8995 - val_loss: 0.2831 - learning_rate: 0.0010
    Epoch 28/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.8932 - loss: 0.4097 - val_accuracy: 0.9045 - val_loss: 0.2782 - learning_rate: 0.0010
    Epoch 29/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9040 - loss: 0.3973 - val_accuracy: 0.8945 - val_loss: 0.2799 - learning_rate: 0.0010
    Epoch 30/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9032 - loss: 0.3921 - val_accuracy: 0.8945 - val_loss: 0.2805 - learning_rate: 0.0010
    Epoch 31/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.8898 - loss: 0.4000 - val_accuracy: 0.8769 - val_loss: 0.2981 - learning_rate: 0.0010
    Epoch 32/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.8957 - loss: 0.3883 - val_accuracy: 0.8869 - val_loss: 0.2760 - learning_rate: 0.0010
    Epoch 33/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8973 - loss: 0.3840 - val_accuracy: 0.8794 - val_loss: 0.3010 - learning_rate: 5.0000e-04
    Epoch 34/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9032 - loss: 0.3775 - val_accuracy: 0.8794 - val_loss: 0.2994 - learning_rate: 5.0000e-04
    Epoch 35/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.8973 - loss: 0.3685 - val_accuracy: 0.8794 - val_loss: 0.2919 - learning_rate: 5.0000e-04
    Epoch 36/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.8948 - loss: 0.3709 - val_accuracy: 0.8819 - val_loss: 0.2859 - learning_rate: 5.0000e-04
    Epoch 37/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9023 - loss: 0.3606 - val_accuracy: 0.8819 - val_loss: 0.2808 - learning_rate: 5.0000e-04
    Epoch 38/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9007 - loss: 0.3611 - val_accuracy: 0.8819 - val_loss: 0.2780 - learning_rate: 5.0000e-04
    Epoch 39/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 92ms/step - accuracy: 0.9040 - loss: 0.3543 - val_accuracy: 0.8819 - val_loss: 0.2744 - learning_rate: 5.0000e-04
    Epoch 40/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 92ms/step - accuracy: 0.9007 - loss: 0.3486 - val_accuracy: 0.8819 - val_loss: 0.2690 - learning_rate: 5.0000e-04
    Epoch 41/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 92ms/step - accuracy: 0.9107 - loss: 0.3410 - val_accuracy: 0.8894 - val_loss: 0.2669 - learning_rate: 2.5000e-04
    Epoch 42/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.9040 - loss: 0.3398 - val_accuracy: 0.8894 - val_loss: 0.2647 - learning_rate: 2.5000e-04
    Epoch 43/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9048 - loss: 0.3389 - val_accuracy: 0.8894 - val_loss: 0.2619 - learning_rate: 2.5000e-04
    Epoch 44/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9073 - loss: 0.3295 - val_accuracy: 0.8945 - val_loss: 0.2590 - learning_rate: 2.5000e-04
    Epoch 45/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9082 - loss: 0.3287 - val_accuracy: 0.8894 - val_loss: 0.2621 - learning_rate: 2.5000e-04
    Epoch 46/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9107 - loss: 0.3248 - val_accuracy: 0.8920 - val_loss: 0.2589 - learning_rate: 2.5000e-04
    Epoch 47/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.9140 - loss: 0.3170 - val_accuracy: 0.8945 - val_loss: 0.2563 - learning_rate: 2.5000e-04
    Epoch 48/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9115 - loss: 0.3229 - val_accuracy: 0.8920 - val_loss: 0.2582 - learning_rate: 2.5000e-04
    Epoch 49/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9140 - loss: 0.3196 - val_accuracy: 0.8945 - val_loss: 0.2550 - learning_rate: 2.5000e-04
    Epoch 50/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9149 - loss: 0.3179 - val_accuracy: 0.8945 - val_loss: 0.2527 - learning_rate: 2.5000e-04
    Epoch 51/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9140 - loss: 0.3181 - val_accuracy: 0.8945 - val_loss: 0.2530 - learning_rate: 2.5000e-04
    Epoch 52/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9182 - loss: 0.3092 - val_accuracy: 0.8945 - val_loss: 0.2505 - learning_rate: 2.5000e-04
    Epoch 53/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9157 - loss: 0.3096 - val_accuracy: 0.9070 - val_loss: 0.2488 - learning_rate: 2.5000e-04
    Epoch 54/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9182 - loss: 0.3111 - val_accuracy: 0.8970 - val_loss: 0.2518 - learning_rate: 2.5000e-04
    Epoch 55/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9157 - loss: 0.3164 - val_accuracy: 0.8869 - val_loss: 0.2537 - learning_rate: 2.5000e-04
    Epoch 56/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9132 - loss: 0.3169 - val_accuracy: 0.8869 - val_loss: 0.2502 - learning_rate: 2.5000e-04
    Epoch 57/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9182 - loss: 0.3065 - val_accuracy: 0.9070 - val_loss: 0.2473 - learning_rate: 2.5000e-04
    Epoch 58/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9199 - loss: 0.3081 - val_accuracy: 0.8970 - val_loss: 0.2466 - learning_rate: 2.5000e-04
    Epoch 59/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 103ms/step - accuracy: 0.9207 - loss: 0.2980 - val_accuracy: 0.9070 - val_loss: 0.2431 - learning_rate: 2.5000e-04
    Epoch 60/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9149 - loss: 0.3006 - val_accuracy: 0.8970 - val_loss: 0.2439 - learning_rate: 2.5000e-04
    Epoch 61/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9165 - loss: 0.3074 - val_accuracy: 0.8970 - val_loss: 0.2423 - learning_rate: 2.5000e-04
    Epoch 62/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9207 - loss: 0.3037 - val_accuracy: 0.8970 - val_loss: 0.2414 - learning_rate: 2.5000e-04
    Epoch 63/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9165 - loss: 0.3042 - val_accuracy: 0.8970 - val_loss: 0.2420 - learning_rate: 2.5000e-04
    Epoch 64/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9207 - loss: 0.2954 - val_accuracy: 0.8995 - val_loss: 0.2403 - learning_rate: 2.5000e-04
    Epoch 65/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9257 - loss: 0.2956 - val_accuracy: 0.8995 - val_loss: 0.2415 - learning_rate: 2.5000e-04
    Epoch 66/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9199 - loss: 0.2982 - val_accuracy: 0.8995 - val_loss: 0.2398 - learning_rate: 2.5000e-04
    Epoch 67/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9232 - loss: 0.3003 - val_accuracy: 0.9020 - val_loss: 0.2374 - learning_rate: 2.5000e-04
    Epoch 68/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9224 - loss: 0.2905 - val_accuracy: 0.9020 - val_loss: 0.2355 - learning_rate: 2.5000e-04
    Epoch 69/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9199 - loss: 0.3021 - val_accuracy: 0.9020 - val_loss: 0.2365 - learning_rate: 2.5000e-04
    Epoch 70/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9240 - loss: 0.2973 - val_accuracy: 0.9020 - val_loss: 0.2346 - learning_rate: 2.5000e-04
    Epoch 71/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9274 - loss: 0.2892 - val_accuracy: 0.9045 - val_loss: 0.2336 - learning_rate: 2.5000e-04
    Epoch 72/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9240 - loss: 0.2903 - val_accuracy: 0.8995 - val_loss: 0.2355 - learning_rate: 2.5000e-04
    Epoch 73/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9249 - loss: 0.2895 - val_accuracy: 0.9020 - val_loss: 0.2329 - learning_rate: 2.5000e-04
    Epoch 74/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9240 - loss: 0.2857 - val_accuracy: 0.9020 - val_loss: 0.2314 - learning_rate: 2.5000e-04
    Epoch 75/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9316 - loss: 0.2868 - val_accuracy: 0.9020 - val_loss: 0.2304 - learning_rate: 2.5000e-04
    Epoch 76/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9282 - loss: 0.2805 - val_accuracy: 0.9020 - val_loss: 0.2285 - learning_rate: 2.5000e-04
    Epoch 77/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9324 - loss: 0.2830 - val_accuracy: 0.9020 - val_loss: 0.2275 - learning_rate: 2.5000e-04
    Epoch 78/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9324 - loss: 0.2816 - val_accuracy: 0.9020 - val_loss: 0.2279 - learning_rate: 2.5000e-04
    Epoch 79/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9307 - loss: 0.2851 - val_accuracy: 0.8894 - val_loss: 0.2319 - learning_rate: 2.5000e-04
    Epoch 80/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9290 - loss: 0.2849 - val_accuracy: 0.9020 - val_loss: 0.2259 - learning_rate: 2.5000e-04
    Epoch 81/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9316 - loss: 0.2767 - val_accuracy: 0.9020 - val_loss: 0.2271 - learning_rate: 2.5000e-04
    Epoch 82/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9316 - loss: 0.2810 - val_accuracy: 0.9020 - val_loss: 0.2231 - learning_rate: 2.5000e-04
    Epoch 83/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9299 - loss: 0.2800 - val_accuracy: 0.9095 - val_loss: 0.2229 - learning_rate: 2.5000e-04
    Epoch 84/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9307 - loss: 0.2799 - val_accuracy: 0.9095 - val_loss: 0.2259 - learning_rate: 2.5000e-04
    Epoch 85/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9366 - loss: 0.2776 - val_accuracy: 0.9095 - val_loss: 0.2213 - learning_rate: 2.5000e-04
    Epoch 86/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9374 - loss: 0.2791 - val_accuracy: 0.9095 - val_loss: 0.2208 - learning_rate: 2.5000e-04
    Epoch 87/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9332 - loss: 0.2742 - val_accuracy: 0.9095 - val_loss: 0.2204 - learning_rate: 2.5000e-04
    Epoch 88/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9349 - loss: 0.2697 - val_accuracy: 0.9095 - val_loss: 0.2198 - learning_rate: 2.5000e-04
    Epoch 89/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9316 - loss: 0.2729 - val_accuracy: 0.9095 - val_loss: 0.2199 - learning_rate: 2.5000e-04
    Epoch 90/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9357 - loss: 0.2778 - val_accuracy: 0.8970 - val_loss: 0.2208 - learning_rate: 2.5000e-04
    Epoch 91/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9366 - loss: 0.2745 - val_accuracy: 0.8970 - val_loss: 0.2195 - learning_rate: 2.5000e-04
    Epoch 92/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9332 - loss: 0.2601 - val_accuracy: 0.8970 - val_loss: 0.2187 - learning_rate: 2.5000e-04
    Epoch 93/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9382 - loss: 0.2718 - val_accuracy: 0.8970 - val_loss: 0.2183 - learning_rate: 2.5000e-04
    Epoch 94/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9357 - loss: 0.2619 - val_accuracy: 0.9121 - val_loss: 0.2156 - learning_rate: 2.5000e-04
    Epoch 95/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9374 - loss: 0.2726 - val_accuracy: 0.8970 - val_loss: 0.2214 - learning_rate: 2.5000e-04
    Epoch 96/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.9374 - loss: 0.2661 - val_accuracy: 0.8995 - val_loss: 0.2184 - learning_rate: 2.5000e-04
    Epoch 97/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9366 - loss: 0.2814 - val_accuracy: 0.8995 - val_loss: 0.2159 - learning_rate: 2.5000e-04
    Epoch 98/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9316 - loss: 0.3186 - val_accuracy: 0.9146 - val_loss: 0.2073 - learning_rate: 2.5000e-04
    Epoch 99/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9341 - loss: 0.3242 - val_accuracy: 0.9146 - val_loss: 0.2072 - learning_rate: 2.5000e-04
    Epoch 100/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9407 - loss: 0.2719 - val_accuracy: 0.8970 - val_loss: 0.2190 - learning_rate: 2.5000e-04
    Epoch 101/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9374 - loss: 0.2794 - val_accuracy: 0.9020 - val_loss: 0.2087 - learning_rate: 2.5000e-04
    Epoch 102/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9382 - loss: 0.2757 - val_accuracy: 0.8970 - val_loss: 0.2182 - learning_rate: 2.5000e-04
    Epoch 103/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9349 - loss: 0.2778 - val_accuracy: 0.8970 - val_loss: 0.2216 - learning_rate: 2.5000e-04
    Epoch 104/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.9416 - loss: 0.2708 - val_accuracy: 0.9121 - val_loss: 0.2197 - learning_rate: 2.5000e-04
    Epoch 105/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.9382 - loss: 0.2698 - val_accuracy: 0.8945 - val_loss: 0.2218 - learning_rate: 2.5000e-04
    Epoch 106/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9374 - loss: 0.2679 - val_accuracy: 0.9095 - val_loss: 0.2189 - learning_rate: 2.5000e-04
    Epoch 107/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 92ms/step - accuracy: 0.9382 - loss: 0.2677 - val_accuracy: 0.8970 - val_loss: 0.2190 - learning_rate: 2.5000e-04
    Epoch 108/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9391 - loss: 0.2538 - val_accuracy: 0.8970 - val_loss: 0.2172 - learning_rate: 1.2500e-04
    Epoch 109/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 117ms/step - accuracy: 0.9366 - loss: 0.2643 - val_accuracy: 0.8970 - val_loss: 0.2180 - learning_rate: 1.2500e-04
    Epoch 110/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9374 - loss: 0.2617 - val_accuracy: 0.8970 - val_loss: 0.2175 - learning_rate: 1.2500e-04
    Epoch 111/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9374 - loss: 0.2637 - val_accuracy: 0.8970 - val_loss: 0.2172 - learning_rate: 1.2500e-04
    Epoch 112/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9399 - loss: 0.2585 - val_accuracy: 0.8970 - val_loss: 0.2141 - learning_rate: 1.2500e-04
    Epoch 113/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9399 - loss: 0.2596 - val_accuracy: 0.8970 - val_loss: 0.2140 - learning_rate: 1.2500e-04
    Epoch 114/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9416 - loss: 0.2612 - val_accuracy: 0.8970 - val_loss: 0.2160 - learning_rate: 1.2500e-04
    Epoch 115/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9407 - loss: 0.2587 - val_accuracy: 0.8970 - val_loss: 0.2136 - learning_rate: 1.2500e-04
    Epoch 116/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9407 - loss: 0.2596 - val_accuracy: 0.8970 - val_loss: 0.2149 - learning_rate: 6.2500e-05
    Epoch 117/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.9416 - loss: 0.2551 - val_accuracy: 0.8970 - val_loss: 0.2157 - learning_rate: 6.2500e-05
    Epoch 118/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9441 - loss: 0.2516 - val_accuracy: 0.8970 - val_loss: 0.2158 - learning_rate: 6.2500e-05
    Epoch 119/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9391 - loss: 0.2566 - val_accuracy: 0.8970 - val_loss: 0.2157 - learning_rate: 6.2500e-05
    


    
![png](BiSweep-GRU_modulo_fase_c0_files/BiSweep-GRU_modulo_fase_c0_5_5.png)
    


    
    ==========================================================================================
    Entrenando experimento: bisweep_gru_binario_z_fa_e1_e2_c0boost_3_0
    ==========================================================================================
    Epoch 1/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m7s[0m 107ms/step - accuracy: 0.7012 - loss: 0.9158 - val_accuracy: 0.8191 - val_loss: 0.5120 - learning_rate: 0.0010
    Epoch 2/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.7988 - loss: 0.8042 - val_accuracy: 0.7889 - val_loss: 0.4884 - learning_rate: 0.0010
    Epoch 3/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.7980 - loss: 0.7448 - val_accuracy: 0.7814 - val_loss: 0.4616 - learning_rate: 0.0010
    Epoch 4/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8047 - loss: 0.7118 - val_accuracy: 0.7839 - val_loss: 0.4541 - learning_rate: 0.0010
    Epoch 5/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.7972 - loss: 0.6810 - val_accuracy: 0.7990 - val_loss: 0.4308 - learning_rate: 0.0010
    Epoch 6/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 94ms/step - accuracy: 0.7955 - loss: 0.6733 - val_accuracy: 0.7864 - val_loss: 0.4300 - learning_rate: 0.0010
    Epoch 7/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8230 - loss: 0.6501 - val_accuracy: 0.8342 - val_loss: 0.4221 - learning_rate: 0.0010
    Epoch 8/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8197 - loss: 0.6553 - val_accuracy: 0.8241 - val_loss: 0.4226 - learning_rate: 0.0010
    Epoch 9/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 107ms/step - accuracy: 0.8155 - loss: 0.6457 - val_accuracy: 0.8291 - val_loss: 0.4218 - learning_rate: 0.0010
    Epoch 10/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 103ms/step - accuracy: 0.8197 - loss: 0.6330 - val_accuracy: 0.8241 - val_loss: 0.4136 - learning_rate: 0.0010
    Epoch 11/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8205 - loss: 0.6338 - val_accuracy: 0.8191 - val_loss: 0.4228 - learning_rate: 0.0010
    Epoch 12/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8114 - loss: 0.6218 - val_accuracy: 0.8191 - val_loss: 0.4193 - learning_rate: 0.0010
    Epoch 13/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8230 - loss: 0.6271 - val_accuracy: 0.8216 - val_loss: 0.4144 - learning_rate: 0.0010
    Epoch 14/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8222 - loss: 0.6273 - val_accuracy: 0.8191 - val_loss: 0.4146 - learning_rate: 0.0010
    Epoch 15/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8280 - loss: 0.6128 - val_accuracy: 0.8241 - val_loss: 0.4072 - learning_rate: 0.0010
    Epoch 16/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8289 - loss: 0.6058 - val_accuracy: 0.8191 - val_loss: 0.4088 - learning_rate: 0.0010
    Epoch 17/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 94ms/step - accuracy: 0.8306 - loss: 0.5980 - val_accuracy: 0.8216 - val_loss: 0.4185 - learning_rate: 0.0010
    Epoch 18/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8222 - loss: 0.6023 - val_accuracy: 0.8317 - val_loss: 0.4011 - learning_rate: 0.0010
    Epoch 19/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8230 - loss: 0.6066 - val_accuracy: 0.8291 - val_loss: 0.4013 - learning_rate: 0.0010
    Epoch 20/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8255 - loss: 0.5904 - val_accuracy: 0.8291 - val_loss: 0.4036 - learning_rate: 0.0010
    Epoch 21/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8339 - loss: 0.5772 - val_accuracy: 0.8291 - val_loss: 0.4088 - learning_rate: 0.0010
    Epoch 22/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.8322 - loss: 0.5778 - val_accuracy: 0.8342 - val_loss: 0.3832 - learning_rate: 0.0010
    Epoch 23/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8372 - loss: 0.5778 - val_accuracy: 0.8342 - val_loss: 0.3852 - learning_rate: 0.0010
    Epoch 24/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8306 - loss: 0.5825 - val_accuracy: 0.8241 - val_loss: 0.4033 - learning_rate: 0.0010
    Epoch 25/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8389 - loss: 0.5761 - val_accuracy: 0.8241 - val_loss: 0.3898 - learning_rate: 0.0010
    Epoch 26/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8406 - loss: 0.5630 - val_accuracy: 0.8216 - val_loss: 0.3900 - learning_rate: 0.0010
    Epoch 27/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8381 - loss: 0.5753 - val_accuracy: 0.8216 - val_loss: 0.3783 - learning_rate: 0.0010
    Epoch 28/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8422 - loss: 0.5670 - val_accuracy: 0.8291 - val_loss: 0.3812 - learning_rate: 0.0010
    Epoch 29/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8497 - loss: 0.5572 - val_accuracy: 0.8291 - val_loss: 0.3824 - learning_rate: 0.0010
    Epoch 30/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8514 - loss: 0.5529 - val_accuracy: 0.8342 - val_loss: 0.3654 - learning_rate: 0.0010
    Epoch 31/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.8406 - loss: 0.5465 - val_accuracy: 0.8367 - val_loss: 0.3652 - learning_rate: 0.0010
    Epoch 32/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8481 - loss: 0.5465 - val_accuracy: 0.8367 - val_loss: 0.3557 - learning_rate: 0.0010
    Epoch 33/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.8514 - loss: 0.5368 - val_accuracy: 0.8417 - val_loss: 0.3568 - learning_rate: 0.0010
    Epoch 34/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8531 - loss: 0.5330 - val_accuracy: 0.8442 - val_loss: 0.3428 - learning_rate: 0.0010
    Epoch 35/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8548 - loss: 0.5313 - val_accuracy: 0.8442 - val_loss: 0.3366 - learning_rate: 0.0010
    Epoch 36/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8589 - loss: 0.5286 - val_accuracy: 0.8442 - val_loss: 0.3322 - learning_rate: 0.0010
    Epoch 37/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8589 - loss: 0.5202 - val_accuracy: 0.8593 - val_loss: 0.3184 - learning_rate: 0.0010
    Epoch 38/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8748 - loss: 0.5024 - val_accuracy: 0.8744 - val_loss: 0.2979 - learning_rate: 0.0010
    Epoch 39/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8840 - loss: 0.4816 - val_accuracy: 0.8769 - val_loss: 0.2808 - learning_rate: 0.0010
    Epoch 40/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8865 - loss: 0.4843 - val_accuracy: 0.8719 - val_loss: 0.2692 - learning_rate: 0.0010
    Epoch 41/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8890 - loss: 0.4683 - val_accuracy: 0.9020 - val_loss: 0.2564 - learning_rate: 0.0010
    Epoch 42/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8923 - loss: 0.4648 - val_accuracy: 0.8945 - val_loss: 0.2660 - learning_rate: 0.0010
    Epoch 43/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9015 - loss: 0.4541 - val_accuracy: 0.9020 - val_loss: 0.2531 - learning_rate: 0.0010
    Epoch 44/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9048 - loss: 0.4457 - val_accuracy: 0.9146 - val_loss: 0.2438 - learning_rate: 0.0010
    Epoch 45/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9048 - loss: 0.4411 - val_accuracy: 0.9146 - val_loss: 0.2393 - learning_rate: 0.0010
    Epoch 46/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9115 - loss: 0.4384 - val_accuracy: 0.9196 - val_loss: 0.2329 - learning_rate: 0.0010
    Epoch 47/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9157 - loss: 0.4072 - val_accuracy: 0.9196 - val_loss: 0.2257 - learning_rate: 0.0010
    Epoch 48/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9115 - loss: 0.4027 - val_accuracy: 0.9196 - val_loss: 0.2240 - learning_rate: 0.0010
    Epoch 49/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9149 - loss: 0.4066 - val_accuracy: 0.9221 - val_loss: 0.2214 - learning_rate: 0.0010
    Epoch 50/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 98ms/step - accuracy: 0.9182 - loss: 0.4008 - val_accuracy: 0.9246 - val_loss: 0.2218 - learning_rate: 0.0010
    Epoch 51/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9240 - loss: 0.3967 - val_accuracy: 0.9246 - val_loss: 0.2209 - learning_rate: 0.0010
    Epoch 52/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9140 - loss: 0.3976 - val_accuracy: 0.9246 - val_loss: 0.2156 - learning_rate: 0.0010
    Epoch 53/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9107 - loss: 0.3867 - val_accuracy: 0.9246 - val_loss: 0.2149 - learning_rate: 0.0010
    Epoch 54/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9232 - loss: 0.3811 - val_accuracy: 0.9246 - val_loss: 0.2139 - learning_rate: 0.0010
    Epoch 55/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9290 - loss: 0.3831 - val_accuracy: 0.9221 - val_loss: 0.2156 - learning_rate: 0.0010
    Epoch 56/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9240 - loss: 0.3802 - val_accuracy: 0.9246 - val_loss: 0.2146 - learning_rate: 0.0010
    Epoch 57/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9257 - loss: 0.3732 - val_accuracy: 0.9246 - val_loss: 0.2177 - learning_rate: 0.0010
    Epoch 58/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9232 - loss: 0.3690 - val_accuracy: 0.9246 - val_loss: 0.2140 - learning_rate: 0.0010
    Epoch 59/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9190 - loss: 0.3758 - val_accuracy: 0.9221 - val_loss: 0.2101 - learning_rate: 0.0010
    Epoch 60/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9199 - loss: 0.3714 - val_accuracy: 0.9246 - val_loss: 0.2171 - learning_rate: 0.0010
    Epoch 61/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9265 - loss: 0.3617 - val_accuracy: 0.9246 - val_loss: 0.2180 - learning_rate: 0.0010
    Epoch 62/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9207 - loss: 0.3581 - val_accuracy: 0.9171 - val_loss: 0.2163 - learning_rate: 0.0010
    Epoch 63/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.9232 - loss: 0.3574 - val_accuracy: 0.9221 - val_loss: 0.2249 - learning_rate: 0.0010
    Epoch 64/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9224 - loss: 0.3601 - val_accuracy: 0.9296 - val_loss: 0.2166 - learning_rate: 0.0010
    Epoch 65/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9299 - loss: 0.3535 - val_accuracy: 0.9246 - val_loss: 0.2102 - learning_rate: 0.0010
    Epoch 66/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9215 - loss: 0.3544 - val_accuracy: 0.9271 - val_loss: 0.2117 - learning_rate: 0.0010
    Epoch 67/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9265 - loss: 0.3516 - val_accuracy: 0.9271 - val_loss: 0.2116 - learning_rate: 0.0010
    Epoch 68/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9299 - loss: 0.3424 - val_accuracy: 0.9246 - val_loss: 0.2078 - learning_rate: 5.0000e-04
    Epoch 69/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9232 - loss: 0.3371 - val_accuracy: 0.9296 - val_loss: 0.2113 - learning_rate: 5.0000e-04
    Epoch 70/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9307 - loss: 0.3325 - val_accuracy: 0.9296 - val_loss: 0.2095 - learning_rate: 5.0000e-04
    Epoch 71/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9324 - loss: 0.3391 - val_accuracy: 0.9271 - val_loss: 0.2098 - learning_rate: 5.0000e-04
    Epoch 72/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9265 - loss: 0.3382 - val_accuracy: 0.9246 - val_loss: 0.2074 - learning_rate: 5.0000e-04
    Epoch 73/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9332 - loss: 0.3233 - val_accuracy: 0.9246 - val_loss: 0.2060 - learning_rate: 5.0000e-04
    Epoch 74/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9316 - loss: 0.3283 - val_accuracy: 0.9296 - val_loss: 0.2110 - learning_rate: 5.0000e-04
    Epoch 75/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9299 - loss: 0.3286 - val_accuracy: 0.9296 - val_loss: 0.2115 - learning_rate: 5.0000e-04
    Epoch 76/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9332 - loss: 0.3227 - val_accuracy: 0.9296 - val_loss: 0.2110 - learning_rate: 5.0000e-04
    Epoch 77/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9324 - loss: 0.3342 - val_accuracy: 0.9271 - val_loss: 0.2096 - learning_rate: 5.0000e-04
    Epoch 78/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9341 - loss: 0.3240 - val_accuracy: 0.9271 - val_loss: 0.2072 - learning_rate: 5.0000e-04
    Epoch 79/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9307 - loss: 0.3274 - val_accuracy: 0.9296 - val_loss: 0.2086 - learning_rate: 5.0000e-04
    Epoch 80/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9307 - loss: 0.3216 - val_accuracy: 0.9296 - val_loss: 0.2099 - learning_rate: 5.0000e-04
    Epoch 81/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9299 - loss: 0.3212 - val_accuracy: 0.9296 - val_loss: 0.2079 - learning_rate: 5.0000e-04
    Epoch 82/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9332 - loss: 0.3200 - val_accuracy: 0.9171 - val_loss: 0.2284 - learning_rate: 2.5000e-04
    Epoch 83/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9332 - loss: 0.3268 - val_accuracy: 0.9171 - val_loss: 0.2311 - learning_rate: 2.5000e-04
    Epoch 84/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9324 - loss: 0.3150 - val_accuracy: 0.9171 - val_loss: 0.2301 - learning_rate: 2.5000e-04
    Epoch 85/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9332 - loss: 0.3248 - val_accuracy: 0.9171 - val_loss: 0.2267 - learning_rate: 2.5000e-04
    Epoch 86/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9399 - loss: 0.3157 - val_accuracy: 0.9171 - val_loss: 0.2204 - learning_rate: 2.5000e-04
    Epoch 87/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9374 - loss: 0.3114 - val_accuracy: 0.9171 - val_loss: 0.2236 - learning_rate: 2.5000e-04
    Epoch 88/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9332 - loss: 0.3137 - val_accuracy: 0.9171 - val_loss: 0.2233 - learning_rate: 2.5000e-04
    Epoch 89/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9382 - loss: 0.3148 - val_accuracy: 0.9171 - val_loss: 0.2199 - learning_rate: 2.5000e-04
    Epoch 90/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.9374 - loss: 0.3057 - val_accuracy: 0.9221 - val_loss: 0.2305 - learning_rate: 1.2500e-04
    Epoch 91/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9391 - loss: 0.3057 - val_accuracy: 0.9246 - val_loss: 0.2320 - learning_rate: 1.2500e-04
    Epoch 92/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9366 - loss: 0.3131 - val_accuracy: 0.9221 - val_loss: 0.2301 - learning_rate: 1.2500e-04
    Epoch 93/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9316 - loss: 0.3073 - val_accuracy: 0.9196 - val_loss: 0.2361 - learning_rate: 1.2500e-04
    


    
![png](BiSweep-GRU_modulo_fase_c0_files/BiSweep-GRU_modulo_fase_c0_5_7.png)
    


    
    ==========================================================================================
    Entrenando experimento: bisweep_gru_binario_z_fa_e1_e2_c0boost_4_0
    ==========================================================================================
    Epoch 1/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m7s[0m 107ms/step - accuracy: 0.6895 - loss: 0.9648 - val_accuracy: 0.7889 - val_loss: 0.5159 - learning_rate: 0.0010
    Epoch 2/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.7913 - loss: 0.8693 - val_accuracy: 0.7688 - val_loss: 0.5194 - learning_rate: 0.0010
    Epoch 3/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.7821 - loss: 0.8422 - val_accuracy: 0.7839 - val_loss: 0.5217 - learning_rate: 0.0010
    Epoch 4/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.7821 - loss: 0.7898 - val_accuracy: 0.7839 - val_loss: 0.4927 - learning_rate: 0.0010
    Epoch 5/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8013 - loss: 0.7650 - val_accuracy: 0.7588 - val_loss: 0.4984 - learning_rate: 0.0010
    Epoch 6/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.7905 - loss: 0.7645 - val_accuracy: 0.7764 - val_loss: 0.4849 - learning_rate: 0.0010
    Epoch 7/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8013 - loss: 0.7580 - val_accuracy: 0.7764 - val_loss: 0.4836 - learning_rate: 0.0010
    Epoch 8/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.7997 - loss: 0.7480 - val_accuracy: 0.7839 - val_loss: 0.4795 - learning_rate: 0.0010
    Epoch 9/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8088 - loss: 0.7306 - val_accuracy: 0.7764 - val_loss: 0.4654 - learning_rate: 0.0010
    Epoch 10/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.8164 - loss: 0.7161 - val_accuracy: 0.7864 - val_loss: 0.4498 - learning_rate: 0.0010
    Epoch 11/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8164 - loss: 0.7109 - val_accuracy: 0.7839 - val_loss: 0.4529 - learning_rate: 0.0010
    Epoch 12/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8197 - loss: 0.7207 - val_accuracy: 0.7889 - val_loss: 0.4529 - learning_rate: 0.0010
    Epoch 13/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8105 - loss: 0.7084 - val_accuracy: 0.8040 - val_loss: 0.4555 - learning_rate: 0.0010
    Epoch 14/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8214 - loss: 0.7002 - val_accuracy: 0.8090 - val_loss: 0.4481 - learning_rate: 0.0010
    Epoch 15/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8164 - loss: 0.7116 - val_accuracy: 0.8065 - val_loss: 0.4463 - learning_rate: 0.0010
    Epoch 16/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8139 - loss: 0.7000 - val_accuracy: 0.8065 - val_loss: 0.4397 - learning_rate: 0.0010
    Epoch 17/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8306 - loss: 0.6965 - val_accuracy: 0.8141 - val_loss: 0.4525 - learning_rate: 0.0010
    Epoch 18/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.8205 - loss: 0.6943 - val_accuracy: 0.8116 - val_loss: 0.4443 - learning_rate: 0.0010
    Epoch 19/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.8189 - loss: 0.6801 - val_accuracy: 0.7915 - val_loss: 0.4405 - learning_rate: 0.0010
    Epoch 20/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8280 - loss: 0.6670 - val_accuracy: 0.8065 - val_loss: 0.4304 - learning_rate: 0.0010
    Epoch 21/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8289 - loss: 0.6742 - val_accuracy: 0.8065 - val_loss: 0.4392 - learning_rate: 0.0010
    Epoch 22/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8331 - loss: 0.6657 - val_accuracy: 0.8065 - val_loss: 0.4300 - learning_rate: 0.0010
    Epoch 23/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8306 - loss: 0.6393 - val_accuracy: 0.8015 - val_loss: 0.4172 - learning_rate: 0.0010
    Epoch 24/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8289 - loss: 0.6579 - val_accuracy: 0.8191 - val_loss: 0.4116 - learning_rate: 0.0010
    Epoch 25/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8230 - loss: 0.6542 - val_accuracy: 0.8191 - val_loss: 0.4163 - learning_rate: 0.0010
    Epoch 26/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8414 - loss: 0.6305 - val_accuracy: 0.8191 - val_loss: 0.4102 - learning_rate: 0.0010
    Epoch 27/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8356 - loss: 0.6280 - val_accuracy: 0.8266 - val_loss: 0.3944 - learning_rate: 0.0010
    Epoch 28/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8372 - loss: 0.6417 - val_accuracy: 0.8266 - val_loss: 0.3883 - learning_rate: 0.0010
    Epoch 29/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8464 - loss: 0.6163 - val_accuracy: 0.8216 - val_loss: 0.3688 - learning_rate: 0.0010
    Epoch 30/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8548 - loss: 0.5900 - val_accuracy: 0.8266 - val_loss: 0.3520 - learning_rate: 0.0010
    Epoch 31/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8639 - loss: 0.5745 - val_accuracy: 0.8543 - val_loss: 0.3196 - learning_rate: 0.0010
    Epoch 32/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8740 - loss: 0.5603 - val_accuracy: 0.8920 - val_loss: 0.2863 - learning_rate: 0.0010
    Epoch 33/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8823 - loss: 0.5653 - val_accuracy: 0.8794 - val_loss: 0.2906 - learning_rate: 0.0010
    Epoch 34/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8848 - loss: 0.5455 - val_accuracy: 0.8693 - val_loss: 0.2870 - learning_rate: 0.0010
    Epoch 35/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8790 - loss: 0.5320 - val_accuracy: 0.8995 - val_loss: 0.2626 - learning_rate: 0.0010
    Epoch 36/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8873 - loss: 0.5147 - val_accuracy: 0.9095 - val_loss: 0.2566 - learning_rate: 0.0010
    Epoch 37/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8932 - loss: 0.5062 - val_accuracy: 0.8970 - val_loss: 0.2602 - learning_rate: 0.0010
    Epoch 38/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8965 - loss: 0.4819 - val_accuracy: 0.9070 - val_loss: 0.2478 - learning_rate: 0.0010
    Epoch 39/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8923 - loss: 0.4773 - val_accuracy: 0.8819 - val_loss: 0.2574 - learning_rate: 0.0010
    Epoch 40/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.8881 - loss: 0.4846 - val_accuracy: 0.8970 - val_loss: 0.2478 - learning_rate: 0.0010
    Epoch 41/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8982 - loss: 0.4584 - val_accuracy: 0.9070 - val_loss: 0.2416 - learning_rate: 0.0010
    Epoch 42/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8990 - loss: 0.4626 - val_accuracy: 0.9070 - val_loss: 0.2353 - learning_rate: 0.0010
    Epoch 43/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8998 - loss: 0.4996 - val_accuracy: 0.9146 - val_loss: 0.2338 - learning_rate: 0.0010
    Epoch 44/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8806 - loss: 0.5697 - val_accuracy: 0.9121 - val_loss: 0.2596 - learning_rate: 0.0010
    Epoch 45/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8397 - loss: 0.6442 - val_accuracy: 0.6683 - val_loss: 0.5476 - learning_rate: 0.0010
    Epoch 46/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8381 - loss: 0.6683 - val_accuracy: 0.8392 - val_loss: 0.3720 - learning_rate: 0.0010
    Epoch 47/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8881 - loss: 0.5150 - val_accuracy: 0.9020 - val_loss: 0.2587 - learning_rate: 0.0010
    Epoch 48/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8998 - loss: 0.4846 - val_accuracy: 0.9020 - val_loss: 0.2427 - learning_rate: 0.0010
    Epoch 49/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8957 - loss: 0.4636 - val_accuracy: 0.8970 - val_loss: 0.2475 - learning_rate: 0.0010
    Epoch 50/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9048 - loss: 0.4491 - val_accuracy: 0.8945 - val_loss: 0.2395 - learning_rate: 0.0010
    Epoch 51/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9048 - loss: 0.4430 - val_accuracy: 0.8920 - val_loss: 0.2245 - learning_rate: 0.0010
    Epoch 52/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9032 - loss: 0.4444 - val_accuracy: 0.9196 - val_loss: 0.2197 - learning_rate: 0.0010
    Epoch 53/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9015 - loss: 0.4273 - val_accuracy: 0.9045 - val_loss: 0.2209 - learning_rate: 0.0010
    Epoch 54/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8957 - loss: 0.4390 - val_accuracy: 0.9045 - val_loss: 0.2243 - learning_rate: 0.0010
    Epoch 55/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8998 - loss: 0.4274 - val_accuracy: 0.9045 - val_loss: 0.2245 - learning_rate: 0.0010
    Epoch 56/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9023 - loss: 0.4166 - val_accuracy: 0.8945 - val_loss: 0.2285 - learning_rate: 0.0010
    Epoch 57/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 104ms/step - accuracy: 0.9040 - loss: 0.4056 - val_accuracy: 0.9146 - val_loss: 0.2189 - learning_rate: 0.0010
    Epoch 58/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 103ms/step - accuracy: 0.9023 - loss: 0.4265 - val_accuracy: 0.8995 - val_loss: 0.2210 - learning_rate: 0.0010
    Epoch 59/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9057 - loss: 0.4215 - val_accuracy: 0.9020 - val_loss: 0.2189 - learning_rate: 0.0010
    Epoch 60/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9015 - loss: 0.4073 - val_accuracy: 0.8945 - val_loss: 0.2243 - learning_rate: 0.0010
    Epoch 61/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9032 - loss: 0.4120 - val_accuracy: 0.9045 - val_loss: 0.2184 - learning_rate: 0.0010
    Epoch 62/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9073 - loss: 0.4053 - val_accuracy: 0.9045 - val_loss: 0.2154 - learning_rate: 0.0010
    Epoch 63/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8957 - loss: 0.4099 - val_accuracy: 0.9070 - val_loss: 0.2156 - learning_rate: 0.0010
    Epoch 64/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9040 - loss: 0.3948 - val_accuracy: 0.9045 - val_loss: 0.2137 - learning_rate: 0.0010
    Epoch 65/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9040 - loss: 0.3962 - val_accuracy: 0.9121 - val_loss: 0.2196 - learning_rate: 0.0010
    Epoch 66/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9124 - loss: 0.3763 - val_accuracy: 0.9121 - val_loss: 0.2176 - learning_rate: 0.0010
    Epoch 67/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9107 - loss: 0.3774 - val_accuracy: 0.9070 - val_loss: 0.2176 - learning_rate: 0.0010
    Epoch 68/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8990 - loss: 0.4020 - val_accuracy: 0.9070 - val_loss: 0.2139 - learning_rate: 0.0010
    Epoch 69/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.9007 - loss: 0.3975 - val_accuracy: 0.9070 - val_loss: 0.2085 - learning_rate: 0.0010
    Epoch 70/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9048 - loss: 0.3764 - val_accuracy: 0.9095 - val_loss: 0.2210 - learning_rate: 0.0010
    Epoch 71/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.9098 - loss: 0.3880 - val_accuracy: 0.9196 - val_loss: 0.2093 - learning_rate: 0.0010
    Epoch 72/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8982 - loss: 0.3914 - val_accuracy: 0.9070 - val_loss: 0.2065 - learning_rate: 0.0010
    Epoch 73/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9115 - loss: 0.3808 - val_accuracy: 0.9196 - val_loss: 0.2017 - learning_rate: 0.0010
    Epoch 74/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9132 - loss: 0.3743 - val_accuracy: 0.9196 - val_loss: 0.2082 - learning_rate: 0.0010
    Epoch 75/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9107 - loss: 0.3712 - val_accuracy: 0.9196 - val_loss: 0.2033 - learning_rate: 0.0010
    Epoch 76/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9098 - loss: 0.3842 - val_accuracy: 0.9196 - val_loss: 0.2054 - learning_rate: 0.0010
    Epoch 77/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9073 - loss: 0.3851 - val_accuracy: 0.9221 - val_loss: 0.2021 - learning_rate: 0.0010
    Epoch 78/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9132 - loss: 0.3783 - val_accuracy: 0.9196 - val_loss: 0.2045 - learning_rate: 0.0010
    Epoch 79/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9082 - loss: 0.3769 - val_accuracy: 0.9196 - val_loss: 0.2027 - learning_rate: 0.0010
    Epoch 80/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9098 - loss: 0.3838 - val_accuracy: 0.8894 - val_loss: 0.2157 - learning_rate: 0.0010
    Epoch 81/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9032 - loss: 0.3659 - val_accuracy: 0.9246 - val_loss: 0.2064 - learning_rate: 0.0010
    Epoch 82/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9090 - loss: 0.3633 - val_accuracy: 0.9121 - val_loss: 0.2091 - learning_rate: 5.0000e-04
    Epoch 83/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9082 - loss: 0.3765 - val_accuracy: 0.8995 - val_loss: 0.2082 - learning_rate: 5.0000e-04
    Epoch 84/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9073 - loss: 0.3711 - val_accuracy: 0.8995 - val_loss: 0.2076 - learning_rate: 5.0000e-04
    Epoch 85/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9215 - loss: 0.3721 - val_accuracy: 0.8970 - val_loss: 0.2126 - learning_rate: 5.0000e-04
    Epoch 86/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9140 - loss: 0.3713 - val_accuracy: 0.8995 - val_loss: 0.2063 - learning_rate: 5.0000e-04
    Epoch 87/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9132 - loss: 0.3618 - val_accuracy: 0.9070 - val_loss: 0.2045 - learning_rate: 5.0000e-04
    Epoch 88/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9149 - loss: 0.3706 - val_accuracy: 0.9045 - val_loss: 0.2128 - learning_rate: 5.0000e-04
    Epoch 89/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9140 - loss: 0.3715 - val_accuracy: 0.9070 - val_loss: 0.2109 - learning_rate: 5.0000e-04
    Epoch 90/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9165 - loss: 0.3721 - val_accuracy: 0.8894 - val_loss: 0.2375 - learning_rate: 2.5000e-04
    Epoch 91/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9207 - loss: 0.3588 - val_accuracy: 0.8894 - val_loss: 0.2337 - learning_rate: 2.5000e-04
    Epoch 92/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9132 - loss: 0.3603 - val_accuracy: 0.8819 - val_loss: 0.2344 - learning_rate: 2.5000e-04
    Epoch 93/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9215 - loss: 0.3585 - val_accuracy: 0.8894 - val_loss: 0.2303 - learning_rate: 2.5000e-04
    


    
![png](BiSweep-GRU_modulo_fase_c0_files/BiSweep-GRU_modulo_fase_c0_5_9.png)
    


    
    ==========================================================================================
    Entrenando experimento: bisweep_gru_binario_z_fa_e1_e2_c0boost_5_0
    ==========================================================================================
    Epoch 1/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m7s[0m 105ms/step - accuracy: 0.6461 - loss: 1.1886 - val_accuracy: 0.6709 - val_loss: 0.6234 - learning_rate: 0.0010
    Epoch 2/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.6361 - loss: 1.0813 - val_accuracy: 0.7236 - val_loss: 0.5830 - learning_rate: 0.0010
    Epoch 3/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.6870 - loss: 1.0043 - val_accuracy: 0.7814 - val_loss: 0.5547 - learning_rate: 0.0010
    Epoch 4/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.7195 - loss: 0.9535 - val_accuracy: 0.7613 - val_loss: 0.5305 - learning_rate: 0.0010
    Epoch 5/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.7387 - loss: 0.9004 - val_accuracy: 0.7236 - val_loss: 0.5440 - learning_rate: 0.0010
    Epoch 6/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.7396 - loss: 0.8969 - val_accuracy: 0.7789 - val_loss: 0.5129 - learning_rate: 0.0010
    Epoch 7/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.7371 - loss: 0.8671 - val_accuracy: 0.7688 - val_loss: 0.5249 - learning_rate: 0.0010
    Epoch 8/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.7713 - loss: 0.8582 - val_accuracy: 0.7814 - val_loss: 0.5124 - learning_rate: 0.0010
    Epoch 9/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.7696 - loss: 0.8334 - val_accuracy: 0.7764 - val_loss: 0.5046 - learning_rate: 0.0010
    Epoch 10/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.7755 - loss: 0.8261 - val_accuracy: 0.7714 - val_loss: 0.5060 - learning_rate: 0.0010
    Epoch 11/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.7796 - loss: 0.8178 - val_accuracy: 0.7462 - val_loss: 0.5059 - learning_rate: 0.0010
    Epoch 12/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.7755 - loss: 0.8120 - val_accuracy: 0.7613 - val_loss: 0.5012 - learning_rate: 0.0010
    Epoch 13/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.7871 - loss: 0.7876 - val_accuracy: 0.7588 - val_loss: 0.4927 - learning_rate: 0.0010
    Epoch 14/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.7830 - loss: 0.7947 - val_accuracy: 0.7563 - val_loss: 0.4962 - learning_rate: 0.0010
    Epoch 15/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.7905 - loss: 0.8016 - val_accuracy: 0.7588 - val_loss: 0.4884 - learning_rate: 0.0010
    Epoch 16/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.7896 - loss: 0.7862 - val_accuracy: 0.7663 - val_loss: 0.4785 - learning_rate: 0.0010
    Epoch 17/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8130 - loss: 0.7821 - val_accuracy: 0.7739 - val_loss: 0.4768 - learning_rate: 0.0010
    Epoch 18/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8005 - loss: 0.7705 - val_accuracy: 0.7663 - val_loss: 0.4705 - learning_rate: 0.0010
    Epoch 19/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.7930 - loss: 0.7872 - val_accuracy: 0.7688 - val_loss: 0.4652 - learning_rate: 0.0010
    Epoch 20/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8022 - loss: 0.7634 - val_accuracy: 0.7789 - val_loss: 0.4621 - learning_rate: 0.0010
    Epoch 21/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.8088 - loss: 0.7411 - val_accuracy: 0.7814 - val_loss: 0.4486 - learning_rate: 0.0010
    Epoch 22/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8063 - loss: 0.7480 - val_accuracy: 0.7864 - val_loss: 0.4481 - learning_rate: 0.0010
    Epoch 23/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 90ms/step - accuracy: 0.8130 - loss: 0.7352 - val_accuracy: 0.7714 - val_loss: 0.4549 - learning_rate: 0.0010
    Epoch 24/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8105 - loss: 0.7179 - val_accuracy: 0.8040 - val_loss: 0.4342 - learning_rate: 0.0010
    Epoch 25/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8122 - loss: 0.7136 - val_accuracy: 0.8065 - val_loss: 0.4250 - learning_rate: 0.0010
    Epoch 26/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8139 - loss: 0.7109 - val_accuracy: 0.8166 - val_loss: 0.3972 - learning_rate: 0.0010
    Epoch 27/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8247 - loss: 0.7195 - val_accuracy: 0.8065 - val_loss: 0.4068 - learning_rate: 0.0010
    Epoch 28/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8280 - loss: 0.6956 - val_accuracy: 0.8166 - val_loss: 0.3999 - learning_rate: 0.0010
    Epoch 29/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8214 - loss: 0.6962 - val_accuracy: 0.8241 - val_loss: 0.3865 - learning_rate: 0.0010
    Epoch 30/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8280 - loss: 0.6767 - val_accuracy: 0.8317 - val_loss: 0.3710 - learning_rate: 0.0010
    Epoch 31/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8222 - loss: 0.6756 - val_accuracy: 0.8291 - val_loss: 0.3428 - learning_rate: 0.0010
    Epoch 32/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 92ms/step - accuracy: 0.8414 - loss: 0.6499 - val_accuracy: 0.8317 - val_loss: 0.3443 - learning_rate: 0.0010
    Epoch 33/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8272 - loss: 0.6597 - val_accuracy: 0.8543 - val_loss: 0.3264 - learning_rate: 0.0010
    Epoch 34/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8406 - loss: 0.6265 - val_accuracy: 0.8568 - val_loss: 0.3306 - learning_rate: 0.0010
    Epoch 35/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8464 - loss: 0.6163 - val_accuracy: 0.8744 - val_loss: 0.2958 - learning_rate: 0.0010
    Epoch 36/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8514 - loss: 0.5919 - val_accuracy: 0.8618 - val_loss: 0.3111 - learning_rate: 0.0010
    Epoch 37/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8422 - loss: 0.6000 - val_accuracy: 0.8769 - val_loss: 0.2736 - learning_rate: 0.0010
    Epoch 38/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8573 - loss: 0.5705 - val_accuracy: 0.8869 - val_loss: 0.2804 - learning_rate: 0.0010
    Epoch 39/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8481 - loss: 0.5592 - val_accuracy: 0.8794 - val_loss: 0.2811 - learning_rate: 0.0010
    Epoch 40/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.8648 - loss: 0.5280 - val_accuracy: 0.8894 - val_loss: 0.2634 - learning_rate: 0.0010
    Epoch 41/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8656 - loss: 0.5220 - val_accuracy: 0.8995 - val_loss: 0.2631 - learning_rate: 0.0010
    Epoch 42/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8698 - loss: 0.5099 - val_accuracy: 0.8920 - val_loss: 0.2488 - learning_rate: 0.0010
    Epoch 43/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8765 - loss: 0.5004 - val_accuracy: 0.9045 - val_loss: 0.2376 - learning_rate: 0.0010
    Epoch 44/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.8865 - loss: 0.4779 - val_accuracy: 0.9045 - val_loss: 0.2547 - learning_rate: 0.0010
    Epoch 45/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8790 - loss: 0.4786 - val_accuracy: 0.9045 - val_loss: 0.2463 - learning_rate: 0.0010
    Epoch 46/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8781 - loss: 0.4776 - val_accuracy: 0.9121 - val_loss: 0.2358 - learning_rate: 0.0010
    Epoch 47/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8815 - loss: 0.4740 - val_accuracy: 0.8844 - val_loss: 0.2484 - learning_rate: 0.0010
    Epoch 48/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8756 - loss: 0.4737 - val_accuracy: 0.9196 - val_loss: 0.2297 - learning_rate: 0.0010
    Epoch 49/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8798 - loss: 0.4665 - val_accuracy: 0.9171 - val_loss: 0.2366 - learning_rate: 0.0010
    Epoch 50/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8865 - loss: 0.4524 - val_accuracy: 0.9196 - val_loss: 0.2370 - learning_rate: 0.0010
    Epoch 51/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.8881 - loss: 0.4487 - val_accuracy: 0.9221 - val_loss: 0.2198 - learning_rate: 0.0010
    Epoch 52/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 92ms/step - accuracy: 0.8856 - loss: 0.4571 - val_accuracy: 0.8744 - val_loss: 0.2620 - learning_rate: 0.0010
    Epoch 53/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8781 - loss: 0.4383 - val_accuracy: 0.9246 - val_loss: 0.2174 - learning_rate: 0.0010
    Epoch 54/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8890 - loss: 0.4260 - val_accuracy: 0.9045 - val_loss: 0.2406 - learning_rate: 0.0010
    Epoch 55/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 92ms/step - accuracy: 0.8915 - loss: 0.4327 - val_accuracy: 0.9221 - val_loss: 0.2071 - learning_rate: 0.0010
    Epoch 56/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8898 - loss: 0.4351 - val_accuracy: 0.9221 - val_loss: 0.2221 - learning_rate: 0.0010
    Epoch 57/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.8856 - loss: 0.4238 - val_accuracy: 0.9095 - val_loss: 0.2227 - learning_rate: 0.0010
    Epoch 58/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8940 - loss: 0.4191 - val_accuracy: 0.9246 - val_loss: 0.2151 - learning_rate: 0.0010
    Epoch 59/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.8865 - loss: 0.4165 - val_accuracy: 0.8920 - val_loss: 0.2315 - learning_rate: 0.0010
    Epoch 60/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8965 - loss: 0.4055 - val_accuracy: 0.9171 - val_loss: 0.2075 - learning_rate: 0.0010
    Epoch 61/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9023 - loss: 0.3944 - val_accuracy: 0.8869 - val_loss: 0.2335 - learning_rate: 0.0010
    Epoch 62/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9015 - loss: 0.4073 - val_accuracy: 0.9146 - val_loss: 0.2182 - learning_rate: 0.0010
    Epoch 63/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8948 - loss: 0.4086 - val_accuracy: 0.9121 - val_loss: 0.2255 - learning_rate: 0.0010
    Epoch 64/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.8990 - loss: 0.3890 - val_accuracy: 0.9095 - val_loss: 0.2122 - learning_rate: 5.0000e-04
    Epoch 65/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.8982 - loss: 0.3897 - val_accuracy: 0.9347 - val_loss: 0.1980 - learning_rate: 5.0000e-04
    Epoch 66/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8957 - loss: 0.3968 - val_accuracy: 0.9322 - val_loss: 0.2018 - learning_rate: 5.0000e-04
    Epoch 67/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8940 - loss: 0.3963 - val_accuracy: 0.9322 - val_loss: 0.2000 - learning_rate: 5.0000e-04
    Epoch 68/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9023 - loss: 0.3919 - val_accuracy: 0.8995 - val_loss: 0.2140 - learning_rate: 5.0000e-04
    Epoch 69/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 92ms/step - accuracy: 0.9015 - loss: 0.3863 - val_accuracy: 0.9146 - val_loss: 0.2148 - learning_rate: 5.0000e-04
    Epoch 70/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9007 - loss: 0.3844 - val_accuracy: 0.9146 - val_loss: 0.2109 - learning_rate: 5.0000e-04
    Epoch 71/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.8998 - loss: 0.3873 - val_accuracy: 0.9372 - val_loss: 0.1993 - learning_rate: 5.0000e-04
    Epoch 72/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8932 - loss: 0.3947 - val_accuracy: 0.9146 - val_loss: 0.2040 - learning_rate: 5.0000e-04
    Epoch 73/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.8965 - loss: 0.3797 - val_accuracy: 0.9347 - val_loss: 0.1986 - learning_rate: 5.0000e-04
    Epoch 74/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9098 - loss: 0.3926 - val_accuracy: 0.8844 - val_loss: 0.2509 - learning_rate: 2.5000e-04
    Epoch 75/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9048 - loss: 0.3803 - val_accuracy: 0.8970 - val_loss: 0.2398 - learning_rate: 2.5000e-04
    Epoch 76/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9065 - loss: 0.3817 - val_accuracy: 0.8970 - val_loss: 0.2410 - learning_rate: 2.5000e-04
    Epoch 77/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9082 - loss: 0.3845 - val_accuracy: 0.8844 - val_loss: 0.2454 - learning_rate: 2.5000e-04
    Epoch 78/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9107 - loss: 0.3782 - val_accuracy: 0.8844 - val_loss: 0.2459 - learning_rate: 2.5000e-04
    Epoch 79/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9073 - loss: 0.3704 - val_accuracy: 0.8844 - val_loss: 0.2551 - learning_rate: 2.5000e-04
    Epoch 80/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9065 - loss: 0.3846 - val_accuracy: 0.8970 - val_loss: 0.2423 - learning_rate: 2.5000e-04
    Epoch 81/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.9107 - loss: 0.3761 - val_accuracy: 0.8970 - val_loss: 0.2380 - learning_rate: 2.5000e-04
    Epoch 82/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9149 - loss: 0.3735 - val_accuracy: 0.8844 - val_loss: 0.2537 - learning_rate: 1.2500e-04
    Epoch 83/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9140 - loss: 0.3741 - val_accuracy: 0.8844 - val_loss: 0.2578 - learning_rate: 1.2500e-04
    Epoch 84/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9090 - loss: 0.3683 - val_accuracy: 0.8844 - val_loss: 0.2494 - learning_rate: 1.2500e-04
    Epoch 85/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9090 - loss: 0.3672 - val_accuracy: 0.8844 - val_loss: 0.2482 - learning_rate: 1.2500e-04
    


    
![png](BiSweep-GRU_modulo_fase_c0_files/BiSweep-GRU_modulo_fase_c0_5_11.png)
    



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
      <th>run_name</th>
      <th>c0_boost</th>
      <th>val_accuracy</th>
      <th>val_c0_precision</th>
      <th>val_c0_recall</th>
      <th>val_c0_f1</th>
      <th>val_no_c0_precision</th>
      <th>val_no_c0_recall</th>
      <th>val_no_c0_f1</th>
      <th>test_accuracy</th>
      <th>test_c0_precision</th>
      <th>test_c0_recall</th>
      <th>test_c0_f1</th>
      <th>test_no_c0_precision</th>
      <th>test_no_c0_recall</th>
      <th>test_no_c0_f1</th>
      <th>epochs_trained</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>bisweep_gru_binario_z_fa_e1_e2_c0boost_1_0</td>
      <td>1.0</td>
      <td>0.932161</td>
      <td>0.981818</td>
      <td>0.6750</td>
      <td>0.800000</td>
      <td>0.924198</td>
      <td>0.996855</td>
      <td>0.959153</td>
      <td>0.9500</td>
      <td>0.941176</td>
      <td>0.8000</td>
      <td>0.864865</td>
      <td>0.951807</td>
      <td>0.98750</td>
      <td>0.969325</td>
      <td>150</td>
    </tr>
    <tr>
      <th>3</th>
      <td>bisweep_gru_binario_z_fa_e1_e2_c0boost_3_0</td>
      <td>3.0</td>
      <td>0.924623</td>
      <td>0.946429</td>
      <td>0.6625</td>
      <td>0.779412</td>
      <td>0.921053</td>
      <td>0.990566</td>
      <td>0.954545</td>
      <td>0.9300</td>
      <td>0.861111</td>
      <td>0.7750</td>
      <td>0.815789</td>
      <td>0.945122</td>
      <td>0.96875</td>
      <td>0.956790</td>
      <td>93</td>
    </tr>
    <tr>
      <th>1</th>
      <td>bisweep_gru_binario_z_fa_e1_e2_c0boost_1_5</td>
      <td>1.5</td>
      <td>0.922111</td>
      <td>0.929825</td>
      <td>0.6625</td>
      <td>0.773723</td>
      <td>0.920821</td>
      <td>0.987421</td>
      <td>0.952959</td>
      <td>0.9225</td>
      <td>0.901639</td>
      <td>0.6875</td>
      <td>0.780142</td>
      <td>0.926254</td>
      <td>0.98125</td>
      <td>0.952959</td>
      <td>79</td>
    </tr>
    <tr>
      <th>4</th>
      <td>bisweep_gru_binario_z_fa_e1_e2_c0boost_4_0</td>
      <td>4.0</td>
      <td>0.919598</td>
      <td>0.913793</td>
      <td>0.6625</td>
      <td>0.768116</td>
      <td>0.920588</td>
      <td>0.984277</td>
      <td>0.951368</td>
      <td>0.9200</td>
      <td>0.815789</td>
      <td>0.7750</td>
      <td>0.794872</td>
      <td>0.944444</td>
      <td>0.95625</td>
      <td>0.950311</td>
      <td>93</td>
    </tr>
    <tr>
      <th>2</th>
      <td>bisweep_gru_binario_z_fa_e1_e2_c0boost_2_0</td>
      <td>2.0</td>
      <td>0.914573</td>
      <td>0.848485</td>
      <td>0.7000</td>
      <td>0.767123</td>
      <td>0.927711</td>
      <td>0.968553</td>
      <td>0.947692</td>
      <td>0.9350</td>
      <td>0.885714</td>
      <td>0.7750</td>
      <td>0.826667</td>
      <td>0.945455</td>
      <td>0.97500</td>
      <td>0.960000</td>
      <td>119</td>
    </tr>
    <tr>
      <th>5</th>
      <td>bisweep_gru_binario_z_fa_e1_e2_c0boost_5_0</td>
      <td>5.0</td>
      <td>0.934673</td>
      <td>0.846154</td>
      <td>0.8250</td>
      <td>0.835443</td>
      <td>0.956250</td>
      <td>0.962264</td>
      <td>0.959248</td>
      <td>0.8750</td>
      <td>0.653061</td>
      <td>0.8000</td>
      <td>0.719101</td>
      <td>0.947020</td>
      <td>0.89375</td>
      <td>0.919614</td>
      <td>85</td>
    </tr>
  </tbody>
</table>
</div>



```python
best_run_name = results_df.iloc[0]['run_name']
best_info = trained_models[best_run_name]

print(f'Mejor experimento según precision(C0) en validación: {best_run_name}')
print('\nReporte en validación:')
display(pd.DataFrame(best_info['val_report']).T)
print('\nReporte en test:')
display(pd.DataFrame(best_info['test_report']).T)

_ = plot_confusion(
    y_true=y_test,
    y_pred=best_info['test_pred'],
    class_names=label_encoder.classes_.astype(str),
    title=f'Matriz de confusión test - {best_run_name}',
)

summary = {
    'problem_type': 'binary_c0_vs_no_c0',
    'binary_labels': BINARY_LABELS,
    'best_run_name': best_run_name,
    'best_result': results_df.iloc[0].to_dict(),
    'all_results': results_df.to_dict(orient='records'),
    'split_lomos': {key: value.tolist() for key, value in split_lomos.items()},
    'feature_names': FEATURE_NAMES,
    'treatments_used': TREATMENTS_TO_KEEP,
    'epochs': EPOCHS,
    'patience': PATIENCE,
    'forward_dim': FORWARD_DIM,
    'backward_dim': BACKWARD_DIM,
}

with open(OUTPUT_DIR / 'resumen_bisweep_gru_binario_z_fa_e1_e2.json', 'w', encoding='utf-8') as file:
    json.dump(summary, file, ensure_ascii=False, indent=2)

print(f'Resumen guardado en: {OUTPUT_DIR.resolve()}')
```

    Mejor experimento según precision(C0) en validación: bisweep_gru_binario_z_fa_e1_e2_c0boost_1_0
    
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
      <th>C0</th>
      <td>0.981818</td>
      <td>0.675000</td>
      <td>0.800000</td>
      <td>80.000000</td>
    </tr>
    <tr>
      <th>NO_C0</th>
      <td>0.924198</td>
      <td>0.996855</td>
      <td>0.959153</td>
      <td>318.000000</td>
    </tr>
    <tr>
      <th>accuracy</th>
      <td>0.932161</td>
      <td>0.932161</td>
      <td>0.932161</td>
      <td>0.932161</td>
    </tr>
    <tr>
      <th>macro avg</th>
      <td>0.953008</td>
      <td>0.835928</td>
      <td>0.879576</td>
      <td>398.000000</td>
    </tr>
    <tr>
      <th>weighted avg</th>
      <td>0.935780</td>
      <td>0.932161</td>
      <td>0.927162</td>
      <td>398.000000</td>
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
      <th>C0</th>
      <td>0.941176</td>
      <td>0.80000</td>
      <td>0.864865</td>
      <td>80.00</td>
    </tr>
    <tr>
      <th>NO_C0</th>
      <td>0.951807</td>
      <td>0.98750</td>
      <td>0.969325</td>
      <td>320.00</td>
    </tr>
    <tr>
      <th>accuracy</th>
      <td>0.950000</td>
      <td>0.95000</td>
      <td>0.950000</td>
      <td>0.95</td>
    </tr>
    <tr>
      <th>macro avg</th>
      <td>0.946492</td>
      <td>0.89375</td>
      <td>0.917095</td>
      <td>400.00</td>
    </tr>
    <tr>
      <th>weighted avg</th>
      <td>0.949681</td>
      <td>0.95000</td>
      <td>0.948433</td>
      <td>400.00</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](BiSweep-GRU_modulo_fase_c0_files/BiSweep-GRU_modulo_fase_c0_6_4.png)
    


    Resumen guardado en: D:\Tesis_alejandra\datos_Pedro\resultados_bisweep_gru_binario_z_fa_e1_e2
    


```python
# Exploración de umbral sobre P(C0) sin reentrenar

c0_index = int(label_encoder.transform(['C0'])[0])
no_c0_index = int(label_encoder.transform(['NO_C0'])[0])

best_model = best_info.get('model')
if best_model is None:
    best_model = keras.models.load_model(OUTPUT_DIR / f'{best_run_name}.keras')

val_prob = best_model.predict(X_val, verbose=0)
test_prob = best_model.predict(X_test, verbose=0)

val_prob_c0 = val_prob[:, c0_index]
test_prob_c0 = test_prob[:, c0_index]

def predict_with_threshold(prob_c0: np.ndarray, threshold: float) -> np.ndarray:
    return np.where(prob_c0 >= threshold, c0_index, no_c0_index).astype(int)

def evaluate_threshold(y_true: np.ndarray, prob_c0: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = predict_with_threshold(prob_c0, threshold)
    report = get_report(y_true, y_pred, label_encoder)
    cm = confusion_matrix(y_true, y_pred, labels=[c0_index, no_c0_index])

    true_c0_as_no_c0 = int(cm[0, 1])
    true_no_c0_as_c0 = int(cm[1, 0])

    return {
        'threshold': float(threshold),
        'accuracy': float(report['accuracy']),
        'c0_precision': float(report['C0']['precision']),
        'c0_recall': float(report['C0']['recall']),
        'c0_f1': float(report['C0']['f1-score']),
        'no_c0_precision': float(report['NO_C0']['precision']),
        'no_c0_recall': float(report['NO_C0']['recall']),
        'no_c0_f1': float(report['NO_C0']['f1-score']),
        'false_c0_accepts': true_no_c0_as_c0,
        'false_c0_rejects': true_c0_as_no_c0,
    }

threshold_grid = np.round(np.arange(0.50, 1.00, 0.02), 2)
threshold_rows = []

for threshold in threshold_grid:
    val_metrics = evaluate_threshold(y_val, val_prob_c0, threshold)
    test_metrics = evaluate_threshold(y_test, test_prob_c0, threshold)

    row = {'threshold': float(threshold)}
    for key, value in val_metrics.items():
        if key != 'threshold':
            row[f'val_{key}'] = value
    for key, value in test_metrics.items():
        if key != 'threshold':
            row[f'test_{key}'] = value
    threshold_rows.append(row)

threshold_df = pd.DataFrame(threshold_rows).sort_values(
    ['val_false_c0_accepts', 'val_c0_precision', 'val_no_c0_recall', 'val_c0_recall'],
    ascending=[True, False, False, False],
    kind='mergesort',
).reset_index(drop=True)

threshold_df.to_csv(OUTPUT_DIR / 'exploracion_umbral_c0.csv', index=False)

print('Mejores umbrales según validación:')
display(
    threshold_df[[
        'threshold',
        'val_c0_precision',
        'val_c0_recall',
        'val_no_c0_recall',
        'val_false_c0_accepts',
        'test_c0_precision',
        'test_c0_recall',
        'test_no_c0_recall',
        'test_false_c0_accepts',
    ]].head(10)
 )

recommended_threshold = threshold_df.iloc[0]['threshold']
print(f'Umbral conservador sugerido: {recommended_threshold:.2f}')

test_pred_threshold = predict_with_threshold(test_prob_c0, recommended_threshold)
print('\nReporte en test con umbral sugerido:')
display(pd.DataFrame(get_report(y_test, test_pred_threshold, label_encoder)).T)

_ = plot_confusion(
    y_true=y_test,
    y_pred=test_pred_threshold,
    class_names=label_encoder.classes_.astype(str),
    title=f'Matriz de confusión test - {best_run_name} - umbral {recommended_threshold:.2f}',
)

print(f'Exploración de umbral guardada en: {OUTPUT_DIR / "exploracion_umbral_c0.csv"}')
```

    Mejores umbrales según validación:
    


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
      <th>threshold</th>
      <th>val_c0_precision</th>
      <th>val_c0_recall</th>
      <th>val_no_c0_recall</th>
      <th>val_false_c0_accepts</th>
      <th>test_c0_precision</th>
      <th>test_c0_recall</th>
      <th>test_no_c0_recall</th>
      <th>test_false_c0_accepts</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.72</td>
      <td>1.0</td>
      <td>0.6625</td>
      <td>1.0</td>
      <td>0</td>
      <td>1.0</td>
      <td>0.775</td>
      <td>1.0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.74</td>
      <td>1.0</td>
      <td>0.6625</td>
      <td>1.0</td>
      <td>0</td>
      <td>1.0</td>
      <td>0.750</td>
      <td>1.0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.76</td>
      <td>1.0</td>
      <td>0.6500</td>
      <td>1.0</td>
      <td>0</td>
      <td>1.0</td>
      <td>0.750</td>
      <td>1.0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.78</td>
      <td>1.0</td>
      <td>0.6500</td>
      <td>1.0</td>
      <td>0</td>
      <td>1.0</td>
      <td>0.750</td>
      <td>1.0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.80</td>
      <td>1.0</td>
      <td>0.6500</td>
      <td>1.0</td>
      <td>0</td>
      <td>1.0</td>
      <td>0.750</td>
      <td>1.0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>5</th>
      <td>0.82</td>
      <td>1.0</td>
      <td>0.6250</td>
      <td>1.0</td>
      <td>0</td>
      <td>1.0</td>
      <td>0.750</td>
      <td>1.0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>6</th>
      <td>0.84</td>
      <td>1.0</td>
      <td>0.6125</td>
      <td>1.0</td>
      <td>0</td>
      <td>1.0</td>
      <td>0.700</td>
      <td>1.0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>7</th>
      <td>0.86</td>
      <td>1.0</td>
      <td>0.6125</td>
      <td>1.0</td>
      <td>0</td>
      <td>1.0</td>
      <td>0.675</td>
      <td>1.0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>8</th>
      <td>0.88</td>
      <td>1.0</td>
      <td>0.6000</td>
      <td>1.0</td>
      <td>0</td>
      <td>1.0</td>
      <td>0.650</td>
      <td>1.0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>9</th>
      <td>0.90</td>
      <td>1.0</td>
      <td>0.5750</td>
      <td>1.0</td>
      <td>0</td>
      <td>1.0</td>
      <td>0.625</td>
      <td>1.0</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>


    Umbral conservador sugerido: 0.72
    
    Reporte en test con umbral sugerido:
    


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
      <th>C0</th>
      <td>1.000000</td>
      <td>0.7750</td>
      <td>0.873239</td>
      <td>80.000</td>
    </tr>
    <tr>
      <th>NO_C0</th>
      <td>0.946746</td>
      <td>1.0000</td>
      <td>0.972644</td>
      <td>320.000</td>
    </tr>
    <tr>
      <th>accuracy</th>
      <td>0.955000</td>
      <td>0.9550</td>
      <td>0.955000</td>
      <td>0.955</td>
    </tr>
    <tr>
      <th>macro avg</th>
      <td>0.973373</td>
      <td>0.8875</td>
      <td>0.922942</td>
      <td>400.000</td>
    </tr>
    <tr>
      <th>weighted avg</th>
      <td>0.957396</td>
      <td>0.9550</td>
      <td>0.952763</td>
      <td>400.000</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](BiSweep-GRU_modulo_fase_c0_files/BiSweep-GRU_modulo_fase_c0_7_4.png)
    


    Exploración de umbral guardada en: resultados_bisweep_gru_binario_z_fa_e1_e2\exploracion_umbral_c0.csv
    
