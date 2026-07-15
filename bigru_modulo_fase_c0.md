# BiGRU binario con Z, FA, e1 y e2

Este notebook se centra en la solución `BiGRU` para distinguir `C0` frente a `NO_C0`.

## Objetivo
Distinguir `C0` frente a `NO_C0`, donde `NO_C0 = C1 + C2 + C3 + C4`, usando `Z`, `FA`, `e1` y `e2`, manteniendo la partición por `lomo`.
La prioridad es maximizar la seguridad al detectar producto no descongelado, por lo que se monitoriza especialmente la `precision` de `C0`.

## Estrategia
- usar únicamente las congelaciones `C0` a `C4`
- colapsar el problema a binario: `C0` vs `NO_C0`
- construir secuencias de 401 muestras por `lomo` + `repetición` + `tratamiento_cod`
- entrenar una `BiGRU` con `Z`, `FA`, `e1` y `e2`
- probar varios pesos adicionales para la clase `C0`
- comparar los experimentos según `precision(C0)` en validación
- explorar umbrales sobre $P(C0)$ sin reentrenar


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
OUTPUT_DIR = Path('resultados_bigru_binario_z_fa_e1_e2')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEQ_LEN = 401
TEST_SIZE = 0.20
VAL_SIZE = 0.20
BATCH_SIZE = 32
EPOCHS = 150
PATIENCE = 20
EMBEDDING_DIM = 16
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
            'No se pudieron localizar estas columnas obligatorias: '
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

    grouped = work.groupby([columns['lomo'], columns['repeticion'], columns['target']], sort=False)
    skipped_by_length = 0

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
) -> tuple[tuple[np.ndarray, ...], dict[str, np.ndarray], dict[str, np.ndarray]]:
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
    masks = {'train': train_mask, 'val': val_mask, 'test': test_mask}
    split_lomos = {'train': np.unique(train_lomos), 'val': np.unique(val_lomos), 'test': np.unique(test_lomos)}
    return split_data, masks, split_lomos


def scale_sequences(X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray):
    scaler = StandardScaler()
    n_features = X_train.shape[-1]

    X_train_scaled = scaler.fit_transform(X_train.reshape(-1, n_features)).reshape(X_train.shape)
    X_val_scaled = scaler.transform(X_val.reshape(-1, n_features)).reshape(X_val.shape)
    X_test_scaled = scaler.transform(X_test.reshape(-1, n_features)).reshape(X_test.shape)
    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


def build_bigru_model(seq_len: int, n_features: int, n_classes: int) -> keras.Model:
    inputs = keras.Input(shape=(seq_len, n_features), name='sequence')
    x = keras.layers.Bidirectional(
        keras.layers.GRU(EMBEDDING_DIM // 2),
        name='sequence_encoder',
    )(inputs)
    x = keras.layers.Dense(16, activation='tanh', name='dense_intermedia')(x)
    x = keras.layers.Dropout(0.25, name='dropout')(x)
    outputs = keras.layers.Dense(n_classes, activation='softmax', name='classifier')(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name='bigru_classifier')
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

(X_train, X_val, X_test, y_train, y_val, y_test, lomo_train, lomo_val, lomo_test), masks, split_lomos = split_by_lomo(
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
joblib.dump(scaler, OUTPUT_DIR / 'sequence_scaler_bigru_binario_z_fa_e1_e2.joblib')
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
    




    ['resultados_bigru_binario_z_fa_e1_e2\\sequence_scaler_bigru_binario_z_fa_e1_e2.joblib']




```python
results = []
trained_models = {}

for c0_boost in C0_BOOST_VALUES:
    run_name = f"bigru_binario_z_fa_e1_e2_c0boost_{str(c0_boost).replace('.', '_')}"
    print('\n' + '=' * 90)
    print(f'Entrenando experimento: {run_name}')
    print('=' * 90)

    model = build_bigru_model(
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
results_df.to_csv(OUTPUT_DIR / 'comparacion_bigru_binario_z_fa_e1_e2.csv', index=False)
display(results_df)
```

    
    ==========================================================================================
    Entrenando experimento: bigru_binario_z_fa_e1_e2_c0boost_1_0
    ==========================================================================================
    Epoch 1/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m7s[0m 107ms/step - accuracy: 0.5242 - loss: 0.7578 - val_accuracy: 0.7739 - val_loss: 0.5318 - learning_rate: 0.0010
    Epoch 2/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8022 - loss: 0.4853 - val_accuracy: 0.7940 - val_loss: 0.5034 - learning_rate: 0.0010
    Epoch 3/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8189 - loss: 0.4667 - val_accuracy: 0.8065 - val_loss: 0.4750 - learning_rate: 0.0010
    Epoch 4/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.8331 - loss: 0.4106 - val_accuracy: 0.8116 - val_loss: 0.4486 - learning_rate: 0.0010
    Epoch 5/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.8447 - loss: 0.3829 - val_accuracy: 0.8141 - val_loss: 0.4201 - learning_rate: 0.0010
    Epoch 6/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 103ms/step - accuracy: 0.8606 - loss: 0.3597 - val_accuracy: 0.8317 - val_loss: 0.3960 - learning_rate: 0.0010
    Epoch 7/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.8623 - loss: 0.3449 - val_accuracy: 0.8367 - val_loss: 0.3819 - learning_rate: 0.0010
    Epoch 8/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8664 - loss: 0.3344 - val_accuracy: 0.8266 - val_loss: 0.3730 - learning_rate: 0.0010
    Epoch 9/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8606 - loss: 0.3268 - val_accuracy: 0.8291 - val_loss: 0.3668 - learning_rate: 0.0010
    Epoch 10/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8715 - loss: 0.3212 - val_accuracy: 0.8191 - val_loss: 0.3613 - learning_rate: 0.0010
    Epoch 11/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8698 - loss: 0.3231 - val_accuracy: 0.8342 - val_loss: 0.3606 - learning_rate: 0.0010
    Epoch 12/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8656 - loss: 0.3165 - val_accuracy: 0.8367 - val_loss: 0.3550 - learning_rate: 0.0010
    Epoch 13/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8706 - loss: 0.3201 - val_accuracy: 0.8367 - val_loss: 0.3527 - learning_rate: 0.0010
    Epoch 14/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8748 - loss: 0.3198 - val_accuracy: 0.8367 - val_loss: 0.3497 - learning_rate: 0.0010
    Epoch 15/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8815 - loss: 0.3100 - val_accuracy: 0.8317 - val_loss: 0.3474 - learning_rate: 0.0010
    Epoch 16/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.8831 - loss: 0.3112 - val_accuracy: 0.8392 - val_loss: 0.3451 - learning_rate: 0.0010
    Epoch 17/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8756 - loss: 0.3082 - val_accuracy: 0.8417 - val_loss: 0.3433 - learning_rate: 0.0010
    Epoch 18/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8856 - loss: 0.3033 - val_accuracy: 0.8492 - val_loss: 0.3397 - learning_rate: 0.0010
    Epoch 19/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8840 - loss: 0.3053 - val_accuracy: 0.8492 - val_loss: 0.3364 - learning_rate: 0.0010
    Epoch 20/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.8798 - loss: 0.2990 - val_accuracy: 0.8417 - val_loss: 0.3336 - learning_rate: 0.0010
    Epoch 21/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8773 - loss: 0.2976 - val_accuracy: 0.8668 - val_loss: 0.3289 - learning_rate: 0.0010
    Epoch 22/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8773 - loss: 0.2936 - val_accuracy: 0.8719 - val_loss: 0.3202 - learning_rate: 0.0010
    Epoch 23/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.8915 - loss: 0.2932 - val_accuracy: 0.8744 - val_loss: 0.3049 - learning_rate: 0.0010
    Epoch 24/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.8923 - loss: 0.2745 - val_accuracy: 0.9045 - val_loss: 0.2869 - learning_rate: 0.0010
    Epoch 25/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 105ms/step - accuracy: 0.8940 - loss: 0.2781 - val_accuracy: 0.8920 - val_loss: 0.3020 - learning_rate: 0.0010
    Epoch 26/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8940 - loss: 0.2737 - val_accuracy: 0.8945 - val_loss: 0.2811 - learning_rate: 0.0010
    Epoch 27/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8957 - loss: 0.2717 - val_accuracy: 0.8995 - val_loss: 0.2746 - learning_rate: 0.0010
    Epoch 28/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9057 - loss: 0.2619 - val_accuracy: 0.9095 - val_loss: 0.2592 - learning_rate: 0.0010
    Epoch 29/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9007 - loss: 0.2687 - val_accuracy: 0.9070 - val_loss: 0.2578 - learning_rate: 0.0010
    Epoch 30/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9090 - loss: 0.2560 - val_accuracy: 0.9070 - val_loss: 0.2515 - learning_rate: 0.0010
    Epoch 31/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9124 - loss: 0.2559 - val_accuracy: 0.9045 - val_loss: 0.2655 - learning_rate: 0.0010
    Epoch 32/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9048 - loss: 0.2566 - val_accuracy: 0.9070 - val_loss: 0.2551 - learning_rate: 0.0010
    Epoch 33/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9149 - loss: 0.2455 - val_accuracy: 0.9020 - val_loss: 0.2541 - learning_rate: 0.0010
    Epoch 34/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9182 - loss: 0.2422 - val_accuracy: 0.9045 - val_loss: 0.2520 - learning_rate: 0.0010
    Epoch 35/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9149 - loss: 0.2376 - val_accuracy: 0.9045 - val_loss: 0.2514 - learning_rate: 0.0010
    Epoch 36/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9149 - loss: 0.2345 - val_accuracy: 0.9070 - val_loss: 0.2495 - learning_rate: 0.0010
    Epoch 37/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9165 - loss: 0.2317 - val_accuracy: 0.9095 - val_loss: 0.2443 - learning_rate: 0.0010
    Epoch 38/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9132 - loss: 0.2418 - val_accuracy: 0.9121 - val_loss: 0.2480 - learning_rate: 0.0010
    Epoch 39/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9157 - loss: 0.2243 - val_accuracy: 0.9121 - val_loss: 0.2379 - learning_rate: 0.0010
    Epoch 40/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9165 - loss: 0.2194 - val_accuracy: 0.9121 - val_loss: 0.2328 - learning_rate: 0.0010
    Epoch 41/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.9207 - loss: 0.2169 - val_accuracy: 0.9221 - val_loss: 0.2256 - learning_rate: 0.0010
    Epoch 42/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9199 - loss: 0.2304 - val_accuracy: 0.9146 - val_loss: 0.2293 - learning_rate: 0.0010
    Epoch 43/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9182 - loss: 0.2207 - val_accuracy: 0.9196 - val_loss: 0.2339 - learning_rate: 0.0010
    Epoch 44/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9224 - loss: 0.2102 - val_accuracy: 0.9196 - val_loss: 0.2260 - learning_rate: 0.0010
    Epoch 45/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9174 - loss: 0.2088 - val_accuracy: 0.9196 - val_loss: 0.2224 - learning_rate: 0.0010
    Epoch 46/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9215 - loss: 0.2137 - val_accuracy: 0.9196 - val_loss: 0.2188 - learning_rate: 0.0010
    Epoch 47/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9190 - loss: 0.2177 - val_accuracy: 0.9196 - val_loss: 0.2203 - learning_rate: 0.0010
    Epoch 48/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9240 - loss: 0.2121 - val_accuracy: 0.9221 - val_loss: 0.2241 - learning_rate: 0.0010
    Epoch 49/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9257 - loss: 0.2068 - val_accuracy: 0.9171 - val_loss: 0.2371 - learning_rate: 0.0010
    Epoch 50/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 103ms/step - accuracy: 0.9265 - loss: 0.2072 - val_accuracy: 0.9221 - val_loss: 0.2217 - learning_rate: 0.0010
    Epoch 51/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9257 - loss: 0.2060 - val_accuracy: 0.9171 - val_loss: 0.2343 - learning_rate: 0.0010
    Epoch 52/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 104ms/step - accuracy: 0.9299 - loss: 0.2016 - val_accuracy: 0.9221 - val_loss: 0.2256 - learning_rate: 0.0010
    Epoch 53/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9274 - loss: 0.2035 - val_accuracy: 0.9221 - val_loss: 0.2137 - learning_rate: 0.0010
    Epoch 54/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9224 - loss: 0.2088 - val_accuracy: 0.9221 - val_loss: 0.2230 - learning_rate: 0.0010
    Epoch 55/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9257 - loss: 0.2023 - val_accuracy: 0.9196 - val_loss: 0.2368 - learning_rate: 0.0010
    Epoch 56/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9290 - loss: 0.1939 - val_accuracy: 0.9246 - val_loss: 0.2133 - learning_rate: 0.0010
    Epoch 57/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9257 - loss: 0.1967 - val_accuracy: 0.9246 - val_loss: 0.2237 - learning_rate: 0.0010
    Epoch 58/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9265 - loss: 0.1905 - val_accuracy: 0.9246 - val_loss: 0.2157 - learning_rate: 0.0010
    Epoch 59/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9307 - loss: 0.1942 - val_accuracy: 0.9271 - val_loss: 0.2234 - learning_rate: 0.0010
    Epoch 60/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9290 - loss: 0.1921 - val_accuracy: 0.9221 - val_loss: 0.2122 - learning_rate: 0.0010
    Epoch 61/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9324 - loss: 0.1883 - val_accuracy: 0.9246 - val_loss: 0.2213 - learning_rate: 0.0010
    Epoch 62/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9341 - loss: 0.1879 - val_accuracy: 0.9246 - val_loss: 0.2114 - learning_rate: 0.0010
    Epoch 63/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9316 - loss: 0.1897 - val_accuracy: 0.9246 - val_loss: 0.2174 - learning_rate: 0.0010
    Epoch 64/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9307 - loss: 0.1944 - val_accuracy: 0.9221 - val_loss: 0.2072 - learning_rate: 0.0010
    Epoch 65/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9399 - loss: 0.1914 - val_accuracy: 0.9246 - val_loss: 0.2164 - learning_rate: 0.0010
    Epoch 66/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9407 - loss: 0.1802 - val_accuracy: 0.9271 - val_loss: 0.2075 - learning_rate: 0.0010
    Epoch 67/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9332 - loss: 0.1886 - val_accuracy: 0.9271 - val_loss: 0.2104 - learning_rate: 0.0010
    Epoch 68/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9366 - loss: 0.1805 - val_accuracy: 0.9271 - val_loss: 0.2121 - learning_rate: 0.0010
    Epoch 69/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9357 - loss: 0.1881 - val_accuracy: 0.9271 - val_loss: 0.2153 - learning_rate: 0.0010
    Epoch 70/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9332 - loss: 0.1863 - val_accuracy: 0.9271 - val_loss: 0.2115 - learning_rate: 0.0010
    Epoch 71/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9399 - loss: 0.1834 - val_accuracy: 0.9271 - val_loss: 0.2112 - learning_rate: 0.0010
    Epoch 72/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9332 - loss: 0.1853 - val_accuracy: 0.9271 - val_loss: 0.2059 - learning_rate: 0.0010
    Epoch 73/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 107ms/step - accuracy: 0.9382 - loss: 0.1804 - val_accuracy: 0.9271 - val_loss: 0.2059 - learning_rate: 0.0010
    Epoch 74/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 108ms/step - accuracy: 0.9382 - loss: 0.1782 - val_accuracy: 0.9271 - val_loss: 0.2069 - learning_rate: 0.0010
    Epoch 75/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 106ms/step - accuracy: 0.9424 - loss: 0.1752 - val_accuracy: 0.9296 - val_loss: 0.1986 - learning_rate: 0.0010
    Epoch 76/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9391 - loss: 0.1764 - val_accuracy: 0.9296 - val_loss: 0.2046 - learning_rate: 0.0010
    Epoch 77/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.9432 - loss: 0.1705 - val_accuracy: 0.9296 - val_loss: 0.2010 - learning_rate: 0.0010
    Epoch 78/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9424 - loss: 0.1652 - val_accuracy: 0.9296 - val_loss: 0.2022 - learning_rate: 0.0010
    Epoch 79/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 133ms/step - accuracy: 0.9432 - loss: 0.1649 - val_accuracy: 0.9296 - val_loss: 0.1958 - learning_rate: 0.0010
    Epoch 80/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 112ms/step - accuracy: 0.9432 - loss: 0.1615 - val_accuracy: 0.9296 - val_loss: 0.1972 - learning_rate: 0.0010
    Epoch 81/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 103ms/step - accuracy: 0.9474 - loss: 0.1582 - val_accuracy: 0.9322 - val_loss: 0.1936 - learning_rate: 0.0010
    Epoch 82/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9466 - loss: 0.1598 - val_accuracy: 0.9296 - val_loss: 0.1903 - learning_rate: 0.0010
    Epoch 83/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9399 - loss: 0.1607 - val_accuracy: 0.9322 - val_loss: 0.1881 - learning_rate: 0.0010
    Epoch 84/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9466 - loss: 0.1566 - val_accuracy: 0.9296 - val_loss: 0.1875 - learning_rate: 0.0010
    Epoch 85/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9499 - loss: 0.1506 - val_accuracy: 0.9296 - val_loss: 0.1856 - learning_rate: 0.0010
    Epoch 86/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9482 - loss: 0.1558 - val_accuracy: 0.9296 - val_loss: 0.1881 - learning_rate: 0.0010
    Epoch 87/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.9516 - loss: 0.1497 - val_accuracy: 0.9322 - val_loss: 0.1781 - learning_rate: 0.0010
    Epoch 88/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 107ms/step - accuracy: 0.9466 - loss: 0.1516 - val_accuracy: 0.9322 - val_loss: 0.1833 - learning_rate: 0.0010
    Epoch 89/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 109ms/step - accuracy: 0.9508 - loss: 0.1462 - val_accuracy: 0.9322 - val_loss: 0.1745 - learning_rate: 0.0010
    Epoch 90/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.9508 - loss: 0.1441 - val_accuracy: 0.9322 - val_loss: 0.1810 - learning_rate: 0.0010
    Epoch 91/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.9574 - loss: 0.1453 - val_accuracy: 0.9322 - val_loss: 0.1710 - learning_rate: 0.0010
    Epoch 92/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9524 - loss: 0.1433 - val_accuracy: 0.9296 - val_loss: 0.1836 - learning_rate: 0.0010
    Epoch 93/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9516 - loss: 0.1433 - val_accuracy: 0.9347 - val_loss: 0.1751 - learning_rate: 0.0010
    Epoch 94/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9524 - loss: 0.1426 - val_accuracy: 0.9322 - val_loss: 0.1832 - learning_rate: 0.0010
    Epoch 95/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 114ms/step - accuracy: 0.9558 - loss: 0.1419 - val_accuracy: 0.9347 - val_loss: 0.1647 - learning_rate: 0.0010
    Epoch 96/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 108ms/step - accuracy: 0.9541 - loss: 0.1405 - val_accuracy: 0.9296 - val_loss: 0.2072 - learning_rate: 0.0010
    Epoch 97/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 110ms/step - accuracy: 0.9524 - loss: 0.1477 - val_accuracy: 0.9322 - val_loss: 0.1889 - learning_rate: 0.0010
    Epoch 98/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 107ms/step - accuracy: 0.9516 - loss: 0.1505 - val_accuracy: 0.9322 - val_loss: 0.1859 - learning_rate: 0.0010
    Epoch 99/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.9549 - loss: 0.1370 - val_accuracy: 0.9347 - val_loss: 0.1870 - learning_rate: 0.0010
    Epoch 100/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 110ms/step - accuracy: 0.9524 - loss: 0.1389 - val_accuracy: 0.9296 - val_loss: 0.2088 - learning_rate: 0.0010
    Epoch 101/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 110ms/step - accuracy: 0.9516 - loss: 0.1404 - val_accuracy: 0.9296 - val_loss: 0.1965 - learning_rate: 0.0010
    Epoch 102/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 113ms/step - accuracy: 0.9508 - loss: 0.1448 - val_accuracy: 0.9347 - val_loss: 0.1842 - learning_rate: 0.0010
    Epoch 103/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 112ms/step - accuracy: 0.9533 - loss: 0.1349 - val_accuracy: 0.9347 - val_loss: 0.1729 - learning_rate: 0.0010
    Epoch 104/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 111ms/step - accuracy: 0.9591 - loss: 0.1348 - val_accuracy: 0.9347 - val_loss: 0.1752 - learning_rate: 5.0000e-04
    Epoch 105/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 115ms/step - accuracy: 0.9574 - loss: 0.1302 - val_accuracy: 0.9347 - val_loss: 0.1836 - learning_rate: 5.0000e-04
    Epoch 106/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 112ms/step - accuracy: 0.9566 - loss: 0.1308 - val_accuracy: 0.9347 - val_loss: 0.1666 - learning_rate: 5.0000e-04
    Epoch 107/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 107ms/step - accuracy: 0.9558 - loss: 0.1311 - val_accuracy: 0.9347 - val_loss: 0.1734 - learning_rate: 5.0000e-04
    Epoch 108/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 103ms/step - accuracy: 0.9566 - loss: 0.1285 - val_accuracy: 0.9347 - val_loss: 0.1726 - learning_rate: 5.0000e-04
    Epoch 109/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9566 - loss: 0.1290 - val_accuracy: 0.9372 - val_loss: 0.1788 - learning_rate: 5.0000e-04
    Epoch 110/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9599 - loss: 0.1323 - val_accuracy: 0.9347 - val_loss: 0.1769 - learning_rate: 5.0000e-04
    Epoch 111/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.9574 - loss: 0.1265 - val_accuracy: 0.9347 - val_loss: 0.1723 - learning_rate: 5.0000e-04
    Epoch 112/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9583 - loss: 0.1295 - val_accuracy: 0.9347 - val_loss: 0.1678 - learning_rate: 2.5000e-04
    Epoch 113/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9558 - loss: 0.1316 - val_accuracy: 0.9347 - val_loss: 0.1603 - learning_rate: 2.5000e-04
    Epoch 114/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 114ms/step - accuracy: 0.9558 - loss: 0.1293 - val_accuracy: 0.9347 - val_loss: 0.1569 - learning_rate: 2.5000e-04
    Epoch 115/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9591 - loss: 0.1274 - val_accuracy: 0.9347 - val_loss: 0.1574 - learning_rate: 2.5000e-04
    Epoch 116/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9549 - loss: 0.1284 - val_accuracy: 0.9347 - val_loss: 0.1599 - learning_rate: 2.5000e-04
    Epoch 117/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 130ms/step - accuracy: 0.9566 - loss: 0.1217 - val_accuracy: 0.9347 - val_loss: 0.1608 - learning_rate: 2.5000e-04
    Epoch 118/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.9558 - loss: 0.1235 - val_accuracy: 0.9347 - val_loss: 0.1664 - learning_rate: 2.5000e-04
    Epoch 119/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.9558 - loss: 0.1328 - val_accuracy: 0.9347 - val_loss: 0.1625 - learning_rate: 2.5000e-04
    Epoch 120/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9558 - loss: 0.1309 - val_accuracy: 0.9347 - val_loss: 0.1592 - learning_rate: 2.5000e-04
    Epoch 121/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 112ms/step - accuracy: 0.9549 - loss: 0.1263 - val_accuracy: 0.9447 - val_loss: 0.1561 - learning_rate: 2.5000e-04
    Epoch 122/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9558 - loss: 0.1283 - val_accuracy: 0.9347 - val_loss: 0.1590 - learning_rate: 2.5000e-04
    Epoch 123/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 103ms/step - accuracy: 0.9574 - loss: 0.1270 - val_accuracy: 0.9347 - val_loss: 0.1584 - learning_rate: 2.5000e-04
    Epoch 124/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.9541 - loss: 0.1282 - val_accuracy: 0.9447 - val_loss: 0.1546 - learning_rate: 2.5000e-04
    Epoch 125/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.9549 - loss: 0.1261 - val_accuracy: 0.9447 - val_loss: 0.1533 - learning_rate: 2.5000e-04
    Epoch 126/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9583 - loss: 0.1200 - val_accuracy: 0.9447 - val_loss: 0.1546 - learning_rate: 2.5000e-04
    Epoch 127/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9558 - loss: 0.1273 - val_accuracy: 0.9447 - val_loss: 0.1513 - learning_rate: 2.5000e-04
    Epoch 128/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9566 - loss: 0.1278 - val_accuracy: 0.9447 - val_loss: 0.1552 - learning_rate: 2.5000e-04
    Epoch 129/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9549 - loss: 0.1241 - val_accuracy: 0.9422 - val_loss: 0.1570 - learning_rate: 2.5000e-04
    Epoch 130/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9591 - loss: 0.1280 - val_accuracy: 0.9347 - val_loss: 0.1647 - learning_rate: 2.5000e-04
    Epoch 131/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9566 - loss: 0.1262 - val_accuracy: 0.9347 - val_loss: 0.1592 - learning_rate: 2.5000e-04
    Epoch 132/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9533 - loss: 0.1309 - val_accuracy: 0.9347 - val_loss: 0.1575 - learning_rate: 2.5000e-04
    Epoch 133/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9558 - loss: 0.1270 - val_accuracy: 0.9447 - val_loss: 0.1530 - learning_rate: 2.5000e-04
    Epoch 134/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 106ms/step - accuracy: 0.9583 - loss: 0.1214 - val_accuracy: 0.9447 - val_loss: 0.1498 - learning_rate: 2.5000e-04
    Epoch 135/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 89ms/step - accuracy: 0.9558 - loss: 0.1256 - val_accuracy: 0.9447 - val_loss: 0.1549 - learning_rate: 2.5000e-04
    Epoch 136/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 89ms/step - accuracy: 0.9558 - loss: 0.1224 - val_accuracy: 0.9447 - val_loss: 0.1539 - learning_rate: 2.5000e-04
    Epoch 137/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.9558 - loss: 0.1272 - val_accuracy: 0.9447 - val_loss: 0.1527 - learning_rate: 2.5000e-04
    Epoch 138/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 89ms/step - accuracy: 0.9566 - loss: 0.1220 - val_accuracy: 0.9447 - val_loss: 0.1509 - learning_rate: 2.5000e-04
    Epoch 139/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 90ms/step - accuracy: 0.9574 - loss: 0.1241 - val_accuracy: 0.9447 - val_loss: 0.1528 - learning_rate: 2.5000e-04
    Epoch 140/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 89ms/step - accuracy: 0.9574 - loss: 0.1209 - val_accuracy: 0.9447 - val_loss: 0.1508 - learning_rate: 2.5000e-04
    Epoch 141/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.9566 - loss: 0.1218 - val_accuracy: 0.9497 - val_loss: 0.1437 - learning_rate: 2.5000e-04
    Epoch 142/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 92ms/step - accuracy: 0.9549 - loss: 0.1229 - val_accuracy: 0.9447 - val_loss: 0.1508 - learning_rate: 2.5000e-04
    Epoch 143/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.9558 - loss: 0.1207 - val_accuracy: 0.9447 - val_loss: 0.1518 - learning_rate: 2.5000e-04
    Epoch 144/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 90ms/step - accuracy: 0.9549 - loss: 0.1258 - val_accuracy: 0.9447 - val_loss: 0.1514 - learning_rate: 2.5000e-04
    Epoch 145/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.9583 - loss: 0.1245 - val_accuracy: 0.9447 - val_loss: 0.1522 - learning_rate: 2.5000e-04
    Epoch 146/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 92ms/step - accuracy: 0.9533 - loss: 0.1240 - val_accuracy: 0.9447 - val_loss: 0.1543 - learning_rate: 2.5000e-04
    Epoch 147/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 90ms/step - accuracy: 0.9574 - loss: 0.1244 - val_accuracy: 0.9447 - val_loss: 0.1543 - learning_rate: 2.5000e-04
    Epoch 148/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.9558 - loss: 0.1183 - val_accuracy: 0.9447 - val_loss: 0.1534 - learning_rate: 2.5000e-04
    Epoch 149/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 89ms/step - accuracy: 0.9574 - loss: 0.1226 - val_accuracy: 0.9447 - val_loss: 0.1524 - learning_rate: 2.5000e-04
    Epoch 150/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.9566 - loss: 0.1227 - val_accuracy: 0.9523 - val_loss: 0.1296 - learning_rate: 1.2500e-04
    


    
![png](bigru_modulo_fase_c0_files/bigru_modulo_fase_c0_5_1.png)
    


    
    ==========================================================================================
    Entrenando experimento: bigru_binario_z_fa_e1_e2_c0boost_1_5
    ==========================================================================================
    Epoch 1/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m7s[0m 102ms/step - accuracy: 0.7730 - loss: 0.6284 - val_accuracy: 0.8191 - val_loss: 0.4638 - learning_rate: 0.0010
    Epoch 2/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.8481 - loss: 0.5371 - val_accuracy: 0.8417 - val_loss: 0.4321 - learning_rate: 0.0010
    Epoch 3/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 90ms/step - accuracy: 0.8639 - loss: 0.4859 - val_accuracy: 0.8467 - val_loss: 0.4021 - learning_rate: 0.0010
    Epoch 4/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 89ms/step - accuracy: 0.8639 - loss: 0.4581 - val_accuracy: 0.8543 - val_loss: 0.3734 - learning_rate: 0.0010
    Epoch 5/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 89ms/step - accuracy: 0.8523 - loss: 0.4453 - val_accuracy: 0.8442 - val_loss: 0.3499 - learning_rate: 0.0010
    Epoch 6/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 89ms/step - accuracy: 0.8548 - loss: 0.4293 - val_accuracy: 0.8618 - val_loss: 0.3382 - learning_rate: 0.0010
    Epoch 7/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 89ms/step - accuracy: 0.8614 - loss: 0.4183 - val_accuracy: 0.8593 - val_loss: 0.3279 - learning_rate: 0.0010
    Epoch 8/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 90ms/step - accuracy: 0.8664 - loss: 0.4193 - val_accuracy: 0.8593 - val_loss: 0.3225 - learning_rate: 0.0010
    Epoch 9/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.8673 - loss: 0.4110 - val_accuracy: 0.8794 - val_loss: 0.3206 - learning_rate: 0.0010
    Epoch 10/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.8765 - loss: 0.4040 - val_accuracy: 0.8769 - val_loss: 0.3183 - learning_rate: 0.0010
    Epoch 11/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 88ms/step - accuracy: 0.8748 - loss: 0.3971 - val_accuracy: 0.8719 - val_loss: 0.3138 - learning_rate: 0.0010
    Epoch 12/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 89ms/step - accuracy: 0.8790 - loss: 0.4008 - val_accuracy: 0.8719 - val_loss: 0.3135 - learning_rate: 0.0010
    Epoch 13/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 88ms/step - accuracy: 0.8773 - loss: 0.3962 - val_accuracy: 0.8693 - val_loss: 0.3107 - learning_rate: 0.0010
    Epoch 14/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 88ms/step - accuracy: 0.8815 - loss: 0.3947 - val_accuracy: 0.8693 - val_loss: 0.3108 - learning_rate: 0.0010
    Epoch 15/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 88ms/step - accuracy: 0.8823 - loss: 0.3915 - val_accuracy: 0.8693 - val_loss: 0.3095 - learning_rate: 0.0010
    Epoch 16/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 89ms/step - accuracy: 0.8848 - loss: 0.3842 - val_accuracy: 0.8668 - val_loss: 0.3084 - learning_rate: 0.0010
    Epoch 17/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 89ms/step - accuracy: 0.8765 - loss: 0.3894 - val_accuracy: 0.8668 - val_loss: 0.3060 - learning_rate: 0.0010
    Epoch 18/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 90ms/step - accuracy: 0.8806 - loss: 0.3917 - val_accuracy: 0.8643 - val_loss: 0.3096 - learning_rate: 0.0010
    Epoch 19/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 89ms/step - accuracy: 0.8823 - loss: 0.3826 - val_accuracy: 0.8719 - val_loss: 0.3054 - learning_rate: 0.0010
    Epoch 20/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8898 - loss: 0.3726 - val_accuracy: 0.8719 - val_loss: 0.3035 - learning_rate: 0.0010
    Epoch 21/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 90ms/step - accuracy: 0.8840 - loss: 0.3745 - val_accuracy: 0.8719 - val_loss: 0.3023 - learning_rate: 0.0010
    Epoch 22/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 90ms/step - accuracy: 0.8881 - loss: 0.3718 - val_accuracy: 0.8719 - val_loss: 0.3011 - learning_rate: 0.0010
    Epoch 23/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 90ms/step - accuracy: 0.8865 - loss: 0.3742 - val_accuracy: 0.8719 - val_loss: 0.3002 - learning_rate: 0.0010
    Epoch 24/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.8881 - loss: 0.3658 - val_accuracy: 0.8719 - val_loss: 0.2974 - learning_rate: 0.0010
    Epoch 25/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 89ms/step - accuracy: 0.8856 - loss: 0.3604 - val_accuracy: 0.8744 - val_loss: 0.2956 - learning_rate: 0.0010
    Epoch 26/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 89ms/step - accuracy: 0.8865 - loss: 0.3648 - val_accuracy: 0.8744 - val_loss: 0.2940 - learning_rate: 0.0010
    Epoch 27/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 90ms/step - accuracy: 0.8773 - loss: 0.3650 - val_accuracy: 0.8769 - val_loss: 0.2934 - learning_rate: 0.0010
    Epoch 28/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 88ms/step - accuracy: 0.8907 - loss: 0.3618 - val_accuracy: 0.8769 - val_loss: 0.2912 - learning_rate: 0.0010
    Epoch 29/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 89ms/step - accuracy: 0.8915 - loss: 0.3489 - val_accuracy: 0.8769 - val_loss: 0.2894 - learning_rate: 0.0010
    Epoch 30/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 88ms/step - accuracy: 0.8856 - loss: 0.3572 - val_accuracy: 0.8769 - val_loss: 0.2867 - learning_rate: 0.0010
    Epoch 31/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 90ms/step - accuracy: 0.8865 - loss: 0.3565 - val_accuracy: 0.8844 - val_loss: 0.2722 - learning_rate: 0.0010
    Epoch 32/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 89ms/step - accuracy: 0.9073 - loss: 0.3230 - val_accuracy: 0.8995 - val_loss: 0.2595 - learning_rate: 0.0010
    Epoch 33/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 90ms/step - accuracy: 0.8689 - loss: 0.3907 - val_accuracy: 0.8543 - val_loss: 0.3582 - learning_rate: 0.0010
    Epoch 34/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 90ms/step - accuracy: 0.8898 - loss: 0.3939 - val_accuracy: 0.8894 - val_loss: 0.2934 - learning_rate: 0.0010
    Epoch 35/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 92ms/step - accuracy: 0.8965 - loss: 0.3503 - val_accuracy: 0.8819 - val_loss: 0.2852 - learning_rate: 0.0010
    Epoch 36/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 88ms/step - accuracy: 0.8948 - loss: 0.3430 - val_accuracy: 0.8819 - val_loss: 0.2817 - learning_rate: 0.0010
    Epoch 37/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.8940 - loss: 0.3349 - val_accuracy: 0.8794 - val_loss: 0.2793 - learning_rate: 0.0010
    Epoch 38/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.8965 - loss: 0.3248 - val_accuracy: 0.8794 - val_loss: 0.2781 - learning_rate: 0.0010
    Epoch 39/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 89ms/step - accuracy: 0.9015 - loss: 0.3210 - val_accuracy: 0.8869 - val_loss: 0.2769 - learning_rate: 0.0010
    Epoch 40/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 90ms/step - accuracy: 0.8990 - loss: 0.3233 - val_accuracy: 0.8970 - val_loss: 0.2760 - learning_rate: 0.0010
    Epoch 41/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9015 - loss: 0.3232 - val_accuracy: 0.8844 - val_loss: 0.2736 - learning_rate: 5.0000e-04
    Epoch 42/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9082 - loss: 0.3116 - val_accuracy: 0.8869 - val_loss: 0.2710 - learning_rate: 5.0000e-04
    Epoch 43/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9048 - loss: 0.3064 - val_accuracy: 0.8869 - val_loss: 0.2697 - learning_rate: 5.0000e-04
    Epoch 44/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9098 - loss: 0.3016 - val_accuracy: 0.8869 - val_loss: 0.2684 - learning_rate: 5.0000e-04
    Epoch 45/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9032 - loss: 0.2964 - val_accuracy: 0.8869 - val_loss: 0.2660 - learning_rate: 5.0000e-04
    Epoch 46/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.9048 - loss: 0.2996 - val_accuracy: 0.8869 - val_loss: 0.2640 - learning_rate: 5.0000e-04
    Epoch 47/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 107ms/step - accuracy: 0.9107 - loss: 0.2966 - val_accuracy: 0.8970 - val_loss: 0.2613 - learning_rate: 5.0000e-04
    Epoch 48/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 112ms/step - accuracy: 0.9048 - loss: 0.2943 - val_accuracy: 0.9045 - val_loss: 0.2572 - learning_rate: 5.0000e-04
    Epoch 49/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m6s[0m 145ms/step - accuracy: 0.9057 - loss: 0.2926 - val_accuracy: 0.9070 - val_loss: 0.2498 - learning_rate: 5.0000e-04
    Epoch 50/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.9082 - loss: 0.2911 - val_accuracy: 0.9095 - val_loss: 0.2473 - learning_rate: 5.0000e-04
    Epoch 51/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 109ms/step - accuracy: 0.9082 - loss: 0.2852 - val_accuracy: 0.9095 - val_loss: 0.2454 - learning_rate: 5.0000e-04
    Epoch 52/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 104ms/step - accuracy: 0.8990 - loss: 0.2848 - val_accuracy: 0.9095 - val_loss: 0.2430 - learning_rate: 5.0000e-04
    Epoch 53/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 107ms/step - accuracy: 0.9107 - loss: 0.2836 - val_accuracy: 0.9095 - val_loss: 0.2397 - learning_rate: 5.0000e-04
    Epoch 54/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.9132 - loss: 0.2804 - val_accuracy: 0.9095 - val_loss: 0.2362 - learning_rate: 5.0000e-04
    Epoch 55/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9157 - loss: 0.2731 - val_accuracy: 0.9146 - val_loss: 0.2335 - learning_rate: 5.0000e-04
    Epoch 56/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 103ms/step - accuracy: 0.9232 - loss: 0.2717 - val_accuracy: 0.9146 - val_loss: 0.2264 - learning_rate: 5.0000e-04
    Epoch 57/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 103ms/step - accuracy: 0.9165 - loss: 0.2665 - val_accuracy: 0.9146 - val_loss: 0.2259 - learning_rate: 5.0000e-04
    Epoch 58/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.9190 - loss: 0.2640 - val_accuracy: 0.9146 - val_loss: 0.2269 - learning_rate: 5.0000e-04
    Epoch 59/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.9174 - loss: 0.2655 - val_accuracy: 0.9146 - val_loss: 0.2268 - learning_rate: 5.0000e-04
    Epoch 60/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.9274 - loss: 0.2563 - val_accuracy: 0.9146 - val_loss: 0.2213 - learning_rate: 5.0000e-04
    Epoch 61/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 103ms/step - accuracy: 0.9182 - loss: 0.2678 - val_accuracy: 0.9146 - val_loss: 0.2212 - learning_rate: 5.0000e-04
    Epoch 62/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 105ms/step - accuracy: 0.9199 - loss: 0.2611 - val_accuracy: 0.9196 - val_loss: 0.2196 - learning_rate: 5.0000e-04
    Epoch 63/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.9257 - loss: 0.2566 - val_accuracy: 0.9146 - val_loss: 0.2177 - learning_rate: 5.0000e-04
    Epoch 64/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.9240 - loss: 0.2512 - val_accuracy: 0.9271 - val_loss: 0.2157 - learning_rate: 5.0000e-04
    Epoch 65/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9232 - loss: 0.2552 - val_accuracy: 0.9246 - val_loss: 0.2148 - learning_rate: 5.0000e-04
    Epoch 66/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9316 - loss: 0.2518 - val_accuracy: 0.9246 - val_loss: 0.2124 - learning_rate: 5.0000e-04
    Epoch 67/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9307 - loss: 0.2558 - val_accuracy: 0.9246 - val_loss: 0.2140 - learning_rate: 5.0000e-04
    Epoch 68/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9282 - loss: 0.2548 - val_accuracy: 0.9271 - val_loss: 0.2094 - learning_rate: 5.0000e-04
    Epoch 69/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9207 - loss: 0.2654 - val_accuracy: 0.9322 - val_loss: 0.1996 - learning_rate: 5.0000e-04
    Epoch 70/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9257 - loss: 0.2787 - val_accuracy: 0.9296 - val_loss: 0.1977 - learning_rate: 5.0000e-04
    Epoch 71/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9240 - loss: 0.2734 - val_accuracy: 0.9296 - val_loss: 0.1990 - learning_rate: 5.0000e-04
    Epoch 72/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9290 - loss: 0.2603 - val_accuracy: 0.9221 - val_loss: 0.2241 - learning_rate: 5.0000e-04
    Epoch 73/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9240 - loss: 0.2488 - val_accuracy: 0.9246 - val_loss: 0.2147 - learning_rate: 5.0000e-04
    Epoch 74/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 92ms/step - accuracy: 0.9324 - loss: 0.2431 - val_accuracy: 0.9271 - val_loss: 0.2109 - learning_rate: 5.0000e-04
    Epoch 75/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9316 - loss: 0.2450 - val_accuracy: 0.9271 - val_loss: 0.2071 - learning_rate: 5.0000e-04
    Epoch 76/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9299 - loss: 0.2437 - val_accuracy: 0.9246 - val_loss: 0.2053 - learning_rate: 5.0000e-04
    Epoch 77/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9257 - loss: 0.2358 - val_accuracy: 0.9271 - val_loss: 0.2033 - learning_rate: 5.0000e-04
    Epoch 78/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9274 - loss: 0.2395 - val_accuracy: 0.9271 - val_loss: 0.2021 - learning_rate: 5.0000e-04
    Epoch 79/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9257 - loss: 0.2385 - val_accuracy: 0.9296 - val_loss: 0.2019 - learning_rate: 2.5000e-04
    Epoch 80/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9240 - loss: 0.2375 - val_accuracy: 0.9296 - val_loss: 0.2008 - learning_rate: 2.5000e-04
    Epoch 81/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9282 - loss: 0.2375 - val_accuracy: 0.9271 - val_loss: 0.2006 - learning_rate: 2.5000e-04
    Epoch 82/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9366 - loss: 0.2266 - val_accuracy: 0.9271 - val_loss: 0.1975 - learning_rate: 2.5000e-04
    Epoch 83/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9299 - loss: 0.2232 - val_accuracy: 0.9296 - val_loss: 0.1972 - learning_rate: 2.5000e-04
    Epoch 84/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9332 - loss: 0.2261 - val_accuracy: 0.9296 - val_loss: 0.1959 - learning_rate: 2.5000e-04
    Epoch 85/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9332 - loss: 0.2290 - val_accuracy: 0.9296 - val_loss: 0.1961 - learning_rate: 2.5000e-04
    Epoch 86/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9316 - loss: 0.2270 - val_accuracy: 0.9296 - val_loss: 0.1940 - learning_rate: 2.5000e-04
    Epoch 87/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9316 - loss: 0.2306 - val_accuracy: 0.9296 - val_loss: 0.1973 - learning_rate: 2.5000e-04
    Epoch 88/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9357 - loss: 0.2227 - val_accuracy: 0.9296 - val_loss: 0.1948 - learning_rate: 2.5000e-04
    Epoch 89/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 117ms/step - accuracy: 0.9307 - loss: 0.2265 - val_accuracy: 0.9296 - val_loss: 0.1954 - learning_rate: 2.5000e-04
    Epoch 90/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9357 - loss: 0.2227 - val_accuracy: 0.9296 - val_loss: 0.1944 - learning_rate: 2.5000e-04
    Epoch 91/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9341 - loss: 0.2204 - val_accuracy: 0.9296 - val_loss: 0.1944 - learning_rate: 2.5000e-04
    Epoch 92/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9357 - loss: 0.2258 - val_accuracy: 0.9296 - val_loss: 0.1932 - learning_rate: 2.5000e-04
    Epoch 93/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9341 - loss: 0.2229 - val_accuracy: 0.9296 - val_loss: 0.1932 - learning_rate: 2.5000e-04
    Epoch 94/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9316 - loss: 0.2224 - val_accuracy: 0.9296 - val_loss: 0.1920 - learning_rate: 2.5000e-04
    Epoch 95/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9374 - loss: 0.2176 - val_accuracy: 0.9296 - val_loss: 0.1915 - learning_rate: 2.5000e-04
    Epoch 96/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9324 - loss: 0.2229 - val_accuracy: 0.9296 - val_loss: 0.1915 - learning_rate: 2.5000e-04
    Epoch 97/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9374 - loss: 0.2231 - val_accuracy: 0.9296 - val_loss: 0.1903 - learning_rate: 2.5000e-04
    Epoch 98/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 92ms/step - accuracy: 0.9341 - loss: 0.2218 - val_accuracy: 0.9296 - val_loss: 0.1894 - learning_rate: 2.5000e-04
    Epoch 99/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9416 - loss: 0.2186 - val_accuracy: 0.9296 - val_loss: 0.1887 - learning_rate: 2.5000e-04
    Epoch 100/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9391 - loss: 0.2133 - val_accuracy: 0.9296 - val_loss: 0.1890 - learning_rate: 2.5000e-04
    Epoch 101/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9466 - loss: 0.2167 - val_accuracy: 0.9296 - val_loss: 0.1875 - learning_rate: 2.5000e-04
    Epoch 102/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9416 - loss: 0.2082 - val_accuracy: 0.9296 - val_loss: 0.1873 - learning_rate: 2.5000e-04
    Epoch 103/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9407 - loss: 0.2069 - val_accuracy: 0.9296 - val_loss: 0.1863 - learning_rate: 2.5000e-04
    Epoch 104/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9424 - loss: 0.2122 - val_accuracy: 0.9296 - val_loss: 0.1849 - learning_rate: 2.5000e-04
    Epoch 105/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9457 - loss: 0.2136 - val_accuracy: 0.9296 - val_loss: 0.1830 - learning_rate: 2.5000e-04
    Epoch 106/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9432 - loss: 0.2087 - val_accuracy: 0.9296 - val_loss: 0.1830 - learning_rate: 2.5000e-04
    Epoch 107/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9382 - loss: 0.2110 - val_accuracy: 0.9296 - val_loss: 0.1828 - learning_rate: 2.5000e-04
    Epoch 108/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9416 - loss: 0.2120 - val_accuracy: 0.9322 - val_loss: 0.1813 - learning_rate: 2.5000e-04
    Epoch 109/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9432 - loss: 0.2124 - val_accuracy: 0.9296 - val_loss: 0.1803 - learning_rate: 2.5000e-04
    Epoch 110/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9449 - loss: 0.2025 - val_accuracy: 0.9322 - val_loss: 0.1805 - learning_rate: 2.5000e-04
    Epoch 111/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9432 - loss: 0.2117 - val_accuracy: 0.9296 - val_loss: 0.1801 - learning_rate: 2.5000e-04
    Epoch 112/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9424 - loss: 0.2035 - val_accuracy: 0.9296 - val_loss: 0.1805 - learning_rate: 2.5000e-04
    Epoch 113/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9424 - loss: 0.2055 - val_accuracy: 0.9296 - val_loss: 0.1787 - learning_rate: 2.5000e-04
    Epoch 114/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9399 - loss: 0.2118 - val_accuracy: 0.9347 - val_loss: 0.1791 - learning_rate: 2.5000e-04
    Epoch 115/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9441 - loss: 0.2100 - val_accuracy: 0.9372 - val_loss: 0.1787 - learning_rate: 2.5000e-04
    Epoch 116/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9424 - loss: 0.2047 - val_accuracy: 0.9347 - val_loss: 0.1774 - learning_rate: 2.5000e-04
    Epoch 117/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9407 - loss: 0.2020 - val_accuracy: 0.9347 - val_loss: 0.1774 - learning_rate: 2.5000e-04
    Epoch 118/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9441 - loss: 0.2156 - val_accuracy: 0.9372 - val_loss: 0.1790 - learning_rate: 2.5000e-04
    Epoch 119/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9382 - loss: 0.2100 - val_accuracy: 0.9372 - val_loss: 0.1804 - learning_rate: 2.5000e-04
    Epoch 120/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9457 - loss: 0.2010 - val_accuracy: 0.9372 - val_loss: 0.1792 - learning_rate: 2.5000e-04
    Epoch 121/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9449 - loss: 0.2049 - val_accuracy: 0.9372 - val_loss: 0.1776 - learning_rate: 2.5000e-04
    Epoch 122/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9449 - loss: 0.2025 - val_accuracy: 0.9372 - val_loss: 0.1766 - learning_rate: 2.5000e-04
    Epoch 123/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9449 - loss: 0.1997 - val_accuracy: 0.9372 - val_loss: 0.1763 - learning_rate: 2.5000e-04
    Epoch 124/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9441 - loss: 0.1923 - val_accuracy: 0.9372 - val_loss: 0.1740 - learning_rate: 2.5000e-04
    Epoch 125/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9432 - loss: 0.1966 - val_accuracy: 0.9372 - val_loss: 0.1739 - learning_rate: 2.5000e-04
    Epoch 126/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9441 - loss: 0.2065 - val_accuracy: 0.9372 - val_loss: 0.1736 - learning_rate: 2.5000e-04
    Epoch 127/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9441 - loss: 0.1969 - val_accuracy: 0.9347 - val_loss: 0.1745 - learning_rate: 2.5000e-04
    Epoch 128/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9499 - loss: 0.1948 - val_accuracy: 0.9372 - val_loss: 0.1735 - learning_rate: 2.5000e-04
    Epoch 129/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9457 - loss: 0.1959 - val_accuracy: 0.9372 - val_loss: 0.1738 - learning_rate: 2.5000e-04
    Epoch 130/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 104ms/step - accuracy: 0.9457 - loss: 0.1986 - val_accuracy: 0.9372 - val_loss: 0.1728 - learning_rate: 2.5000e-04
    Epoch 131/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9457 - loss: 0.1998 - val_accuracy: 0.9372 - val_loss: 0.1735 - learning_rate: 2.5000e-04
    Epoch 132/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9457 - loss: 0.1992 - val_accuracy: 0.9372 - val_loss: 0.1722 - learning_rate: 2.5000e-04
    Epoch 133/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.9482 - loss: 0.1920 - val_accuracy: 0.9372 - val_loss: 0.1718 - learning_rate: 2.5000e-04
    Epoch 134/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9457 - loss: 0.1900 - val_accuracy: 0.9372 - val_loss: 0.1718 - learning_rate: 2.5000e-04
    Epoch 135/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9449 - loss: 0.1940 - val_accuracy: 0.9372 - val_loss: 0.1717 - learning_rate: 2.5000e-04
    Epoch 136/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9449 - loss: 0.1946 - val_accuracy: 0.9422 - val_loss: 0.1714 - learning_rate: 2.5000e-04
    Epoch 137/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9457 - loss: 0.1973 - val_accuracy: 0.9422 - val_loss: 0.1718 - learning_rate: 2.5000e-04
    Epoch 138/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9457 - loss: 0.1940 - val_accuracy: 0.9422 - val_loss: 0.1719 - learning_rate: 2.5000e-04
    Epoch 139/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9508 - loss: 0.1925 - val_accuracy: 0.9422 - val_loss: 0.1720 - learning_rate: 2.5000e-04
    Epoch 140/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9482 - loss: 0.1897 - val_accuracy: 0.9422 - val_loss: 0.1710 - learning_rate: 2.5000e-04
    Epoch 141/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9474 - loss: 0.1939 - val_accuracy: 0.9422 - val_loss: 0.1723 - learning_rate: 2.5000e-04
    Epoch 142/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9466 - loss: 0.1935 - val_accuracy: 0.9422 - val_loss: 0.1721 - learning_rate: 2.5000e-04
    Epoch 143/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9441 - loss: 0.1977 - val_accuracy: 0.9422 - val_loss: 0.1739 - learning_rate: 2.5000e-04
    Epoch 144/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9491 - loss: 0.1870 - val_accuracy: 0.9422 - val_loss: 0.1728 - learning_rate: 2.5000e-04
    Epoch 145/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9482 - loss: 0.1946 - val_accuracy: 0.9422 - val_loss: 0.1718 - learning_rate: 2.5000e-04
    Epoch 146/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9441 - loss: 0.2037 - val_accuracy: 0.9397 - val_loss: 0.1733 - learning_rate: 2.5000e-04
    Epoch 147/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9508 - loss: 0.1920 - val_accuracy: 0.9422 - val_loss: 0.1726 - learning_rate: 2.5000e-04
    Epoch 148/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9508 - loss: 0.2053 - val_accuracy: 0.9422 - val_loss: 0.1728 - learning_rate: 2.5000e-04
    Epoch 149/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9441 - loss: 0.2059 - val_accuracy: 0.9397 - val_loss: 0.1739 - learning_rate: 1.2500e-04
    Epoch 150/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9457 - loss: 0.1948 - val_accuracy: 0.9397 - val_loss: 0.1731 - learning_rate: 1.2500e-04
    


    
![png](bigru_modulo_fase_c0_files/bigru_modulo_fase_c0_5_3.png)
    


    
    ==========================================================================================
    Entrenando experimento: bigru_binario_z_fa_e1_e2_c0boost_2_0
    ==========================================================================================
    Epoch 1/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m7s[0m 102ms/step - accuracy: 0.6494 - loss: 0.8404 - val_accuracy: 0.7990 - val_loss: 0.5158 - learning_rate: 0.0010
    Epoch 2/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 91ms/step - accuracy: 0.8222 - loss: 0.7091 - val_accuracy: 0.8216 - val_loss: 0.4866 - learning_rate: 0.0010
    Epoch 3/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8539 - loss: 0.6516 - val_accuracy: 0.8342 - val_loss: 0.4616 - learning_rate: 0.0010
    Epoch 4/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8497 - loss: 0.6043 - val_accuracy: 0.8417 - val_loss: 0.4401 - learning_rate: 0.0010
    Epoch 5/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8431 - loss: 0.5809 - val_accuracy: 0.8342 - val_loss: 0.4249 - learning_rate: 0.0010
    Epoch 6/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8372 - loss: 0.5629 - val_accuracy: 0.8342 - val_loss: 0.4143 - learning_rate: 0.0010
    Epoch 7/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8414 - loss: 0.5540 - val_accuracy: 0.8266 - val_loss: 0.4045 - learning_rate: 0.0010
    Epoch 8/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8356 - loss: 0.5430 - val_accuracy: 0.8442 - val_loss: 0.3933 - learning_rate: 0.0010
    Epoch 9/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8356 - loss: 0.5336 - val_accuracy: 0.8442 - val_loss: 0.3857 - learning_rate: 0.0010
    Epoch 10/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8431 - loss: 0.5282 - val_accuracy: 0.8467 - val_loss: 0.3757 - learning_rate: 0.0010
    Epoch 11/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8464 - loss: 0.5209 - val_accuracy: 0.8442 - val_loss: 0.3673 - learning_rate: 0.0010
    Epoch 12/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8422 - loss: 0.5110 - val_accuracy: 0.8518 - val_loss: 0.3623 - learning_rate: 0.0010
    Epoch 13/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8497 - loss: 0.5138 - val_accuracy: 0.8492 - val_loss: 0.3583 - learning_rate: 0.0010
    Epoch 14/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8464 - loss: 0.4970 - val_accuracy: 0.8593 - val_loss: 0.3471 - learning_rate: 0.0010
    Epoch 15/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8539 - loss: 0.4896 - val_accuracy: 0.8643 - val_loss: 0.3420 - learning_rate: 0.0010
    Epoch 16/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8556 - loss: 0.4805 - val_accuracy: 0.8643 - val_loss: 0.3339 - learning_rate: 0.0010
    Epoch 17/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8523 - loss: 0.4806 - val_accuracy: 0.8794 - val_loss: 0.3301 - learning_rate: 0.0010
    Epoch 18/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8564 - loss: 0.4784 - val_accuracy: 0.8794 - val_loss: 0.3277 - learning_rate: 0.0010
    Epoch 19/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8664 - loss: 0.4738 - val_accuracy: 0.8794 - val_loss: 0.3229 - learning_rate: 0.0010
    Epoch 20/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8656 - loss: 0.4575 - val_accuracy: 0.8719 - val_loss: 0.3157 - learning_rate: 0.0010
    Epoch 21/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8715 - loss: 0.4677 - val_accuracy: 0.8744 - val_loss: 0.3144 - learning_rate: 0.0010
    Epoch 22/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8664 - loss: 0.4568 - val_accuracy: 0.8769 - val_loss: 0.3101 - learning_rate: 0.0010
    Epoch 23/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.8831 - loss: 0.4494 - val_accuracy: 0.8769 - val_loss: 0.3058 - learning_rate: 0.0010
    Epoch 24/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8790 - loss: 0.4431 - val_accuracy: 0.8794 - val_loss: 0.3041 - learning_rate: 0.0010
    Epoch 25/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 107ms/step - accuracy: 0.8848 - loss: 0.4322 - val_accuracy: 0.8819 - val_loss: 0.3013 - learning_rate: 0.0010
    Epoch 26/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 111ms/step - accuracy: 0.8840 - loss: 0.4427 - val_accuracy: 0.8819 - val_loss: 0.2983 - learning_rate: 0.0010
    Epoch 27/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 103ms/step - accuracy: 0.8781 - loss: 0.4321 - val_accuracy: 0.8819 - val_loss: 0.2944 - learning_rate: 0.0010
    Epoch 28/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.8848 - loss: 0.4304 - val_accuracy: 0.8844 - val_loss: 0.2938 - learning_rate: 0.0010
    Epoch 29/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8848 - loss: 0.4160 - val_accuracy: 0.8844 - val_loss: 0.2894 - learning_rate: 0.0010
    Epoch 30/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 103ms/step - accuracy: 0.8856 - loss: 0.4148 - val_accuracy: 0.8844 - val_loss: 0.2858 - learning_rate: 0.0010
    Epoch 31/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.8881 - loss: 0.4110 - val_accuracy: 0.8945 - val_loss: 0.2826 - learning_rate: 0.0010
    Epoch 32/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.8957 - loss: 0.4100 - val_accuracy: 0.8945 - val_loss: 0.2786 - learning_rate: 0.0010
    Epoch 33/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8940 - loss: 0.3995 - val_accuracy: 0.8970 - val_loss: 0.2733 - learning_rate: 0.0010
    Epoch 34/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8973 - loss: 0.3891 - val_accuracy: 0.8995 - val_loss: 0.2667 - learning_rate: 0.0010
    Epoch 35/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8990 - loss: 0.3816 - val_accuracy: 0.9045 - val_loss: 0.2580 - learning_rate: 0.0010
    Epoch 36/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9007 - loss: 0.3800 - val_accuracy: 0.9020 - val_loss: 0.2502 - learning_rate: 0.0010
    Epoch 37/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.9015 - loss: 0.3733 - val_accuracy: 0.9045 - val_loss: 0.2440 - learning_rate: 0.0010
    Epoch 38/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 104ms/step - accuracy: 0.9090 - loss: 0.3647 - val_accuracy: 0.9196 - val_loss: 0.2396 - learning_rate: 0.0010
    Epoch 39/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 107ms/step - accuracy: 0.9140 - loss: 0.3495 - val_accuracy: 0.9196 - val_loss: 0.2337 - learning_rate: 0.0010
    Epoch 40/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 104ms/step - accuracy: 0.9132 - loss: 0.3466 - val_accuracy: 0.9171 - val_loss: 0.2322 - learning_rate: 0.0010
    Epoch 41/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9199 - loss: 0.3343 - val_accuracy: 0.9221 - val_loss: 0.2269 - learning_rate: 0.0010
    Epoch 42/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9199 - loss: 0.3320 - val_accuracy: 0.9196 - val_loss: 0.2216 - learning_rate: 0.0010
    Epoch 43/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9232 - loss: 0.3272 - val_accuracy: 0.9271 - val_loss: 0.2171 - learning_rate: 0.0010
    Epoch 44/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9224 - loss: 0.3135 - val_accuracy: 0.9271 - val_loss: 0.2132 - learning_rate: 0.0010
    Epoch 45/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9215 - loss: 0.3231 - val_accuracy: 0.9296 - val_loss: 0.2093 - learning_rate: 0.0010
    Epoch 46/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.9249 - loss: 0.3184 - val_accuracy: 0.9221 - val_loss: 0.2222 - learning_rate: 0.0010
    Epoch 47/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9282 - loss: 0.3112 - val_accuracy: 0.9271 - val_loss: 0.2142 - learning_rate: 0.0010
    Epoch 48/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9307 - loss: 0.2992 - val_accuracy: 0.9271 - val_loss: 0.2166 - learning_rate: 0.0010
    Epoch 49/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9307 - loss: 0.2989 - val_accuracy: 0.9271 - val_loss: 0.2094 - learning_rate: 0.0010
    Epoch 50/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9307 - loss: 0.2921 - val_accuracy: 0.9271 - val_loss: 0.2049 - learning_rate: 0.0010
    Epoch 51/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9290 - loss: 0.2955 - val_accuracy: 0.9271 - val_loss: 0.2154 - learning_rate: 0.0010
    Epoch 52/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9349 - loss: 0.2800 - val_accuracy: 0.9271 - val_loss: 0.2036 - learning_rate: 0.0010
    Epoch 53/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9349 - loss: 0.2791 - val_accuracy: 0.9246 - val_loss: 0.2044 - learning_rate: 0.0010
    Epoch 54/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9382 - loss: 0.2833 - val_accuracy: 0.9271 - val_loss: 0.2015 - learning_rate: 0.0010
    Epoch 55/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9382 - loss: 0.2751 - val_accuracy: 0.9271 - val_loss: 0.1990 - learning_rate: 0.0010
    Epoch 56/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9382 - loss: 0.2782 - val_accuracy: 0.9271 - val_loss: 0.1973 - learning_rate: 0.0010
    Epoch 57/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9382 - loss: 0.2702 - val_accuracy: 0.9296 - val_loss: 0.1958 - learning_rate: 0.0010
    Epoch 58/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9416 - loss: 0.2688 - val_accuracy: 0.9271 - val_loss: 0.1937 - learning_rate: 0.0010
    Epoch 59/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9432 - loss: 0.2576 - val_accuracy: 0.9271 - val_loss: 0.1905 - learning_rate: 0.0010
    Epoch 60/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 104ms/step - accuracy: 0.9432 - loss: 0.2577 - val_accuracy: 0.9296 - val_loss: 0.1895 - learning_rate: 0.0010
    Epoch 61/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.9399 - loss: 0.2526 - val_accuracy: 0.9271 - val_loss: 0.1848 - learning_rate: 0.0010
    Epoch 62/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.9399 - loss: 0.2527 - val_accuracy: 0.9271 - val_loss: 0.1867 - learning_rate: 0.0010
    Epoch 63/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9391 - loss: 0.2536 - val_accuracy: 0.9271 - val_loss: 0.1848 - learning_rate: 0.0010
    Epoch 64/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9449 - loss: 0.2482 - val_accuracy: 0.9271 - val_loss: 0.1869 - learning_rate: 0.0010
    Epoch 65/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.9416 - loss: 0.2484 - val_accuracy: 0.9271 - val_loss: 0.1836 - learning_rate: 0.0010
    Epoch 66/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9449 - loss: 0.2382 - val_accuracy: 0.9322 - val_loss: 0.1777 - learning_rate: 0.0010
    Epoch 67/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9499 - loss: 0.2387 - val_accuracy: 0.9271 - val_loss: 0.1809 - learning_rate: 0.0010
    Epoch 68/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9432 - loss: 0.2395 - val_accuracy: 0.9322 - val_loss: 0.1763 - learning_rate: 0.0010
    Epoch 69/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9449 - loss: 0.2316 - val_accuracy: 0.9296 - val_loss: 0.1774 - learning_rate: 0.0010
    Epoch 70/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9482 - loss: 0.2379 - val_accuracy: 0.9296 - val_loss: 0.1748 - learning_rate: 0.0010
    Epoch 71/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9499 - loss: 0.2368 - val_accuracy: 0.9296 - val_loss: 0.1691 - learning_rate: 0.0010
    Epoch 72/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9466 - loss: 0.2243 - val_accuracy: 0.9347 - val_loss: 0.1644 - learning_rate: 0.0010
    Epoch 73/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 96ms/step - accuracy: 0.9466 - loss: 0.2233 - val_accuracy: 0.9347 - val_loss: 0.1649 - learning_rate: 0.0010
    Epoch 74/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9474 - loss: 0.2277 - val_accuracy: 0.9347 - val_loss: 0.1656 - learning_rate: 0.0010
    Epoch 75/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9482 - loss: 0.2158 - val_accuracy: 0.9322 - val_loss: 0.1641 - learning_rate: 0.0010
    Epoch 76/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9482 - loss: 0.2113 - val_accuracy: 0.9322 - val_loss: 0.1624 - learning_rate: 0.0010
    Epoch 77/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9541 - loss: 0.2028 - val_accuracy: 0.9322 - val_loss: 0.1599 - learning_rate: 0.0010
    Epoch 78/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 98ms/step - accuracy: 0.9516 - loss: 0.2066 - val_accuracy: 0.9271 - val_loss: 0.1648 - learning_rate: 0.0010
    Epoch 79/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9466 - loss: 0.2168 - val_accuracy: 0.9271 - val_loss: 0.1687 - learning_rate: 0.0010
    Epoch 80/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9499 - loss: 0.2055 - val_accuracy: 0.9347 - val_loss: 0.1592 - learning_rate: 0.0010
    Epoch 81/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9524 - loss: 0.2123 - val_accuracy: 0.9196 - val_loss: 0.1714 - learning_rate: 0.0010
    Epoch 82/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9533 - loss: 0.2069 - val_accuracy: 0.9271 - val_loss: 0.1614 - learning_rate: 0.0010
    Epoch 83/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9499 - loss: 0.2071 - val_accuracy: 0.9196 - val_loss: 0.1651 - learning_rate: 0.0010
    Epoch 84/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9566 - loss: 0.1952 - val_accuracy: 0.9322 - val_loss: 0.1596 - learning_rate: 0.0010
    Epoch 85/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9508 - loss: 0.2000 - val_accuracy: 0.9372 - val_loss: 0.1580 - learning_rate: 0.0010
    Epoch 86/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9524 - loss: 0.1999 - val_accuracy: 0.9296 - val_loss: 0.1543 - learning_rate: 0.0010
    Epoch 87/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9558 - loss: 0.1949 - val_accuracy: 0.9322 - val_loss: 0.1613 - learning_rate: 0.0010
    Epoch 88/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9499 - loss: 0.1931 - val_accuracy: 0.9372 - val_loss: 0.1494 - learning_rate: 0.0010
    Epoch 89/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9533 - loss: 0.1902 - val_accuracy: 0.9372 - val_loss: 0.1545 - learning_rate: 0.0010
    Epoch 90/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9524 - loss: 0.1917 - val_accuracy: 0.9296 - val_loss: 0.1563 - learning_rate: 0.0010
    Epoch 91/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9491 - loss: 0.1886 - val_accuracy: 0.9372 - val_loss: 0.1559 - learning_rate: 0.0010
    Epoch 92/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9508 - loss: 0.1854 - val_accuracy: 0.9296 - val_loss: 0.1657 - learning_rate: 0.0010
    Epoch 93/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9524 - loss: 0.1850 - val_accuracy: 0.9372 - val_loss: 0.1549 - learning_rate: 0.0010
    Epoch 94/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9541 - loss: 0.1824 - val_accuracy: 0.9372 - val_loss: 0.1565 - learning_rate: 0.0010
    Epoch 95/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9558 - loss: 0.1829 - val_accuracy: 0.9347 - val_loss: 0.1512 - learning_rate: 0.0010
    Epoch 96/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9549 - loss: 0.1780 - val_accuracy: 0.9397 - val_loss: 0.1558 - learning_rate: 0.0010
    Epoch 97/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9524 - loss: 0.1778 - val_accuracy: 0.9422 - val_loss: 0.1532 - learning_rate: 5.0000e-04
    Epoch 98/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9516 - loss: 0.1800 - val_accuracy: 0.9347 - val_loss: 0.1471 - learning_rate: 5.0000e-04
    Epoch 99/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 124ms/step - accuracy: 0.9524 - loss: 0.1724 - val_accuracy: 0.9422 - val_loss: 0.1426 - learning_rate: 5.0000e-04
    Epoch 100/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9508 - loss: 0.1761 - val_accuracy: 0.9347 - val_loss: 0.1460 - learning_rate: 5.0000e-04
    Epoch 101/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9558 - loss: 0.1709 - val_accuracy: 0.9422 - val_loss: 0.1475 - learning_rate: 5.0000e-04
    Epoch 102/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9499 - loss: 0.1743 - val_accuracy: 0.9422 - val_loss: 0.1539 - learning_rate: 5.0000e-04
    Epoch 103/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9508 - loss: 0.1720 - val_accuracy: 0.9422 - val_loss: 0.1436 - learning_rate: 5.0000e-04
    Epoch 104/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 96ms/step - accuracy: 0.9516 - loss: 0.1762 - val_accuracy: 0.9422 - val_loss: 0.1391 - learning_rate: 5.0000e-04
    Epoch 105/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9516 - loss: 0.1654 - val_accuracy: 0.9422 - val_loss: 0.1516 - learning_rate: 5.0000e-04
    Epoch 106/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9549 - loss: 0.1717 - val_accuracy: 0.9422 - val_loss: 0.1486 - learning_rate: 5.0000e-04
    Epoch 107/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.9541 - loss: 0.1718 - val_accuracy: 0.9347 - val_loss: 0.1408 - learning_rate: 5.0000e-04
    Epoch 108/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9549 - loss: 0.1708 - val_accuracy: 0.9422 - val_loss: 0.1389 - learning_rate: 5.0000e-04
    Epoch 109/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9508 - loss: 0.1698 - val_accuracy: 0.9422 - val_loss: 0.1459 - learning_rate: 5.0000e-04
    Epoch 110/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9499 - loss: 0.1705 - val_accuracy: 0.9422 - val_loss: 0.1370 - learning_rate: 5.0000e-04
    Epoch 111/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9524 - loss: 0.1694 - val_accuracy: 0.9422 - val_loss: 0.1456 - learning_rate: 5.0000e-04
    Epoch 112/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9499 - loss: 0.1732 - val_accuracy: 0.9422 - val_loss: 0.1370 - learning_rate: 5.0000e-04
    Epoch 113/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9516 - loss: 0.1630 - val_accuracy: 0.9422 - val_loss: 0.1379 - learning_rate: 5.0000e-04
    Epoch 114/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9541 - loss: 0.1678 - val_accuracy: 0.9422 - val_loss: 0.1370 - learning_rate: 5.0000e-04
    Epoch 115/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9533 - loss: 0.1660 - val_accuracy: 0.9422 - val_loss: 0.1346 - learning_rate: 5.0000e-04
    Epoch 116/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9533 - loss: 0.1645 - val_accuracy: 0.9422 - val_loss: 0.1433 - learning_rate: 5.0000e-04
    Epoch 117/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9533 - loss: 0.1674 - val_accuracy: 0.9422 - val_loss: 0.1460 - learning_rate: 5.0000e-04
    Epoch 118/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9524 - loss: 0.1676 - val_accuracy: 0.9422 - val_loss: 0.1340 - learning_rate: 5.0000e-04
    Epoch 119/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9516 - loss: 0.1627 - val_accuracy: 0.9422 - val_loss: 0.1360 - learning_rate: 5.0000e-04
    Epoch 120/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9524 - loss: 0.1632 - val_accuracy: 0.9422 - val_loss: 0.1355 - learning_rate: 5.0000e-04
    Epoch 121/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9541 - loss: 0.1640 - val_accuracy: 0.9422 - val_loss: 0.1364 - learning_rate: 5.0000e-04
    Epoch 122/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9508 - loss: 0.1672 - val_accuracy: 0.9422 - val_loss: 0.1373 - learning_rate: 5.0000e-04
    Epoch 123/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9491 - loss: 0.1653 - val_accuracy: 0.9422 - val_loss: 0.1339 - learning_rate: 5.0000e-04
    Epoch 124/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9541 - loss: 0.1645 - val_accuracy: 0.9422 - val_loss: 0.1356 - learning_rate: 5.0000e-04
    Epoch 125/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9541 - loss: 0.1606 - val_accuracy: 0.9422 - val_loss: 0.1385 - learning_rate: 5.0000e-04
    Epoch 126/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9491 - loss: 0.1653 - val_accuracy: 0.9422 - val_loss: 0.1359 - learning_rate: 5.0000e-04
    Epoch 127/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9524 - loss: 0.1581 - val_accuracy: 0.9422 - val_loss: 0.1326 - learning_rate: 5.0000e-04
    Epoch 128/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9549 - loss: 0.1635 - val_accuracy: 0.9422 - val_loss: 0.1357 - learning_rate: 5.0000e-04
    Epoch 129/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9541 - loss: 0.1620 - val_accuracy: 0.9422 - val_loss: 0.1318 - learning_rate: 5.0000e-04
    Epoch 130/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9574 - loss: 0.1624 - val_accuracy: 0.9422 - val_loss: 0.1301 - learning_rate: 5.0000e-04
    Epoch 131/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9541 - loss: 0.1612 - val_accuracy: 0.9422 - val_loss: 0.1302 - learning_rate: 5.0000e-04
    Epoch 132/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9541 - loss: 0.1611 - val_accuracy: 0.9422 - val_loss: 0.1321 - learning_rate: 5.0000e-04
    Epoch 133/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9508 - loss: 0.1582 - val_accuracy: 0.9548 - val_loss: 0.1285 - learning_rate: 5.0000e-04
    Epoch 134/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9549 - loss: 0.1590 - val_accuracy: 0.9422 - val_loss: 0.1368 - learning_rate: 5.0000e-04
    Epoch 135/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9516 - loss: 0.1658 - val_accuracy: 0.9548 - val_loss: 0.1291 - learning_rate: 5.0000e-04
    Epoch 136/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9566 - loss: 0.1558 - val_accuracy: 0.9422 - val_loss: 0.1293 - learning_rate: 5.0000e-04
    Epoch 137/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9533 - loss: 0.1582 - val_accuracy: 0.9422 - val_loss: 0.1309 - learning_rate: 5.0000e-04
    Epoch 138/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9524 - loss: 0.1600 - val_accuracy: 0.9573 - val_loss: 0.1188 - learning_rate: 5.0000e-04
    Epoch 139/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9558 - loss: 0.1518 - val_accuracy: 0.9422 - val_loss: 0.1348 - learning_rate: 5.0000e-04
    Epoch 140/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.9533 - loss: 0.1583 - val_accuracy: 0.9548 - val_loss: 0.1254 - learning_rate: 5.0000e-04
    Epoch 141/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.9508 - loss: 0.1563 - val_accuracy: 0.9548 - val_loss: 0.1259 - learning_rate: 5.0000e-04
    Epoch 142/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9533 - loss: 0.1527 - val_accuracy: 0.9548 - val_loss: 0.1222 - learning_rate: 5.0000e-04
    Epoch 143/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9549 - loss: 0.1573 - val_accuracy: 0.9422 - val_loss: 0.1308 - learning_rate: 5.0000e-04
    Epoch 144/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9574 - loss: 0.1566 - val_accuracy: 0.9548 - val_loss: 0.1250 - learning_rate: 5.0000e-04
    Epoch 145/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9541 - loss: 0.1535 - val_accuracy: 0.9548 - val_loss: 0.1290 - learning_rate: 5.0000e-04
    Epoch 146/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9541 - loss: 0.1554 - val_accuracy: 0.9422 - val_loss: 0.1322 - learning_rate: 5.0000e-04
    Epoch 147/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9566 - loss: 0.1554 - val_accuracy: 0.9548 - val_loss: 0.1242 - learning_rate: 2.5000e-04
    Epoch 148/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9524 - loss: 0.1546 - val_accuracy: 0.9573 - val_loss: 0.1221 - learning_rate: 2.5000e-04
    Epoch 149/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9549 - loss: 0.1524 - val_accuracy: 0.9573 - val_loss: 0.1179 - learning_rate: 2.5000e-04
    Epoch 150/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9549 - loss: 0.1519 - val_accuracy: 0.9573 - val_loss: 0.1190 - learning_rate: 2.5000e-04
    


    
![png](bigru_modulo_fase_c0_files/bigru_modulo_fase_c0_5_5.png)
    


    
    ==========================================================================================
    Entrenando experimento: bigru_binario_z_fa_e1_e2_c0boost_3_0
    ==========================================================================================
    Epoch 1/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m7s[0m 111ms/step - accuracy: 0.7045 - loss: 0.9588 - val_accuracy: 0.7940 - val_loss: 0.5692 - learning_rate: 0.0010
    Epoch 2/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8047 - loss: 0.8790 - val_accuracy: 0.7839 - val_loss: 0.5560 - learning_rate: 0.0010
    Epoch 3/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8222 - loss: 0.8436 - val_accuracy: 0.7889 - val_loss: 0.5278 - learning_rate: 0.0010
    Epoch 4/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8372 - loss: 0.7979 - val_accuracy: 0.8040 - val_loss: 0.5116 - learning_rate: 0.0010
    Epoch 5/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8397 - loss: 0.7472 - val_accuracy: 0.7940 - val_loss: 0.4887 - learning_rate: 0.0010
    Epoch 6/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8356 - loss: 0.7273 - val_accuracy: 0.8015 - val_loss: 0.4727 - learning_rate: 0.0010
    Epoch 7/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8230 - loss: 0.6998 - val_accuracy: 0.8040 - val_loss: 0.4724 - learning_rate: 0.0010
    Epoch 8/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8214 - loss: 0.6751 - val_accuracy: 0.8015 - val_loss: 0.4564 - learning_rate: 0.0010
    Epoch 9/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8255 - loss: 0.6576 - val_accuracy: 0.8065 - val_loss: 0.4500 - learning_rate: 0.0010
    Epoch 10/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8255 - loss: 0.6535 - val_accuracy: 0.7889 - val_loss: 0.4398 - learning_rate: 0.0010
    Epoch 11/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8255 - loss: 0.6262 - val_accuracy: 0.7889 - val_loss: 0.4387 - learning_rate: 0.0010
    Epoch 12/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8289 - loss: 0.6160 - val_accuracy: 0.7940 - val_loss: 0.4180 - learning_rate: 0.0010
    Epoch 13/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8306 - loss: 0.6133 - val_accuracy: 0.8166 - val_loss: 0.4117 - learning_rate: 0.0010
    Epoch 14/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8230 - loss: 0.6299 - val_accuracy: 0.8241 - val_loss: 0.4061 - learning_rate: 0.0010
    Epoch 15/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8247 - loss: 0.6003 - val_accuracy: 0.8241 - val_loss: 0.4000 - learning_rate: 0.0010
    Epoch 16/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8431 - loss: 0.5885 - val_accuracy: 0.8166 - val_loss: 0.3869 - learning_rate: 0.0010
    Epoch 17/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8464 - loss: 0.5845 - val_accuracy: 0.8367 - val_loss: 0.3810 - learning_rate: 0.0010
    Epoch 18/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8431 - loss: 0.5714 - val_accuracy: 0.8693 - val_loss: 0.3609 - learning_rate: 0.0010
    Epoch 19/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8506 - loss: 0.5723 - val_accuracy: 0.8342 - val_loss: 0.3643 - learning_rate: 0.0010
    Epoch 20/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8456 - loss: 0.5646 - val_accuracy: 0.8392 - val_loss: 0.3585 - learning_rate: 0.0010
    Epoch 21/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8539 - loss: 0.5438 - val_accuracy: 0.8844 - val_loss: 0.3392 - learning_rate: 0.0010
    Epoch 22/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8548 - loss: 0.5503 - val_accuracy: 0.8894 - val_loss: 0.3311 - learning_rate: 0.0010
    Epoch 23/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8556 - loss: 0.5414 - val_accuracy: 0.8894 - val_loss: 0.3232 - learning_rate: 0.0010
    Epoch 24/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8573 - loss: 0.5259 - val_accuracy: 0.8945 - val_loss: 0.3115 - learning_rate: 0.0010
    Epoch 25/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8581 - loss: 0.5234 - val_accuracy: 0.8945 - val_loss: 0.3057 - learning_rate: 0.0010
    Epoch 26/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8664 - loss: 0.5163 - val_accuracy: 0.8945 - val_loss: 0.2998 - learning_rate: 0.0010
    Epoch 27/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8706 - loss: 0.5044 - val_accuracy: 0.8945 - val_loss: 0.2969 - learning_rate: 0.0010
    Epoch 28/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8806 - loss: 0.4977 - val_accuracy: 0.8920 - val_loss: 0.2926 - learning_rate: 0.0010
    Epoch 29/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8840 - loss: 0.4763 - val_accuracy: 0.8995 - val_loss: 0.2922 - learning_rate: 0.0010
    Epoch 30/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8831 - loss: 0.4794 - val_accuracy: 0.8970 - val_loss: 0.2849 - learning_rate: 0.0010
    Epoch 31/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8831 - loss: 0.4854 - val_accuracy: 0.8970 - val_loss: 0.2776 - learning_rate: 0.0010
    Epoch 32/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8873 - loss: 0.4711 - val_accuracy: 0.8970 - val_loss: 0.2784 - learning_rate: 0.0010
    Epoch 33/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8923 - loss: 0.4456 - val_accuracy: 0.8970 - val_loss: 0.2757 - learning_rate: 0.0010
    Epoch 34/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8973 - loss: 0.4327 - val_accuracy: 0.8995 - val_loss: 0.2679 - learning_rate: 0.0010
    Epoch 35/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9040 - loss: 0.4090 - val_accuracy: 0.9020 - val_loss: 0.2643 - learning_rate: 0.0010
    Epoch 36/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9040 - loss: 0.4092 - val_accuracy: 0.9146 - val_loss: 0.2509 - learning_rate: 0.0010
    Epoch 37/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9073 - loss: 0.4195 - val_accuracy: 0.9246 - val_loss: 0.2384 - learning_rate: 0.0010
    Epoch 38/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9165 - loss: 0.3937 - val_accuracy: 0.9246 - val_loss: 0.2354 - learning_rate: 0.0010
    Epoch 39/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9182 - loss: 0.3900 - val_accuracy: 0.9246 - val_loss: 0.2208 - learning_rate: 0.0010
    Epoch 40/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9224 - loss: 0.3859 - val_accuracy: 0.9322 - val_loss: 0.2123 - learning_rate: 0.0010
    Epoch 41/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9240 - loss: 0.3735 - val_accuracy: 0.9171 - val_loss: 0.2288 - learning_rate: 0.0010
    Epoch 42/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9132 - loss: 0.3998 - val_accuracy: 0.9322 - val_loss: 0.2113 - learning_rate: 0.0010
    Epoch 43/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9257 - loss: 0.3600 - val_accuracy: 0.9095 - val_loss: 0.2302 - learning_rate: 0.0010
    Epoch 44/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9165 - loss: 0.3923 - val_accuracy: 0.9296 - val_loss: 0.2165 - learning_rate: 0.0010
    Epoch 45/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9249 - loss: 0.3626 - val_accuracy: 0.9296 - val_loss: 0.2193 - learning_rate: 0.0010
    Epoch 46/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9190 - loss: 0.3753 - val_accuracy: 0.9296 - val_loss: 0.2135 - learning_rate: 0.0010
    Epoch 47/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9324 - loss: 0.3522 - val_accuracy: 0.9296 - val_loss: 0.2123 - learning_rate: 0.0010
    Epoch 48/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9299 - loss: 0.3604 - val_accuracy: 0.9322 - val_loss: 0.2052 - learning_rate: 0.0010
    Epoch 49/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9207 - loss: 0.3547 - val_accuracy: 0.9322 - val_loss: 0.2011 - learning_rate: 0.0010
    Epoch 50/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9257 - loss: 0.3557 - val_accuracy: 0.9322 - val_loss: 0.2034 - learning_rate: 0.0010
    Epoch 51/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9299 - loss: 0.3483 - val_accuracy: 0.9347 - val_loss: 0.1984 - learning_rate: 0.0010
    Epoch 52/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9332 - loss: 0.3332 - val_accuracy: 0.9347 - val_loss: 0.2024 - learning_rate: 0.0010
    Epoch 53/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9265 - loss: 0.3440 - val_accuracy: 0.9347 - val_loss: 0.1999 - learning_rate: 0.0010
    Epoch 54/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9299 - loss: 0.3464 - val_accuracy: 0.9322 - val_loss: 0.2101 - learning_rate: 0.0010
    Epoch 55/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9207 - loss: 0.3442 - val_accuracy: 0.9322 - val_loss: 0.2046 - learning_rate: 0.0010
    Epoch 56/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9240 - loss: 0.3280 - val_accuracy: 0.9296 - val_loss: 0.2021 - learning_rate: 0.0010
    Epoch 57/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9282 - loss: 0.3211 - val_accuracy: 0.9322 - val_loss: 0.1984 - learning_rate: 0.0010
    Epoch 58/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9307 - loss: 0.3203 - val_accuracy: 0.9322 - val_loss: 0.1991 - learning_rate: 0.0010
    Epoch 59/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9307 - loss: 0.3170 - val_accuracy: 0.9296 - val_loss: 0.1971 - learning_rate: 0.0010
    Epoch 60/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9332 - loss: 0.3137 - val_accuracy: 0.9322 - val_loss: 0.1912 - learning_rate: 0.0010
    Epoch 61/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9274 - loss: 0.3182 - val_accuracy: 0.9347 - val_loss: 0.1902 - learning_rate: 0.0010
    Epoch 62/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9349 - loss: 0.3015 - val_accuracy: 0.9347 - val_loss: 0.1866 - learning_rate: 0.0010
    Epoch 63/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9324 - loss: 0.3031 - val_accuracy: 0.9347 - val_loss: 0.1872 - learning_rate: 0.0010
    Epoch 64/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9307 - loss: 0.3029 - val_accuracy: 0.9347 - val_loss: 0.1907 - learning_rate: 0.0010
    Epoch 65/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9316 - loss: 0.3111 - val_accuracy: 0.9171 - val_loss: 0.2092 - learning_rate: 0.0010
    Epoch 66/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9349 - loss: 0.3068 - val_accuracy: 0.9171 - val_loss: 0.2052 - learning_rate: 0.0010
    Epoch 67/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9290 - loss: 0.2915 - val_accuracy: 0.9246 - val_loss: 0.2029 - learning_rate: 0.0010
    Epoch 68/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9324 - loss: 0.2898 - val_accuracy: 0.9322 - val_loss: 0.2021 - learning_rate: 0.0010
    Epoch 69/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9349 - loss: 0.2977 - val_accuracy: 0.9221 - val_loss: 0.1969 - learning_rate: 0.0010
    Epoch 70/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9332 - loss: 0.2872 - val_accuracy: 0.9347 - val_loss: 0.1934 - learning_rate: 0.0010
    Epoch 71/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9391 - loss: 0.2755 - val_accuracy: 0.9347 - val_loss: 0.1902 - learning_rate: 5.0000e-04
    Epoch 72/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9399 - loss: 0.2684 - val_accuracy: 0.9246 - val_loss: 0.1888 - learning_rate: 5.0000e-04
    Epoch 73/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9357 - loss: 0.2658 - val_accuracy: 0.9347 - val_loss: 0.1854 - learning_rate: 5.0000e-04
    Epoch 74/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9441 - loss: 0.2679 - val_accuracy: 0.9246 - val_loss: 0.1912 - learning_rate: 5.0000e-04
    Epoch 75/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9399 - loss: 0.2713 - val_accuracy: 0.9322 - val_loss: 0.1829 - learning_rate: 5.0000e-04
    Epoch 76/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9382 - loss: 0.2697 - val_accuracy: 0.9271 - val_loss: 0.1806 - learning_rate: 5.0000e-04
    Epoch 77/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9357 - loss: 0.2629 - val_accuracy: 0.9271 - val_loss: 0.1841 - learning_rate: 5.0000e-04
    Epoch 78/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9374 - loss: 0.2589 - val_accuracy: 0.9347 - val_loss: 0.1786 - learning_rate: 5.0000e-04
    Epoch 79/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9407 - loss: 0.2661 - val_accuracy: 0.9372 - val_loss: 0.1797 - learning_rate: 5.0000e-04
    Epoch 80/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9407 - loss: 0.2715 - val_accuracy: 0.9347 - val_loss: 0.1731 - learning_rate: 5.0000e-04
    Epoch 81/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9391 - loss: 0.2621 - val_accuracy: 0.9372 - val_loss: 0.1797 - learning_rate: 5.0000e-04
    Epoch 82/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9457 - loss: 0.2517 - val_accuracy: 0.9296 - val_loss: 0.1782 - learning_rate: 5.0000e-04
    Epoch 83/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9382 - loss: 0.2530 - val_accuracy: 0.9296 - val_loss: 0.1843 - learning_rate: 5.0000e-04
    Epoch 84/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9441 - loss: 0.2569 - val_accuracy: 0.9045 - val_loss: 0.1749 - learning_rate: 5.0000e-04
    Epoch 85/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9457 - loss: 0.2516 - val_accuracy: 0.9372 - val_loss: 0.1737 - learning_rate: 5.0000e-04
    Epoch 86/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9399 - loss: 0.2564 - val_accuracy: 0.9095 - val_loss: 0.1789 - learning_rate: 5.0000e-04
    Epoch 87/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9457 - loss: 0.2637 - val_accuracy: 0.9271 - val_loss: 0.1692 - learning_rate: 5.0000e-04
    Epoch 88/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9399 - loss: 0.2568 - val_accuracy: 0.9296 - val_loss: 0.1763 - learning_rate: 5.0000e-04
    Epoch 89/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9457 - loss: 0.2472 - val_accuracy: 0.9045 - val_loss: 0.1703 - learning_rate: 5.0000e-04
    Epoch 90/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9382 - loss: 0.2540 - val_accuracy: 0.9045 - val_loss: 0.1712 - learning_rate: 5.0000e-04
    Epoch 91/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9432 - loss: 0.2385 - val_accuracy: 0.9422 - val_loss: 0.1645 - learning_rate: 5.0000e-04
    Epoch 92/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9391 - loss: 0.2521 - val_accuracy: 0.9296 - val_loss: 0.1692 - learning_rate: 5.0000e-04
    Epoch 93/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9449 - loss: 0.2397 - val_accuracy: 0.9347 - val_loss: 0.1655 - learning_rate: 5.0000e-04
    Epoch 94/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9457 - loss: 0.2425 - val_accuracy: 0.9372 - val_loss: 0.1753 - learning_rate: 5.0000e-04
    Epoch 95/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9424 - loss: 0.2501 - val_accuracy: 0.9347 - val_loss: 0.1684 - learning_rate: 5.0000e-04
    Epoch 96/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9382 - loss: 0.2472 - val_accuracy: 0.9121 - val_loss: 0.1653 - learning_rate: 5.0000e-04
    Epoch 97/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9482 - loss: 0.2421 - val_accuracy: 0.9347 - val_loss: 0.1653 - learning_rate: 5.0000e-04
    Epoch 98/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9441 - loss: 0.2374 - val_accuracy: 0.9246 - val_loss: 0.1637 - learning_rate: 5.0000e-04
    Epoch 99/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9441 - loss: 0.2334 - val_accuracy: 0.9347 - val_loss: 0.1683 - learning_rate: 5.0000e-04
    Epoch 100/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9416 - loss: 0.2402 - val_accuracy: 0.9347 - val_loss: 0.1672 - learning_rate: 5.0000e-04
    Epoch 101/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9399 - loss: 0.2333 - val_accuracy: 0.9296 - val_loss: 0.1707 - learning_rate: 5.0000e-04
    Epoch 102/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9424 - loss: 0.2357 - val_accuracy: 0.9347 - val_loss: 0.1668 - learning_rate: 5.0000e-04
    Epoch 103/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9449 - loss: 0.2315 - val_accuracy: 0.9372 - val_loss: 0.1633 - learning_rate: 5.0000e-04
    Epoch 104/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9466 - loss: 0.2348 - val_accuracy: 0.9347 - val_loss: 0.1609 - learning_rate: 5.0000e-04
    Epoch 105/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9357 - loss: 0.2681 - val_accuracy: 0.9422 - val_loss: 0.1658 - learning_rate: 5.0000e-04
    Epoch 106/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9457 - loss: 0.2365 - val_accuracy: 0.9422 - val_loss: 0.1653 - learning_rate: 5.0000e-04
    Epoch 107/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9407 - loss: 0.2301 - val_accuracy: 0.9497 - val_loss: 0.1622 - learning_rate: 5.0000e-04
    Epoch 108/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9391 - loss: 0.2356 - val_accuracy: 0.9347 - val_loss: 0.1700 - learning_rate: 5.0000e-04
    Epoch 109/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9374 - loss: 0.2300 - val_accuracy: 0.9422 - val_loss: 0.1558 - learning_rate: 5.0000e-04
    Epoch 110/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9441 - loss: 0.2254 - val_accuracy: 0.9422 - val_loss: 0.1623 - learning_rate: 5.0000e-04
    Epoch 111/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 117ms/step - accuracy: 0.9391 - loss: 0.2335 - val_accuracy: 0.9422 - val_loss: 0.1589 - learning_rate: 5.0000e-04
    Epoch 112/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9432 - loss: 0.2306 - val_accuracy: 0.9372 - val_loss: 0.1615 - learning_rate: 5.0000e-04
    Epoch 113/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9341 - loss: 0.2506 - val_accuracy: 0.9322 - val_loss: 0.1530 - learning_rate: 5.0000e-04
    Epoch 114/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9382 - loss: 0.2300 - val_accuracy: 0.9422 - val_loss: 0.1535 - learning_rate: 5.0000e-04
    Epoch 115/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9407 - loss: 0.2249 - val_accuracy: 0.9296 - val_loss: 0.1637 - learning_rate: 5.0000e-04
    Epoch 116/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9424 - loss: 0.2289 - val_accuracy: 0.9397 - val_loss: 0.1593 - learning_rate: 5.0000e-04
    Epoch 117/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9424 - loss: 0.2241 - val_accuracy: 0.9472 - val_loss: 0.1554 - learning_rate: 5.0000e-04
    Epoch 118/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9432 - loss: 0.2291 - val_accuracy: 0.9397 - val_loss: 0.1599 - learning_rate: 5.0000e-04
    Epoch 119/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 122ms/step - accuracy: 0.9382 - loss: 0.2252 - val_accuracy: 0.9347 - val_loss: 0.1592 - learning_rate: 5.0000e-04
    Epoch 120/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 105ms/step - accuracy: 0.9416 - loss: 0.2210 - val_accuracy: 0.9548 - val_loss: 0.1552 - learning_rate: 5.0000e-04
    Epoch 121/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 103ms/step - accuracy: 0.9366 - loss: 0.2256 - val_accuracy: 0.9548 - val_loss: 0.1542 - learning_rate: 5.0000e-04
    Epoch 122/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 115ms/step - accuracy: 0.9441 - loss: 0.2232 - val_accuracy: 0.9573 - val_loss: 0.1541 - learning_rate: 2.5000e-04
    Epoch 123/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9407 - loss: 0.2202 - val_accuracy: 0.9573 - val_loss: 0.1525 - learning_rate: 2.5000e-04
    Epoch 124/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 103ms/step - accuracy: 0.9366 - loss: 0.2252 - val_accuracy: 0.9573 - val_loss: 0.1515 - learning_rate: 2.5000e-04
    Epoch 125/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.9449 - loss: 0.2194 - val_accuracy: 0.9472 - val_loss: 0.1473 - learning_rate: 2.5000e-04
    Epoch 126/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9416 - loss: 0.2284 - val_accuracy: 0.9472 - val_loss: 0.1480 - learning_rate: 2.5000e-04
    Epoch 127/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9441 - loss: 0.2225 - val_accuracy: 0.9472 - val_loss: 0.1497 - learning_rate: 2.5000e-04
    Epoch 128/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9432 - loss: 0.2244 - val_accuracy: 0.9472 - val_loss: 0.1492 - learning_rate: 2.5000e-04
    Epoch 129/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9474 - loss: 0.2208 - val_accuracy: 0.9497 - val_loss: 0.1512 - learning_rate: 2.5000e-04
    Epoch 130/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9441 - loss: 0.2345 - val_accuracy: 0.9548 - val_loss: 0.1453 - learning_rate: 2.5000e-04
    Epoch 131/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9466 - loss: 0.2180 - val_accuracy: 0.9497 - val_loss: 0.1492 - learning_rate: 2.5000e-04
    Epoch 132/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9491 - loss: 0.2251 - val_accuracy: 0.9497 - val_loss: 0.1479 - learning_rate: 2.5000e-04
    Epoch 133/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9474 - loss: 0.2197 - val_accuracy: 0.9497 - val_loss: 0.1478 - learning_rate: 2.5000e-04
    Epoch 134/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9457 - loss: 0.2257 - val_accuracy: 0.9472 - val_loss: 0.1461 - learning_rate: 2.5000e-04
    Epoch 135/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9449 - loss: 0.2329 - val_accuracy: 0.9447 - val_loss: 0.1463 - learning_rate: 2.5000e-04
    Epoch 136/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9466 - loss: 0.2184 - val_accuracy: 0.9497 - val_loss: 0.1450 - learning_rate: 2.5000e-04
    Epoch 137/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9457 - loss: 0.2214 - val_accuracy: 0.9497 - val_loss: 0.1489 - learning_rate: 2.5000e-04
    Epoch 138/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9441 - loss: 0.2200 - val_accuracy: 0.9497 - val_loss: 0.1517 - learning_rate: 2.5000e-04
    Epoch 139/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9466 - loss: 0.2178 - val_accuracy: 0.9497 - val_loss: 0.1474 - learning_rate: 2.5000e-04
    Epoch 140/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9482 - loss: 0.2274 - val_accuracy: 0.9497 - val_loss: 0.1451 - learning_rate: 2.5000e-04
    Epoch 141/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9457 - loss: 0.2244 - val_accuracy: 0.9497 - val_loss: 0.1488 - learning_rate: 2.5000e-04
    Epoch 142/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9474 - loss: 0.2144 - val_accuracy: 0.9472 - val_loss: 0.1473 - learning_rate: 2.5000e-04
    Epoch 143/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9457 - loss: 0.2104 - val_accuracy: 0.9397 - val_loss: 0.1565 - learning_rate: 2.5000e-04
    Epoch 144/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9474 - loss: 0.2318 - val_accuracy: 0.9397 - val_loss: 0.1540 - learning_rate: 2.5000e-04
    Epoch 145/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.9482 - loss: 0.2239 - val_accuracy: 0.9322 - val_loss: 0.1569 - learning_rate: 1.2500e-04
    Epoch 146/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9499 - loss: 0.2073 - val_accuracy: 0.9322 - val_loss: 0.1577 - learning_rate: 1.2500e-04
    Epoch 147/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9508 - loss: 0.2128 - val_accuracy: 0.9472 - val_loss: 0.1540 - learning_rate: 1.2500e-04
    Epoch 148/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9466 - loss: 0.2133 - val_accuracy: 0.9447 - val_loss: 0.1536 - learning_rate: 1.2500e-04
    Epoch 149/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.9499 - loss: 0.2155 - val_accuracy: 0.9447 - val_loss: 0.1504 - learning_rate: 1.2500e-04
    Epoch 150/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9524 - loss: 0.2135 - val_accuracy: 0.9347 - val_loss: 0.1564 - learning_rate: 1.2500e-04
    


    
![png](bigru_modulo_fase_c0_files/bigru_modulo_fase_c0_5_7.png)
    


    
    ==========================================================================================
    Entrenando experimento: bigru_binario_z_fa_e1_e2_c0boost_4_0
    ==========================================================================================
    Epoch 1/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m7s[0m 111ms/step - accuracy: 0.5501 - loss: 1.1482 - val_accuracy: 0.8467 - val_loss: 0.5381 - learning_rate: 0.0010
    Epoch 2/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.7763 - loss: 0.9800 - val_accuracy: 0.8065 - val_loss: 0.5261 - learning_rate: 0.0010
    Epoch 3/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.7813 - loss: 0.8823 - val_accuracy: 0.8065 - val_loss: 0.4931 - learning_rate: 0.0010
    Epoch 4/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.7863 - loss: 0.8001 - val_accuracy: 0.8216 - val_loss: 0.4646 - learning_rate: 0.0010
    Epoch 5/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.7972 - loss: 0.7768 - val_accuracy: 0.8015 - val_loss: 0.4617 - learning_rate: 0.0010
    Epoch 6/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.7771 - loss: 0.7630 - val_accuracy: 0.8116 - val_loss: 0.4537 - learning_rate: 0.0010
    Epoch 7/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.7805 - loss: 0.7300 - val_accuracy: 0.7990 - val_loss: 0.4387 - learning_rate: 0.0010
    Epoch 8/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8005 - loss: 0.7256 - val_accuracy: 0.8166 - val_loss: 0.4314 - learning_rate: 0.0010
    Epoch 9/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.7988 - loss: 0.7177 - val_accuracy: 0.8116 - val_loss: 0.4358 - learning_rate: 0.0010
    Epoch 10/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8055 - loss: 0.7017 - val_accuracy: 0.8241 - val_loss: 0.4212 - learning_rate: 0.0010
    Epoch 11/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.7972 - loss: 0.7110 - val_accuracy: 0.8216 - val_loss: 0.4198 - learning_rate: 0.0010
    Epoch 12/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 93ms/step - accuracy: 0.8105 - loss: 0.6930 - val_accuracy: 0.8166 - val_loss: 0.4203 - learning_rate: 0.0010
    Epoch 13/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.8122 - loss: 0.6938 - val_accuracy: 0.8367 - val_loss: 0.4103 - learning_rate: 0.0010
    Epoch 14/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 94ms/step - accuracy: 0.8088 - loss: 0.6759 - val_accuracy: 0.8191 - val_loss: 0.4172 - learning_rate: 0.0010
    Epoch 15/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 105ms/step - accuracy: 0.8097 - loss: 0.6830 - val_accuracy: 0.8367 - val_loss: 0.4152 - learning_rate: 0.0010
    Epoch 16/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 104ms/step - accuracy: 0.8155 - loss: 0.6626 - val_accuracy: 0.8367 - val_loss: 0.3905 - learning_rate: 0.0010
    Epoch 17/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 107ms/step - accuracy: 0.8314 - loss: 0.6553 - val_accuracy: 0.8367 - val_loss: 0.3920 - learning_rate: 0.0010
    Epoch 18/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 104ms/step - accuracy: 0.8255 - loss: 0.6574 - val_accuracy: 0.8367 - val_loss: 0.3889 - learning_rate: 0.0010
    Epoch 19/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.8289 - loss: 0.6514 - val_accuracy: 0.8166 - val_loss: 0.3661 - learning_rate: 0.0010
    Epoch 20/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8331 - loss: 0.6466 - val_accuracy: 0.8166 - val_loss: 0.3673 - learning_rate: 0.0010
    Epoch 21/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8289 - loss: 0.6233 - val_accuracy: 0.8266 - val_loss: 0.3490 - learning_rate: 0.0010
    Epoch 22/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8439 - loss: 0.6308 - val_accuracy: 0.8568 - val_loss: 0.3383 - learning_rate: 0.0010
    Epoch 23/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8414 - loss: 0.6057 - val_accuracy: 0.8593 - val_loss: 0.3283 - learning_rate: 0.0010
    Epoch 24/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8439 - loss: 0.5942 - val_accuracy: 0.8668 - val_loss: 0.3145 - learning_rate: 0.0010
    Epoch 25/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8464 - loss: 0.5879 - val_accuracy: 0.8920 - val_loss: 0.3045 - learning_rate: 0.0010
    Epoch 26/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8481 - loss: 0.5774 - val_accuracy: 0.8920 - val_loss: 0.3038 - learning_rate: 0.0010
    Epoch 27/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8456 - loss: 0.5745 - val_accuracy: 0.8618 - val_loss: 0.3193 - learning_rate: 0.0010
    Epoch 28/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8614 - loss: 0.5555 - val_accuracy: 0.8794 - val_loss: 0.3131 - learning_rate: 0.0010
    Epoch 29/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8639 - loss: 0.5573 - val_accuracy: 0.8945 - val_loss: 0.2914 - learning_rate: 0.0010
    Epoch 30/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.8497 - loss: 0.5649 - val_accuracy: 0.8894 - val_loss: 0.3002 - learning_rate: 0.0010
    Epoch 31/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8706 - loss: 0.5346 - val_accuracy: 0.8894 - val_loss: 0.2953 - learning_rate: 0.0010
    Epoch 32/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8639 - loss: 0.5562 - val_accuracy: 0.8869 - val_loss: 0.3086 - learning_rate: 0.0010
    Epoch 33/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8681 - loss: 0.5203 - val_accuracy: 0.8744 - val_loss: 0.3043 - learning_rate: 0.0010
    Epoch 34/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8639 - loss: 0.5403 - val_accuracy: 0.8945 - val_loss: 0.2787 - learning_rate: 0.0010
    Epoch 35/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8689 - loss: 0.5319 - val_accuracy: 0.8894 - val_loss: 0.2824 - learning_rate: 0.0010
    Epoch 36/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8623 - loss: 0.5249 - val_accuracy: 0.8894 - val_loss: 0.2776 - learning_rate: 0.0010
    Epoch 37/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8673 - loss: 0.5259 - val_accuracy: 0.8920 - val_loss: 0.2756 - learning_rate: 0.0010
    Epoch 38/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8823 - loss: 0.5032 - val_accuracy: 0.8945 - val_loss: 0.2733 - learning_rate: 0.0010
    Epoch 39/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8781 - loss: 0.5037 - val_accuracy: 0.8995 - val_loss: 0.2792 - learning_rate: 0.0010
    Epoch 40/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8723 - loss: 0.5052 - val_accuracy: 0.9020 - val_loss: 0.2757 - learning_rate: 0.0010
    Epoch 41/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8748 - loss: 0.5047 - val_accuracy: 0.9020 - val_loss: 0.2706 - learning_rate: 0.0010
    Epoch 42/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.8873 - loss: 0.4869 - val_accuracy: 0.9020 - val_loss: 0.2668 - learning_rate: 0.0010
    Epoch 43/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.8840 - loss: 0.4833 - val_accuracy: 0.9020 - val_loss: 0.2663 - learning_rate: 0.0010
    Epoch 44/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8740 - loss: 0.4893 - val_accuracy: 0.9020 - val_loss: 0.2655 - learning_rate: 0.0010
    Epoch 45/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.8790 - loss: 0.4694 - val_accuracy: 0.9020 - val_loss: 0.2642 - learning_rate: 0.0010
    Epoch 46/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8715 - loss: 0.5043 - val_accuracy: 0.8719 - val_loss: 0.2690 - learning_rate: 0.0010
    Epoch 47/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8806 - loss: 0.4626 - val_accuracy: 0.8744 - val_loss: 0.2643 - learning_rate: 0.0010
    Epoch 48/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.8840 - loss: 0.4698 - val_accuracy: 0.8744 - val_loss: 0.2700 - learning_rate: 0.0010
    Epoch 49/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8831 - loss: 0.4633 - val_accuracy: 0.8769 - val_loss: 0.2619 - learning_rate: 0.0010
    Epoch 50/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8923 - loss: 0.4549 - val_accuracy: 0.8819 - val_loss: 0.2501 - learning_rate: 0.0010
    Epoch 51/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 105ms/step - accuracy: 0.8881 - loss: 0.4426 - val_accuracy: 0.8769 - val_loss: 0.2541 - learning_rate: 0.0010
    Epoch 52/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8957 - loss: 0.4524 - val_accuracy: 0.9095 - val_loss: 0.2415 - learning_rate: 0.0010
    Epoch 53/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8915 - loss: 0.4368 - val_accuracy: 0.8693 - val_loss: 0.2502 - learning_rate: 0.0010
    Epoch 54/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9007 - loss: 0.4027 - val_accuracy: 0.9045 - val_loss: 0.2011 - learning_rate: 0.0010
    Epoch 55/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9090 - loss: 0.4191 - val_accuracy: 0.8794 - val_loss: 0.2548 - learning_rate: 0.0010
    Epoch 56/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.9023 - loss: 0.3980 - val_accuracy: 0.8869 - val_loss: 0.2221 - learning_rate: 0.0010
    Epoch 57/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9124 - loss: 0.4563 - val_accuracy: 0.8794 - val_loss: 0.2283 - learning_rate: 0.0010
    Epoch 58/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9157 - loss: 0.3871 - val_accuracy: 0.8869 - val_loss: 0.2381 - learning_rate: 0.0010
    Epoch 59/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9207 - loss: 0.3940 - val_accuracy: 0.8894 - val_loss: 0.2350 - learning_rate: 0.0010
    Epoch 60/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9073 - loss: 0.3857 - val_accuracy: 0.9171 - val_loss: 0.2055 - learning_rate: 0.0010
    Epoch 61/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.9090 - loss: 0.3822 - val_accuracy: 0.9397 - val_loss: 0.1727 - learning_rate: 0.0010
    Epoch 62/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9115 - loss: 0.3780 - val_accuracy: 0.9020 - val_loss: 0.2115 - learning_rate: 0.0010
    Epoch 63/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9157 - loss: 0.3670 - val_accuracy: 0.8945 - val_loss: 0.2071 - learning_rate: 0.0010
    Epoch 64/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9082 - loss: 0.3750 - val_accuracy: 0.8844 - val_loss: 0.2187 - learning_rate: 0.0010
    Epoch 65/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9040 - loss: 0.3732 - val_accuracy: 0.9045 - val_loss: 0.1963 - learning_rate: 0.0010
    Epoch 66/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9023 - loss: 0.3880 - val_accuracy: 0.8869 - val_loss: 0.2162 - learning_rate: 0.0010
    Epoch 67/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.9140 - loss: 0.3514 - val_accuracy: 0.8920 - val_loss: 0.1916 - learning_rate: 0.0010
    Epoch 68/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9190 - loss: 0.3420 - val_accuracy: 0.8869 - val_loss: 0.2170 - learning_rate: 0.0010
    Epoch 69/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9240 - loss: 0.3524 - val_accuracy: 0.8920 - val_loss: 0.2174 - learning_rate: 0.0010
    Epoch 70/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9090 - loss: 0.3478 - val_accuracy: 0.9020 - val_loss: 0.2018 - learning_rate: 5.0000e-04
    Epoch 71/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9082 - loss: 0.3482 - val_accuracy: 0.9070 - val_loss: 0.1892 - learning_rate: 5.0000e-04
    Epoch 72/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9140 - loss: 0.3334 - val_accuracy: 0.9296 - val_loss: 0.1849 - learning_rate: 5.0000e-04
    Epoch 73/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9132 - loss: 0.3397 - val_accuracy: 0.8945 - val_loss: 0.1908 - learning_rate: 5.0000e-04
    Epoch 74/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9107 - loss: 0.3405 - val_accuracy: 0.9271 - val_loss: 0.1797 - learning_rate: 5.0000e-04
    Epoch 75/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9124 - loss: 0.3343 - val_accuracy: 0.9271 - val_loss: 0.1796 - learning_rate: 5.0000e-04
    Epoch 76/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9140 - loss: 0.3274 - val_accuracy: 0.9020 - val_loss: 0.1865 - learning_rate: 5.0000e-04
    Epoch 77/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9174 - loss: 0.3388 - val_accuracy: 0.9347 - val_loss: 0.1734 - learning_rate: 5.0000e-04
    Epoch 78/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9232 - loss: 0.3253 - val_accuracy: 0.9045 - val_loss: 0.1967 - learning_rate: 2.5000e-04
    Epoch 79/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9240 - loss: 0.3266 - val_accuracy: 0.9020 - val_loss: 0.2039 - learning_rate: 2.5000e-04
    Epoch 80/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 103ms/step - accuracy: 0.9240 - loss: 0.3225 - val_accuracy: 0.9020 - val_loss: 0.2027 - learning_rate: 2.5000e-04
    Epoch 81/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 110ms/step - accuracy: 0.9240 - loss: 0.3228 - val_accuracy: 0.9020 - val_loss: 0.2017 - learning_rate: 2.5000e-04
    


    
![png](bigru_modulo_fase_c0_files/bigru_modulo_fase_c0_5_9.png)
    


    
    ==========================================================================================
    Entrenando experimento: bigru_binario_z_fa_e1_e2_c0boost_5_0
    ==========================================================================================
    Epoch 1/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m8s[0m 116ms/step - accuracy: 0.4992 - loss: 1.3038 - val_accuracy: 0.6231 - val_loss: 0.6571 - learning_rate: 0.0010
    Epoch 2/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.6828 - loss: 1.1145 - val_accuracy: 0.7261 - val_loss: 0.5960 - learning_rate: 0.0010
    Epoch 3/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.7362 - loss: 0.9591 - val_accuracy: 0.7563 - val_loss: 0.5272 - learning_rate: 0.0010
    Epoch 4/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.7604 - loss: 0.8837 - val_accuracy: 0.7437 - val_loss: 0.5105 - learning_rate: 0.0010
    Epoch 5/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.7671 - loss: 0.8648 - val_accuracy: 0.7864 - val_loss: 0.4988 - learning_rate: 0.0010
    Epoch 6/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.7830 - loss: 0.8246 - val_accuracy: 0.7864 - val_loss: 0.5023 - learning_rate: 0.0010
    Epoch 7/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.7813 - loss: 0.8197 - val_accuracy: 0.7915 - val_loss: 0.5027 - learning_rate: 0.0010
    Epoch 8/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.7871 - loss: 0.8028 - val_accuracy: 0.7889 - val_loss: 0.4908 - learning_rate: 0.0010
    Epoch 9/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.7855 - loss: 0.7992 - val_accuracy: 0.7940 - val_loss: 0.4814 - learning_rate: 0.0010
    Epoch 10/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.7863 - loss: 0.8008 - val_accuracy: 0.7940 - val_loss: 0.4729 - learning_rate: 0.0010
    Epoch 11/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.7988 - loss: 0.7773 - val_accuracy: 0.7990 - val_loss: 0.4652 - learning_rate: 0.0010
    Epoch 12/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 105ms/step - accuracy: 0.8030 - loss: 0.7831 - val_accuracy: 0.8065 - val_loss: 0.4581 - learning_rate: 0.0010
    Epoch 13/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.8047 - loss: 0.7730 - val_accuracy: 0.7889 - val_loss: 0.4697 - learning_rate: 0.0010
    Epoch 14/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8080 - loss: 0.7630 - val_accuracy: 0.7940 - val_loss: 0.4696 - learning_rate: 0.0010
    Epoch 15/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 104ms/step - accuracy: 0.8147 - loss: 0.7517 - val_accuracy: 0.8241 - val_loss: 0.4334 - learning_rate: 0.0010
    Epoch 16/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 107ms/step - accuracy: 0.8038 - loss: 0.7835 - val_accuracy: 0.8090 - val_loss: 0.4576 - learning_rate: 0.0010
    Epoch 17/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.8130 - loss: 0.7713 - val_accuracy: 0.8116 - val_loss: 0.4495 - learning_rate: 0.0010
    Epoch 18/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.8055 - loss: 0.7792 - val_accuracy: 0.8116 - val_loss: 0.4609 - learning_rate: 0.0010
    Epoch 19/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8130 - loss: 0.7483 - val_accuracy: 0.7915 - val_loss: 0.4646 - learning_rate: 0.0010
    Epoch 20/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8164 - loss: 0.7564 - val_accuracy: 0.8116 - val_loss: 0.4406 - learning_rate: 0.0010
    Epoch 21/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8172 - loss: 0.7400 - val_accuracy: 0.8166 - val_loss: 0.4395 - learning_rate: 0.0010
    Epoch 22/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8247 - loss: 0.7284 - val_accuracy: 0.8367 - val_loss: 0.4144 - learning_rate: 0.0010
    Epoch 23/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8230 - loss: 0.7276 - val_accuracy: 0.8266 - val_loss: 0.4335 - learning_rate: 0.0010
    Epoch 24/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8172 - loss: 0.7467 - val_accuracy: 0.8216 - val_loss: 0.4358 - learning_rate: 0.0010
    Epoch 25/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8230 - loss: 0.7116 - val_accuracy: 0.8392 - val_loss: 0.4081 - learning_rate: 0.0010
    Epoch 26/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8364 - loss: 0.7144 - val_accuracy: 0.8392 - val_loss: 0.4114 - learning_rate: 0.0010
    Epoch 27/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8272 - loss: 0.7288 - val_accuracy: 0.8392 - val_loss: 0.4087 - learning_rate: 0.0010
    Epoch 28/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8389 - loss: 0.7150 - val_accuracy: 0.8317 - val_loss: 0.3999 - learning_rate: 0.0010
    Epoch 29/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8297 - loss: 0.7151 - val_accuracy: 0.8342 - val_loss: 0.4092 - learning_rate: 0.0010
    Epoch 30/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8331 - loss: 0.6965 - val_accuracy: 0.8342 - val_loss: 0.3877 - learning_rate: 0.0010
    Epoch 31/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 103ms/step - accuracy: 0.8364 - loss: 0.6978 - val_accuracy: 0.8367 - val_loss: 0.3672 - learning_rate: 0.0010
    Epoch 32/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 104ms/step - accuracy: 0.8322 - loss: 0.7102 - val_accuracy: 0.8291 - val_loss: 0.3633 - learning_rate: 0.0010
    Epoch 33/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8372 - loss: 0.7050 - val_accuracy: 0.8392 - val_loss: 0.3685 - learning_rate: 0.0010
    Epoch 34/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8381 - loss: 0.6726 - val_accuracy: 0.8291 - val_loss: 0.3565 - learning_rate: 0.0010
    Epoch 35/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8364 - loss: 0.6851 - val_accuracy: 0.8442 - val_loss: 0.3546 - learning_rate: 0.0010
    Epoch 36/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 123ms/step - accuracy: 0.8447 - loss: 0.6738 - val_accuracy: 0.8442 - val_loss: 0.3546 - learning_rate: 0.0010
    Epoch 37/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8489 - loss: 0.6622 - val_accuracy: 0.8467 - val_loss: 0.3414 - learning_rate: 0.0010
    Epoch 38/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 103ms/step - accuracy: 0.8414 - loss: 0.6579 - val_accuracy: 0.8467 - val_loss: 0.3358 - learning_rate: 0.0010
    Epoch 39/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.8581 - loss: 0.6719 - val_accuracy: 0.8568 - val_loss: 0.3544 - learning_rate: 0.0010
    Epoch 40/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8548 - loss: 0.6302 - val_accuracy: 0.8518 - val_loss: 0.3214 - learning_rate: 0.0010
    Epoch 41/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8514 - loss: 0.6274 - val_accuracy: 0.8643 - val_loss: 0.3123 - learning_rate: 0.0010
    Epoch 42/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.8506 - loss: 0.6219 - val_accuracy: 0.8693 - val_loss: 0.3051 - learning_rate: 0.0010
    Epoch 43/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8598 - loss: 0.5851 - val_accuracy: 0.8794 - val_loss: 0.2915 - learning_rate: 0.0010
    Epoch 44/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8548 - loss: 0.5793 - val_accuracy: 0.8920 - val_loss: 0.2734 - learning_rate: 0.0010
    Epoch 45/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8698 - loss: 0.5796 - val_accuracy: 0.8920 - val_loss: 0.2749 - learning_rate: 0.0010
    Epoch 46/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8731 - loss: 0.5567 - val_accuracy: 0.8920 - val_loss: 0.2586 - learning_rate: 0.0010
    Epoch 47/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8740 - loss: 0.5405 - val_accuracy: 0.9020 - val_loss: 0.2502 - learning_rate: 0.0010
    Epoch 48/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 104ms/step - accuracy: 0.8756 - loss: 0.5263 - val_accuracy: 0.9070 - val_loss: 0.2460 - learning_rate: 0.0010
    Epoch 49/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 105ms/step - accuracy: 0.8790 - loss: 0.5229 - val_accuracy: 0.9020 - val_loss: 0.2361 - learning_rate: 0.0010
    Epoch 50/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.8898 - loss: 0.5160 - val_accuracy: 0.8945 - val_loss: 0.2374 - learning_rate: 0.0010
    Epoch 51/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.8731 - loss: 0.4907 - val_accuracy: 0.8945 - val_loss: 0.2432 - learning_rate: 0.0010
    Epoch 52/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 115ms/step - accuracy: 0.8773 - loss: 0.5160 - val_accuracy: 0.8945 - val_loss: 0.2327 - learning_rate: 0.0010
    Epoch 53/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m9s[0m 206ms/step - accuracy: 0.8948 - loss: 0.4894 - val_accuracy: 0.8945 - val_loss: 0.2241 - learning_rate: 0.0010
    Epoch 54/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.8865 - loss: 0.5008 - val_accuracy: 0.8945 - val_loss: 0.2213 - learning_rate: 0.0010
    Epoch 55/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8898 - loss: 0.4952 - val_accuracy: 0.9146 - val_loss: 0.2192 - learning_rate: 0.0010
    Epoch 56/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.8907 - loss: 0.4853 - val_accuracy: 0.8945 - val_loss: 0.2221 - learning_rate: 0.0010
    Epoch 57/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8940 - loss: 0.4467 - val_accuracy: 0.9020 - val_loss: 0.2150 - learning_rate: 0.0010
    Epoch 58/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8881 - loss: 0.4688 - val_accuracy: 0.8970 - val_loss: 0.2219 - learning_rate: 0.0010
    Epoch 59/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8881 - loss: 0.4598 - val_accuracy: 0.9020 - val_loss: 0.2095 - learning_rate: 0.0010
    Epoch 60/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.8907 - loss: 0.4728 - val_accuracy: 0.9070 - val_loss: 0.2118 - learning_rate: 0.0010
    Epoch 61/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.8856 - loss: 0.4603 - val_accuracy: 0.8920 - val_loss: 0.2172 - learning_rate: 0.0010
    Epoch 62/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.8898 - loss: 0.4528 - val_accuracy: 0.9045 - val_loss: 0.2151 - learning_rate: 0.0010
    Epoch 63/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.8940 - loss: 0.4485 - val_accuracy: 0.9146 - val_loss: 0.2062 - learning_rate: 0.0010
    Epoch 64/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8890 - loss: 0.4562 - val_accuracy: 0.9020 - val_loss: 0.2077 - learning_rate: 0.0010
    Epoch 65/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 100ms/step - accuracy: 0.8998 - loss: 0.4291 - val_accuracy: 0.9146 - val_loss: 0.2030 - learning_rate: 0.0010
    Epoch 66/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8957 - loss: 0.4379 - val_accuracy: 0.9121 - val_loss: 0.2059 - learning_rate: 0.0010
    Epoch 67/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.8990 - loss: 0.4248 - val_accuracy: 0.9196 - val_loss: 0.1886 - learning_rate: 0.0010
    Epoch 68/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.8957 - loss: 0.4204 - val_accuracy: 0.9221 - val_loss: 0.1938 - learning_rate: 0.0010
    Epoch 69/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8998 - loss: 0.4193 - val_accuracy: 0.9221 - val_loss: 0.1869 - learning_rate: 0.0010
    Epoch 70/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9048 - loss: 0.4028 - val_accuracy: 0.8995 - val_loss: 0.2050 - learning_rate: 0.0010
    Epoch 71/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9073 - loss: 0.3997 - val_accuracy: 0.9296 - val_loss: 0.1871 - learning_rate: 0.0010
    Epoch 72/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9073 - loss: 0.3856 - val_accuracy: 0.9121 - val_loss: 0.1923 - learning_rate: 0.0010
    Epoch 73/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9098 - loss: 0.3768 - val_accuracy: 0.9221 - val_loss: 0.1905 - learning_rate: 0.0010
    Epoch 74/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9107 - loss: 0.3912 - val_accuracy: 0.9296 - val_loss: 0.1876 - learning_rate: 0.0010
    Epoch 75/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9057 - loss: 0.3874 - val_accuracy: 0.9171 - val_loss: 0.1933 - learning_rate: 0.0010
    Epoch 76/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.8998 - loss: 0.3783 - val_accuracy: 0.9422 - val_loss: 0.1725 - learning_rate: 0.0010
    Epoch 77/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 103ms/step - accuracy: 0.9165 - loss: 0.3589 - val_accuracy: 0.9422 - val_loss: 0.1764 - learning_rate: 0.0010
    Epoch 78/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.9224 - loss: 0.3518 - val_accuracy: 0.9246 - val_loss: 0.1799 - learning_rate: 0.0010
    Epoch 79/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9157 - loss: 0.3592 - val_accuracy: 0.9171 - val_loss: 0.1875 - learning_rate: 0.0010
    Epoch 80/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9182 - loss: 0.3435 - val_accuracy: 0.9171 - val_loss: 0.1878 - learning_rate: 0.0010
    Epoch 81/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9174 - loss: 0.3445 - val_accuracy: 0.9171 - val_loss: 0.2023 - learning_rate: 0.0010
    Epoch 82/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9257 - loss: 0.3257 - val_accuracy: 0.9196 - val_loss: 0.1821 - learning_rate: 0.0010
    Epoch 83/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9182 - loss: 0.3290 - val_accuracy: 0.9171 - val_loss: 0.1920 - learning_rate: 0.0010
    Epoch 84/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9232 - loss: 0.3248 - val_accuracy: 0.9171 - val_loss: 0.1935 - learning_rate: 0.0010
    Epoch 85/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9332 - loss: 0.3105 - val_accuracy: 0.9246 - val_loss: 0.1676 - learning_rate: 5.0000e-04
    Epoch 86/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9341 - loss: 0.3061 - val_accuracy: 0.9322 - val_loss: 0.1712 - learning_rate: 5.0000e-04
    Epoch 87/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9366 - loss: 0.2971 - val_accuracy: 0.9246 - val_loss: 0.1724 - learning_rate: 5.0000e-04
    Epoch 88/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9257 - loss: 0.3019 - val_accuracy: 0.9246 - val_loss: 0.1667 - learning_rate: 5.0000e-04
    Epoch 89/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9240 - loss: 0.3033 - val_accuracy: 0.9372 - val_loss: 0.1642 - learning_rate: 5.0000e-04
    Epoch 90/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.9349 - loss: 0.2911 - val_accuracy: 0.9246 - val_loss: 0.1668 - learning_rate: 5.0000e-04
    Epoch 91/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9324 - loss: 0.2997 - val_accuracy: 0.9372 - val_loss: 0.1606 - learning_rate: 5.0000e-04
    Epoch 92/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9416 - loss: 0.2891 - val_accuracy: 0.9271 - val_loss: 0.1657 - learning_rate: 5.0000e-04
    Epoch 93/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9374 - loss: 0.2836 - val_accuracy: 0.9472 - val_loss: 0.1587 - learning_rate: 5.0000e-04
    Epoch 94/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9341 - loss: 0.2896 - val_accuracy: 0.9372 - val_loss: 0.1653 - learning_rate: 5.0000e-04
    Epoch 95/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9332 - loss: 0.2854 - val_accuracy: 0.9372 - val_loss: 0.1630 - learning_rate: 5.0000e-04
    Epoch 96/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9349 - loss: 0.2893 - val_accuracy: 0.9246 - val_loss: 0.1616 - learning_rate: 5.0000e-04
    Epoch 97/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9374 - loss: 0.2848 - val_accuracy: 0.9372 - val_loss: 0.1634 - learning_rate: 5.0000e-04
    Epoch 98/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9391 - loss: 0.2856 - val_accuracy: 0.9171 - val_loss: 0.1680 - learning_rate: 5.0000e-04
    Epoch 99/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9407 - loss: 0.2702 - val_accuracy: 0.9246 - val_loss: 0.1590 - learning_rate: 5.0000e-04
    Epoch 100/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9391 - loss: 0.2795 - val_accuracy: 0.9397 - val_loss: 0.1582 - learning_rate: 5.0000e-04
    Epoch 101/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9382 - loss: 0.2779 - val_accuracy: 0.9246 - val_loss: 0.1622 - learning_rate: 5.0000e-04
    Epoch 102/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9382 - loss: 0.2774 - val_accuracy: 0.9372 - val_loss: 0.1593 - learning_rate: 5.0000e-04
    Epoch 103/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9399 - loss: 0.2610 - val_accuracy: 0.9372 - val_loss: 0.1588 - learning_rate: 5.0000e-04
    Epoch 104/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9399 - loss: 0.2699 - val_accuracy: 0.9246 - val_loss: 0.1607 - learning_rate: 5.0000e-04
    Epoch 105/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9399 - loss: 0.2738 - val_accuracy: 0.9171 - val_loss: 0.1677 - learning_rate: 5.0000e-04
    Epoch 106/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9432 - loss: 0.2697 - val_accuracy: 0.9372 - val_loss: 0.1576 - learning_rate: 5.0000e-04
    Epoch 107/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9432 - loss: 0.2710 - val_accuracy: 0.9246 - val_loss: 0.1685 - learning_rate: 5.0000e-04
    Epoch 108/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9432 - loss: 0.2630 - val_accuracy: 0.9171 - val_loss: 0.1622 - learning_rate: 5.0000e-04
    Epoch 109/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9432 - loss: 0.2605 - val_accuracy: 0.9623 - val_loss: 0.1500 - learning_rate: 5.0000e-04
    Epoch 110/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9432 - loss: 0.2676 - val_accuracy: 0.9246 - val_loss: 0.1539 - learning_rate: 5.0000e-04
    Epoch 111/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9449 - loss: 0.2627 - val_accuracy: 0.9296 - val_loss: 0.1554 - learning_rate: 5.0000e-04
    Epoch 112/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9432 - loss: 0.2593 - val_accuracy: 0.9322 - val_loss: 0.1554 - learning_rate: 5.0000e-04
    Epoch 113/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9416 - loss: 0.2621 - val_accuracy: 0.9296 - val_loss: 0.1587 - learning_rate: 5.0000e-04
    Epoch 114/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9432 - loss: 0.2646 - val_accuracy: 0.9372 - val_loss: 0.1522 - learning_rate: 5.0000e-04
    Epoch 115/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9449 - loss: 0.2499 - val_accuracy: 0.9171 - val_loss: 0.1641 - learning_rate: 5.0000e-04
    Epoch 116/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9457 - loss: 0.2556 - val_accuracy: 0.9296 - val_loss: 0.1531 - learning_rate: 5.0000e-04
    Epoch 117/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9457 - loss: 0.2534 - val_accuracy: 0.9372 - val_loss: 0.1457 - learning_rate: 5.0000e-04
    Epoch 118/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9441 - loss: 0.2562 - val_accuracy: 0.9322 - val_loss: 0.1533 - learning_rate: 5.0000e-04
    Epoch 119/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9432 - loss: 0.2484 - val_accuracy: 0.9296 - val_loss: 0.1517 - learning_rate: 5.0000e-04
    Epoch 120/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9491 - loss: 0.2457 - val_accuracy: 0.9322 - val_loss: 0.1478 - learning_rate: 5.0000e-04
    Epoch 121/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9391 - loss: 0.2629 - val_accuracy: 0.9296 - val_loss: 0.1480 - learning_rate: 5.0000e-04
    Epoch 122/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9449 - loss: 0.2531 - val_accuracy: 0.9296 - val_loss: 0.1469 - learning_rate: 5.0000e-04
    Epoch 123/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9449 - loss: 0.2437 - val_accuracy: 0.9347 - val_loss: 0.1525 - learning_rate: 5.0000e-04
    Epoch 124/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9466 - loss: 0.2482 - val_accuracy: 0.9296 - val_loss: 0.1513 - learning_rate: 5.0000e-04
    Epoch 125/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9482 - loss: 0.2452 - val_accuracy: 0.9296 - val_loss: 0.1480 - learning_rate: 5.0000e-04
    Epoch 126/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.9457 - loss: 0.2501 - val_accuracy: 0.9296 - val_loss: 0.1525 - learning_rate: 2.5000e-04
    Epoch 127/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9474 - loss: 0.2492 - val_accuracy: 0.9296 - val_loss: 0.1487 - learning_rate: 2.5000e-04
    Epoch 128/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9516 - loss: 0.2512 - val_accuracy: 0.9347 - val_loss: 0.1568 - learning_rate: 2.5000e-04
    Epoch 129/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9466 - loss: 0.2422 - val_accuracy: 0.9296 - val_loss: 0.1494 - learning_rate: 2.5000e-04
    Epoch 130/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.9558 - loss: 0.2412 - val_accuracy: 0.9548 - val_loss: 0.1433 - learning_rate: 2.5000e-04
    Epoch 131/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9491 - loss: 0.2537 - val_accuracy: 0.9296 - val_loss: 0.1501 - learning_rate: 2.5000e-04
    Epoch 132/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9491 - loss: 0.2436 - val_accuracy: 0.9296 - val_loss: 0.1451 - learning_rate: 2.5000e-04
    Epoch 133/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 100ms/step - accuracy: 0.9482 - loss: 0.2451 - val_accuracy: 0.9296 - val_loss: 0.1478 - learning_rate: 2.5000e-04
    Epoch 134/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9499 - loss: 0.2505 - val_accuracy: 0.9347 - val_loss: 0.1488 - learning_rate: 2.5000e-04
    Epoch 135/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9491 - loss: 0.2567 - val_accuracy: 0.9296 - val_loss: 0.1463 - learning_rate: 2.5000e-04
    Epoch 136/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9491 - loss: 0.2438 - val_accuracy: 0.9347 - val_loss: 0.1470 - learning_rate: 2.5000e-04
    Epoch 137/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9466 - loss: 0.2476 - val_accuracy: 0.9347 - val_loss: 0.1486 - learning_rate: 2.5000e-04
    Epoch 138/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9549 - loss: 0.2425 - val_accuracy: 0.9347 - val_loss: 0.1492 - learning_rate: 2.5000e-04
    Epoch 139/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 97ms/step - accuracy: 0.9591 - loss: 0.2425 - val_accuracy: 0.9020 - val_loss: 0.1759 - learning_rate: 1.2500e-04
    Epoch 140/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9574 - loss: 0.2366 - val_accuracy: 0.9146 - val_loss: 0.1723 - learning_rate: 1.2500e-04
    Epoch 141/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9516 - loss: 0.2377 - val_accuracy: 0.9045 - val_loss: 0.1749 - learning_rate: 1.2500e-04
    Epoch 142/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 101ms/step - accuracy: 0.9524 - loss: 0.2381 - val_accuracy: 0.9095 - val_loss: 0.1703 - learning_rate: 1.2500e-04
    Epoch 143/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 95ms/step - accuracy: 0.9533 - loss: 0.2412 - val_accuracy: 0.9146 - val_loss: 0.1715 - learning_rate: 1.2500e-04
    Epoch 144/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9524 - loss: 0.2405 - val_accuracy: 0.9095 - val_loss: 0.1721 - learning_rate: 1.2500e-04
    Epoch 145/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 100ms/step - accuracy: 0.9533 - loss: 0.2353 - val_accuracy: 0.9146 - val_loss: 0.1745 - learning_rate: 1.2500e-04
    Epoch 146/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 102ms/step - accuracy: 0.9549 - loss: 0.2303 - val_accuracy: 0.9045 - val_loss: 0.1765 - learning_rate: 1.2500e-04
    Epoch 147/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 96ms/step - accuracy: 0.9549 - loss: 0.2347 - val_accuracy: 0.9045 - val_loss: 0.1773 - learning_rate: 6.2500e-05
    Epoch 148/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9591 - loss: 0.2301 - val_accuracy: 0.8995 - val_loss: 0.1791 - learning_rate: 6.2500e-05
    Epoch 149/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 99ms/step - accuracy: 0.9566 - loss: 0.2326 - val_accuracy: 0.9146 - val_loss: 0.1745 - learning_rate: 6.2500e-05
    Epoch 150/150
    [1m38/38[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m4s[0m 98ms/step - accuracy: 0.9516 - loss: 0.2389 - val_accuracy: 0.9146 - val_loss: 0.1773 - learning_rate: 6.2500e-05
    


    
![png](bigru_modulo_fase_c0_files/bigru_modulo_fase_c0_5_11.png)
    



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
      <td>bigru_binario_z_fa_e1_e2_c0boost_1_0</td>
      <td>1.0</td>
      <td>0.952261</td>
      <td>0.984127</td>
      <td>0.7750</td>
      <td>0.867133</td>
      <td>0.946269</td>
      <td>0.996855</td>
      <td>0.970904</td>
      <td>0.9425</td>
      <td>0.890411</td>
      <td>0.8125</td>
      <td>0.849673</td>
      <td>0.954128</td>
      <td>0.975000</td>
      <td>0.964451</td>
      <td>150</td>
    </tr>
    <tr>
      <th>1</th>
      <td>bigru_binario_z_fa_e1_e2_c0boost_1_5</td>
      <td>1.5</td>
      <td>0.942211</td>
      <td>0.983051</td>
      <td>0.7250</td>
      <td>0.834532</td>
      <td>0.935103</td>
      <td>0.996855</td>
      <td>0.964992</td>
      <td>0.9450</td>
      <td>0.891892</td>
      <td>0.8250</td>
      <td>0.857143</td>
      <td>0.957055</td>
      <td>0.975000</td>
      <td>0.965944</td>
      <td>150</td>
    </tr>
    <tr>
      <th>2</th>
      <td>bigru_binario_z_fa_e1_e2_c0boost_2_0</td>
      <td>2.0</td>
      <td>0.957286</td>
      <td>0.970149</td>
      <td>0.8125</td>
      <td>0.884354</td>
      <td>0.954683</td>
      <td>0.993711</td>
      <td>0.973806</td>
      <td>0.9325</td>
      <td>0.827160</td>
      <td>0.8375</td>
      <td>0.832298</td>
      <td>0.959248</td>
      <td>0.956250</td>
      <td>0.957746</td>
      <td>150</td>
    </tr>
    <tr>
      <th>4</th>
      <td>bigru_binario_z_fa_e1_e2_c0boost_4_0</td>
      <td>4.0</td>
      <td>0.939698</td>
      <td>0.966667</td>
      <td>0.7250</td>
      <td>0.828571</td>
      <td>0.934911</td>
      <td>0.993711</td>
      <td>0.963415</td>
      <td>0.9425</td>
      <td>0.890411</td>
      <td>0.8125</td>
      <td>0.849673</td>
      <td>0.954128</td>
      <td>0.975000</td>
      <td>0.964451</td>
      <td>81</td>
    </tr>
    <tr>
      <th>5</th>
      <td>bigru_binario_z_fa_e1_e2_c0boost_5_0</td>
      <td>5.0</td>
      <td>0.954774</td>
      <td>0.918919</td>
      <td>0.8500</td>
      <td>0.883117</td>
      <td>0.962963</td>
      <td>0.981132</td>
      <td>0.971963</td>
      <td>0.9075</td>
      <td>0.721649</td>
      <td>0.8750</td>
      <td>0.790960</td>
      <td>0.966997</td>
      <td>0.915625</td>
      <td>0.940610</td>
      <td>150</td>
    </tr>
    <tr>
      <th>3</th>
      <td>bigru_binario_z_fa_e1_e2_c0boost_3_0</td>
      <td>3.0</td>
      <td>0.949749</td>
      <td>0.894737</td>
      <td>0.8500</td>
      <td>0.871795</td>
      <td>0.962733</td>
      <td>0.974843</td>
      <td>0.968750</td>
      <td>0.9200</td>
      <td>0.772727</td>
      <td>0.8500</td>
      <td>0.809524</td>
      <td>0.961538</td>
      <td>0.937500</td>
      <td>0.949367</td>
      <td>150</td>
    </tr>
  </tbody>
</table>
</div>



```python
best_run_name = results_df.iloc[0]['run_name']
best_info = trained_models[best_run_name]
best_model = best_info['model']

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
    'embedding_dim': EMBEDDING_DIM,
}

with open(OUTPUT_DIR / 'resumen_bigru_binario_z_fa_e1_e2.json', 'w', encoding='utf-8') as file:
    json.dump(summary, file, ensure_ascii=False, indent=2)

print(f'Resumen guardado en: {OUTPUT_DIR.resolve()}')
```

    Mejor experimento según precision(C0) en validación: bigru_binario_z_fa_e1_e2_c0boost_1_0
    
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
      <td>0.984127</td>
      <td>0.775000</td>
      <td>0.867133</td>
      <td>80.000000</td>
    </tr>
    <tr>
      <th>NO_C0</th>
      <td>0.946269</td>
      <td>0.996855</td>
      <td>0.970904</td>
      <td>318.000000</td>
    </tr>
    <tr>
      <th>accuracy</th>
      <td>0.952261</td>
      <td>0.952261</td>
      <td>0.952261</td>
      <td>0.952261</td>
    </tr>
    <tr>
      <th>macro avg</th>
      <td>0.965198</td>
      <td>0.885928</td>
      <td>0.919018</td>
      <td>398.000000</td>
    </tr>
    <tr>
      <th>weighted avg</th>
      <td>0.953878</td>
      <td>0.952261</td>
      <td>0.950045</td>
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
      <td>0.890411</td>
      <td>0.81250</td>
      <td>0.849673</td>
      <td>80.0000</td>
    </tr>
    <tr>
      <th>NO_C0</th>
      <td>0.954128</td>
      <td>0.97500</td>
      <td>0.964451</td>
      <td>320.0000</td>
    </tr>
    <tr>
      <th>accuracy</th>
      <td>0.942500</td>
      <td>0.94250</td>
      <td>0.942500</td>
      <td>0.9425</td>
    </tr>
    <tr>
      <th>macro avg</th>
      <td>0.922270</td>
      <td>0.89375</td>
      <td>0.907062</td>
      <td>400.0000</td>
    </tr>
    <tr>
      <th>weighted avg</th>
      <td>0.941385</td>
      <td>0.94250</td>
      <td>0.941496</td>
      <td>400.0000</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](bigru_modulo_fase_c0_files/bigru_modulo_fase_c0_6_4.png)
    


    Resumen guardado en: D:\Tesis_alejandra\datos_Pedro\resultados_bigru_binario_z_fa_e1_e2
    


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
      <td>0.78</td>
      <td>1.0</td>
      <td>0.6750</td>
      <td>1.0</td>
      <td>0</td>
      <td>1.0</td>
      <td>0.7625</td>
      <td>1.0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.80</td>
      <td>1.0</td>
      <td>0.6750</td>
      <td>1.0</td>
      <td>0</td>
      <td>1.0</td>
      <td>0.7625</td>
      <td>1.0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.82</td>
      <td>1.0</td>
      <td>0.6750</td>
      <td>1.0</td>
      <td>0</td>
      <td>1.0</td>
      <td>0.7625</td>
      <td>1.0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.84</td>
      <td>1.0</td>
      <td>0.6625</td>
      <td>1.0</td>
      <td>0</td>
      <td>1.0</td>
      <td>0.7625</td>
      <td>1.0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.86</td>
      <td>1.0</td>
      <td>0.6625</td>
      <td>1.0</td>
      <td>0</td>
      <td>1.0</td>
      <td>0.7625</td>
      <td>1.0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>5</th>
      <td>0.88</td>
      <td>1.0</td>
      <td>0.6625</td>
      <td>1.0</td>
      <td>0</td>
      <td>1.0</td>
      <td>0.7625</td>
      <td>1.0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>6</th>
      <td>0.90</td>
      <td>1.0</td>
      <td>0.6500</td>
      <td>1.0</td>
      <td>0</td>
      <td>1.0</td>
      <td>0.7500</td>
      <td>1.0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>7</th>
      <td>0.92</td>
      <td>1.0</td>
      <td>0.6500</td>
      <td>1.0</td>
      <td>0</td>
      <td>1.0</td>
      <td>0.7500</td>
      <td>1.0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>8</th>
      <td>0.94</td>
      <td>1.0</td>
      <td>0.6125</td>
      <td>1.0</td>
      <td>0</td>
      <td>1.0</td>
      <td>0.7500</td>
      <td>1.0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>9</th>
      <td>0.96</td>
      <td>1.0</td>
      <td>0.6000</td>
      <td>1.0</td>
      <td>0</td>
      <td>1.0</td>
      <td>0.7375</td>
      <td>1.0</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>


    Umbral conservador sugerido: 0.78
    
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
      <td>0.76250</td>
      <td>0.865248</td>
      <td>80.0000</td>
    </tr>
    <tr>
      <th>NO_C0</th>
      <td>0.943953</td>
      <td>1.00000</td>
      <td>0.971168</td>
      <td>320.0000</td>
    </tr>
    <tr>
      <th>accuracy</th>
      <td>0.952500</td>
      <td>0.95250</td>
      <td>0.952500</td>
      <td>0.9525</td>
    </tr>
    <tr>
      <th>macro avg</th>
      <td>0.971976</td>
      <td>0.88125</td>
      <td>0.918208</td>
      <td>400.0000</td>
    </tr>
    <tr>
      <th>weighted avg</th>
      <td>0.955162</td>
      <td>0.95250</td>
      <td>0.949984</td>
      <td>400.0000</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](bigru_modulo_fase_c0_files/bigru_modulo_fase_c0_7_4.png)
    


    Exploración de umbral guardada en: resultados_bigru_binario_z_fa_e1_e2\exploracion_umbral_c0.csv
    
