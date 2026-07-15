from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path
from typing import Iterable

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
import tensorflow as tf
from tensorflow import keras


SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

TREATMENTS_TO_KEEP = ["C0", "C1", "C2", "C3", "C4"]
EMBEDDING_DIM = 16
FEATURE_EXPERIMENTS = {
    "Z_FA": ["modulo", "fase"],
    "R_X": ["resistencia", "reactancia"],
    "e1_e2": ["e1", "e2"],
}
ARCHITECTURE_EXPERIMENTS = {
    "GRU": "gru",
    "BiGRU": "bigru",
}


COLUMN_CANDIDATES = {
    "lomo": ["lomo"],
    "repeticion": ["repeticion", "repetición", "repetition"],
    "frecuencia": ["f", "frecuencia", "frequency"],
    "modulo": ["z", "modulo", "módulo", "modulo_z"],
    "fase": ["fa", "fase", "phase"],
    "resistencia": ["r", "resistencia", "resistance"],
    "reactancia": ["x", "reactancia", "reactance"],
    "e1": ["e1"],
    "e2": ["e2"],
    "target": ["tratamiento_cod", "tratamiento", "target", "y"],
}


def normalize_name(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text.strip().lower().replace(" ", "_")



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
            "No se pudieron localizar estas columnas obligatorias: "
            f"{missing}. Columnas disponibles: {list(columns)}"
        )

    return resolved



def load_dataframe(data_path: Path, hdf_key: str) -> pd.DataFrame:
    if data_path.suffix.lower() in {".h5", ".hdf5"}:
        return pd.read_hdf(data_path, key=hdf_key)
    if data_path.suffix.lower() == ".parquet":
        return pd.read_parquet(data_path)
    raise ValueError(f"Formato no soportado: {data_path.suffix}")


def filter_treatments(
    df: pd.DataFrame,
    target_column: str,
    allowed_treatments: list[str],
) -> pd.DataFrame:
    work = df.copy()
    work[target_column] = work[target_column].astype(str).str.strip()
    work = work[work[target_column].isin(allowed_treatments)].copy()
    return work



def build_sequences(
    df: pd.DataFrame,
    columns: dict[str, str],
    seq_len: int,
    feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    work = df[
        [
            columns["lomo"],
            columns["repeticion"],
            columns["frecuencia"],
            columns["target"],
            *[columns[name] for name in feature_names],
        ]
    ].copy()

    work = work.dropna()
    work = work.sort_values(
        [columns["lomo"], columns["repeticion"], columns["frecuencia"]]
    )

    sequences = []
    labels = []
    lomo_ids = []
    repetition_ids = []
    treatment_ids = []
    skipped_by_length = 0
    skipped_by_target = 0

    group_cols = [columns["lomo"], columns["repeticion"], columns["target"]]
    grouped = work.groupby(group_cols, sort=False)

    for (lomo_value, repetition_value, treatment_value), group in grouped:
        if len(group) != seq_len:
            skipped_by_length += 1
            continue

        unique_targets = group[columns["target"]].dropna().unique()
        if len(unique_targets) != 1:
            skipped_by_target += 1
            continue

        sequence = group[[columns[name] for name in feature_names]].to_numpy(
            dtype=np.float32
        )
        sequences.append(sequence)
        labels.append(unique_targets[0])
        lomo_ids.append(lomo_value)
        repetition_ids.append(repetition_value)
        treatment_ids.append(treatment_value)

    if not sequences:
        raise ValueError(
            "No se generó ninguna secuencia válida. Revisa si cada combinación "
            f"de lomo + repetición + tratamiento tiene exactamente {seq_len} muestras."
        )

    print(f"Secuencias válidas: {len(sequences)}")
    print(f"Secuencias descartadas por longitud != {seq_len}: {skipped_by_length}")
    print(f"Secuencias descartadas por target inconsistente: {skipped_by_target}")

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
    unique_lomos = pd.DataFrame({"lomo": lomo_ids, "y": y}).drop_duplicates("lomo")

    stratify_main = unique_lomos["y"]
    if stratify_main.value_counts().min() < 2:
        stratify_main = None
        print("Aviso: no hay suficientes lomos por clase para estratificar el test.")

    train_lomos, test_lomos = train_test_split(
        unique_lomos["lomo"],
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_main,
    )

    remaining = unique_lomos[unique_lomos["lomo"].isin(train_lomos)].copy()
    relative_val_size = val_size / (1.0 - test_size)
    stratify_val = remaining["y"]
    if len(remaining) < 2 or stratify_val.value_counts().min() < 2:
        stratify_val = None
        print("Aviso: no hay suficientes lomos por clase para estratificar validación.")

    train_lomos, val_lomos = train_test_split(
        remaining["lomo"],
        test_size=relative_val_size,
        random_state=random_state,
        stratify=stratify_val,
    )

    train_mask = np.isin(lomo_ids, train_lomos)
    val_mask = np.isin(lomo_ids, val_lomos)
    test_mask = np.isin(lomo_ids, test_lomos)

    split_data = (
        X[train_mask],
        X[val_mask],
        X[test_mask],
        y[train_mask],
        y[val_mask],
        y[test_mask],
        lomo_ids[train_mask],
        lomo_ids[val_mask],
        lomo_ids[test_mask],
    )
    split_masks = {"train": train_mask, "val": val_mask, "test": test_mask}
    return split_data, split_masks



def scale_sequences(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    n_features = X_train.shape[-1]

    X_train_2d = X_train.reshape(-1, n_features)
    X_val_2d = X_val.reshape(-1, n_features)
    X_test_2d = X_test.reshape(-1, n_features)

    X_train_scaled = scaler.fit_transform(X_train_2d).reshape(X_train.shape)
    X_val_scaled = scaler.transform(X_val_2d).reshape(X_val.shape)
    X_test_scaled = scaler.transform(X_test_2d).reshape(X_test.shape)

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler



def build_sequence_model(
    seq_len: int,
    n_features: int,
    n_classes: int,
    architecture: str,
    embedding_dim: int = EMBEDDING_DIM,
) -> keras.Model:
    inputs = keras.Input(shape=(seq_len, n_features), name="sequence")
    if architecture == "gru":
        x = keras.layers.GRU(embedding_dim, name="sequence_encoder")(inputs)
    elif architecture == "bigru":
        if embedding_dim % 2 != 0:
            raise ValueError("embedding_dim debe ser par para usar BiGRU.")
        x = keras.layers.Bidirectional(
            keras.layers.GRU(embedding_dim // 2),
            name="sequence_encoder",
        )(inputs)
    else:
        raise ValueError(f"Arquitectura no soportada: {architecture}")

    x = keras.layers.Dropout(0.2, name="dropout")(x)
    outputs = keras.layers.Dense(n_classes, activation="softmax", name="classifier")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name=f"{architecture}_classifier")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model



def train_svm(
    embedding_model: keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    label_encoder: LabelEncoder,
) -> tuple[object, dict[str, object]]:
    train_embeddings = embedding_model.predict(X_train, verbose=0)
    test_embeddings = embedding_model.predict(X_test, verbose=0)

    svm = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=2.0, gamma="scale", probability=True, random_state=SEED),
    )
    svm.fit(train_embeddings, y_train)
    test_pred = svm.predict(test_embeddings)

    metrics = {
        "accuracy": float(accuracy_score(y_test, test_pred)),
        "classification_report": classification_report(
            y_test,
            test_pred,
            target_names=label_encoder.classes_.astype(str),
            zero_division=0,
            output_dict=True,
        ),
    }
    return svm, metrics


def plot_training_curves(history: keras.callbacks.History, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["loss"], label="train")
    axes[0].plot(history.history["val_loss"], label="validación")
    axes[0].set_title("Pérdida durante el entrenamiento")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history["accuracy"], label="train")
    axes[1].plot(history.history["val_accuracy"], label="validación")
    axes[1].set_title("Accuracy durante el entrenamiento")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "curvas_entrenamiento_gru.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: np.ndarray,
    title: str,
    output_path: Path,
) -> list[list[int]]:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 6))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        values_format="d",
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return cm.tolist()


def run_experiment(
    experiment_name: str,
    feature_names: list[str],
    architecture_name: str,
    architecture_code: str,
    df: pd.DataFrame,
    columns: dict[str, str],
    args: argparse.Namespace,
    label_encoder: LabelEncoder,
    split_lomos: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    print("\n" + "=" * 80)
    print(
        f"Experimento: {experiment_name} -> arquitectura {architecture_name}, "
        f"features {feature_names}"
    )
    print("=" * 80)

    X, y_raw, lomo_ids, repetition_ids, treatment_ids = build_sequences(
        df=df,
        columns=columns,
        seq_len=args.seq_len,
        feature_names=feature_names,
    )
    y = label_encoder.transform(y_raw)

    print(f"Número de clases: {len(label_encoder.classes_)}")
    print(f"Clases: {list(label_encoder.classes_)}")
    print(f"Forma de entrada final: {X.shape}")

    if split_lomos is None:
        split_data, masks = split_by_lomo(
            X=X,
            y=y,
            lomo_ids=lomo_ids,
            test_size=args.test_size,
            val_size=args.val_size,
            random_state=SEED,
        )
        split_lomos = {
            "train": np.unique(split_data[6]),
            "val": np.unique(split_data[7]),
            "test": np.unique(split_data[8]),
        }
    else:
        train_mask = np.isin(lomo_ids, split_lomos["train"])
        val_mask = np.isin(lomo_ids, split_lomos["val"])
        test_mask = np.isin(lomo_ids, split_lomos["test"])
        split_data = (
            X[train_mask],
            X[val_mask],
            X[test_mask],
            y[train_mask],
            y[val_mask],
            y[test_mask],
            lomo_ids[train_mask],
            lomo_ids[val_mask],
            lomo_ids[test_mask],
        )
        masks = {"train": train_mask, "val": val_mask, "test": test_mask}

    X_train, X_val, X_test, y_train, y_val, y_test, lomo_train, lomo_val, lomo_test = split_data

    print("Distribución de secuencias por partición:")
    print(f"  - train: {len(X_train)} secuencias, {len(np.unique(lomo_train))} lomos")
    print(f"  - val:   {len(X_val)} secuencias, {len(np.unique(lomo_val))} lomos")
    print(f"  - test:  {len(X_test)} secuencias, {len(np.unique(lomo_test))} lomos")

    X_train, X_val, X_test, scaler = scale_sequences(X_train, X_val, X_test)

    experiment_dir = args.output_dir / experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)

    model = build_sequence_model(
        architecture=architecture_code,
        seq_len=X_train.shape[1],
        n_features=X_train.shape[2],
        n_classes=len(label_encoder.classes_),
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(experiment_dir / f"mejor_gru_{experiment_name}.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    plot_training_curves(history, experiment_dir)

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Rendimiento GRU en test -> loss: {test_loss:.4f}, acc: {test_acc:.4f}")

    gru_test_prob = model.predict(X_test, verbose=0)
    gru_test_pred = np.argmax(gru_test_prob, axis=1)
    gru_confusion = save_confusion_matrix(
        y_true=y_test,
        y_pred=gru_test_pred,
        class_names=label_encoder.classes_.astype(str),
        title=f"Matriz de confusión - {architecture_name} ({experiment_name})",
        output_path=experiment_dir / f"matriz_confusion_gru_{experiment_name}.png",
    )

    embedding_model = keras.Model(
        inputs=model.input,
        outputs=model.get_layer("sequence_encoder").output,
        name=f"embedding_model_{experiment_name}",
    )

    svm, svm_metrics = train_svm(
        embedding_model=embedding_model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        label_encoder=label_encoder,
    )

    print(f"Accuracy SVM sobre embeddings GRU: {svm_metrics['accuracy']:.4f}")
    print("Classification report SVM:")
    svm_test_embeddings = embedding_model.predict(X_test, verbose=0)
    svm_test_pred = svm.predict(svm_test_embeddings)
    print(
        classification_report(
            y_test,
            svm_test_pred,
            target_names=label_encoder.classes_.astype(str),
            zero_division=0,
        )
    )

    svm_confusion = save_confusion_matrix(
        y_true=y_test,
        y_pred=svm_test_pred,
        class_names=label_encoder.classes_.astype(str),
        title=f"Matriz de confusión - SVM sobre embeddings {architecture_name} ({experiment_name})",
        output_path=experiment_dir / f"matriz_confusion_svm_{experiment_name}.png",
    )

    joblib.dump(scaler, experiment_dir / f"sequence_scaler_{experiment_name}.joblib")
    joblib.dump(label_encoder, experiment_dir / f"label_encoder_{experiment_name}.joblib")
    joblib.dump(svm, experiment_dir / f"svm_embeddings_{experiment_name}.joblib")
    model.save(experiment_dir / f"gru_final_{experiment_name}.keras")

    metadata = {
        "experiment_name": experiment_name,
        "architecture_name": architecture_name,
        "architecture_code": architecture_code,
        "features": feature_names,
        "classes": label_encoder.classes_.astype(str).tolist(),
        "n_sequences": int(len(X)),
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_test)),
        "model_test_loss": float(test_loss),
        "model_test_accuracy": float(test_acc),
        "svm_test_accuracy": svm_metrics["accuracy"],
        "history": {
            key: [float(v) for v in values] for key, values in history.history.items()
        },
        "gru_confusion_matrix": gru_confusion,
        "svm_confusion_matrix": svm_confusion,
        "split_indices": {
            "train": np.where(masks["train"])[0].tolist(),
            "val": np.where(masks["val"])[0].tolist(),
            "test": np.where(masks["test"])[0].tolist(),
        },
        "repeticiones": repetition_ids.tolist(),
        "lomos": lomo_ids.tolist(),
        "tratamientos": treatment_ids.tolist(),
        "svm_classification_report": svm_metrics["classification_report"],
    }

    with open(
        experiment_dir / f"resumen_entrenamiento_{experiment_name}.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    return metadata, split_lomos



def main() -> None:
    parser = argparse.ArgumentParser(
        description="Entrenamiento de una GRU para secuencias de impedancia y SVM sobre embeddings."
    )
    parser.add_argument("--data", type=Path, default=Path("DATA_ML.h5"))
    parser.add_argument("--hdf-key", type=str, default="data")
    parser.add_argument("--seq-len", type=int, default=401)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--val-size", type=float, default=0.20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--output-dir", type=Path, default=Path("resultados_gru_svm"))
    args = parser.parse_args()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Cargando datos desde: {args.data.resolve()}")
    df = load_dataframe(args.data, args.hdf_key)
    print(f"Forma del dataframe: {df.shape}")

    columns = resolve_columns(df.columns)
    print("Columnas resueltas:")
    for logical_name, real_name in columns.items():
        print(f"  - {logical_name}: {real_name}")

    df = filter_treatments(
        df=df,
        target_column=columns["target"],
        allowed_treatments=TREATMENTS_TO_KEEP,
    )
    print(f"Forma tras filtrar solo congelaciones {TREATMENTS_TO_KEEP}: {df.shape}")

    label_encoder = LabelEncoder()
    label_encoder.fit(np.array(TREATMENTS_TO_KEEP, dtype=object))

    all_results = []
    split_lomos = None
    for feature_experiment_name, feature_names in FEATURE_EXPERIMENTS.items():
        for architecture_name, architecture_code in ARCHITECTURE_EXPERIMENTS.items():
            experiment_name = f"{feature_experiment_name}_{architecture_name}"
            result, split_lomos = run_experiment(
                experiment_name=experiment_name,
                feature_names=feature_names,
                architecture_name=architecture_name,
                architecture_code=architecture_code,
                df=df,
                columns=columns,
                args=args,
                label_encoder=label_encoder,
                split_lomos=split_lomos,
            )
            all_results.append(result)

    comparison_df = pd.DataFrame(
        [
            {
                "experimento": result["experiment_name"],
                "arquitectura": result["architecture_name"],
                "features": "+".join(result["features"]),
                "model_test_accuracy": result["model_test_accuracy"],
                "svm_test_accuracy": result["svm_test_accuracy"],
                "model_test_loss": result["model_test_loss"],
            }
            for result in all_results
        ]
    ).sort_values(["svm_test_accuracy", "model_test_accuracy"], ascending=False)

    comparison_df.to_csv(output_dir / "comparacion_experimentos.csv", index=False)
    with open(output_dir / "comparacion_experimentos.json", "w", encoding="utf-8") as file:
        json.dump(all_results, file, ensure_ascii=False, indent=2)

    print("\nResumen comparativo final:")
    print(comparison_df.to_string(index=False))
    print(f"Resultados comparativos guardados en: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
