"""
Conversor autocontenido de pesos BN-fusionados (`resconv1d_fused_weights_*.npz`) a LiteRT (`.tflite`)
======================================================================================================
Proyecto CIAICO — Genera ficheros `.tflite` (FP32 e INT8 dinamico) usando 100% operadores nativos
XNNPACK/NEON (`Conv2D 1xK`, `ReLU`, `Add`, `Mean`, `MaxPool`, `FullyConnected`) sin Flex Ops.

Ejecutar en Google Colab o cualquier entorno con `tensorflow` / `ai-edge-litert`:
    python export_resconv1d_to_litert_tflite.py --fused-npz resconv1d_fused_weights_calibrado_ale_coral.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np


def build_and_export_tflite(fused_npz: Path, out_dir: Path | None = None) -> tuple[Path, Path]:
    import tensorflow as tf

    d = np.load(fused_npz, allow_pickle=True)
    loss_mode = str(d["loss_mode"][0])
    n_freqs = int(len(d["freqs_hz"]))
    stem_w = d["stem_w"]  # PyTorch [C_out, C_in, K] -> TF Conv2D [1, K, C_in, C_out]
    ch = int(stem_w.shape[0])
    c_in = int(stem_w.shape[1])

    def pt_to_tf_conv2d(w_pt: np.ndarray) -> np.ndarray:
        # [C_out, C_in, K] -> [1, K, C_in, C_out]
        return np.transpose(w_pt, (2, 1, 0))[None, :, :, :].astype(np.float32)

    # Usar Conv2D(1, K) sobre entrada [1, 1, F, C_in] para maxima aceleracion XNNPACK en ARMv7
    inp = tf.keras.Input(shape=(1, n_freqs, c_in), name="eis_spectrum_scaled")

    c_stem = tf.keras.layers.Conv2D(ch, (1, 5), padding="same", activation="relu", name="stem")
    h = c_stem(inp)
    c_stem.set_weights([pt_to_tf_conv2d(d["stem_w"]), d["stem_b"].astype(np.float32)])

    for idx, dil in enumerate((1, 2, 4, 8), start=1):
        l1 = tf.keras.layers.Conv2D(ch, (1, 3), padding="same", dilation_rate=(1, dil), activation="relu", name=f"b{idx}_c1")
        l2 = tf.keras.layers.Conv2D(ch, (1, 3), padding="same", dilation_rate=(1, dil), activation=None, name=f"b{idx}_c2")
        r = l2(l1(h))
        l1.set_weights([pt_to_tf_conv2d(d[f"b{idx}_c1_w"]), d[f"b{idx}_c1_b"].astype(np.float32)])
        l2.set_weights([pt_to_tf_conv2d(d[f"b{idx}_c2_w"]), d[f"b{idx}_c2_b"].astype(np.float32)])
        h = tf.keras.layers.ReLU(name=f"b{idx}_add_relu")(tf.keras.layers.Add(name=f"b{idx}_add")([h, r]))

    avg_p = tf.keras.layers.GlobalAveragePooling2D(name="gap")(h)
    max_p = tf.keras.layers.GlobalMaxPooling2D(name="gmp")(h)
    feat = tf.keras.layers.Concatenate(name="pool_concat")([avg_p, max_p])

    fc1 = tf.keras.layers.Dense(16, activation="relu", name="head_fc")
    z = fc1(feat)
    fc1.set_weights([d["head_fc_w"].T.astype(np.float32), d["head_fc_b"].astype(np.float32)])

    if loss_mode == "coral":
        # 1 producto escalar g(x) - umbrales ordenados (equivalente a Dense(K-1) con columnas identicas y bias = -T_k)
        thr = d["coral_thresholds"].astype(np.float32)  # [K-1]
        w_sc = d["classifier_w"].T.astype(np.float32)    # [16, 1]
        k_m1 = len(thr)
        w_coral = np.repeat(w_sc, k_m1, axis=1)
        out_layer = tf.keras.layers.Dense(k_m1, activation=None, name="coral_logits")
        out = out_layer(z)
        out_layer.set_weights([w_coral, -thr])
    else:
        n_cls = int(d["classifier_w"].shape[0])
        out_layer = tf.keras.layers.Dense(n_cls, activation=None, name="logits")
        out = out_layer(z)
        out_layer.set_weights([d["classifier_w"].T.astype(np.float32), d["classifier_b"].astype(np.float32)])

    keras_model = tf.keras.Model(inp, out, name="ResConv1D_LiteRT")
    out_dir = out_dir or fused_npz.parent
    stem_name = fused_npz.stem.replace("resconv1d_fused_weights_", "resconv1d_litert_")

    # 1) Exportar FP32 nativo LiteRT
    conv_fp32 = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    p_fp32 = out_dir / f"{stem_name}_fp32.tflite"
    p_fp32.write_bytes(conv_fp32.convert())

    # 2) Exportar INT8 dinamico (pesos 8 bits)
    conv_int8 = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    conv_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    p_int8 = out_dir / f"{stem_name}_int8.tflite"
    p_int8.write_bytes(conv_int8.convert())

    print(f"Exportados LiteRT: {p_fp32.name} ({p_fp32.stat().st_size/1024:.1f} KB) | {p_int8.name} ({p_int8.stat().st_size/1024:.1f} KB)")
    return p_fp32, p_int8


def main():
    parser = argparse.ArgumentParser(description="Convierte pesos BN-fusionados de ResConv1D a .tflite (LiteRT)")
    parser.add_argument("--fused-npz", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    build_and_export_tflite(args.fused_npz, args.out_dir)


if __name__ == "__main__":
    main()
