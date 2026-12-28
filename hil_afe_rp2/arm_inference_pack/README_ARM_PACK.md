# Pack de Inferencia ARM (A1) — Trío Final Proyecto CIAICO

Paquete C99 autocontenido (**0 dependencias externas**) listo para compilar y medir latencia real (ms) directamente sobre el **ARM Cortex-A9 @ 667 MHz** de la **Red Pitaya Gen 2** para las 3 arquitecturas de referencia:

1. **`ResConv1D-LiteRT` (`resconv1d_arm_infer.h`):** `FP32` con `BatchNorm` 100 % fusionado en `Conv1D`, `ReLU` puro, soporte Softmax y CORAL (`~29 KB`).
2. **`BiSweep-GRU Q8.8` (`bisweep_gru_q88_arm_infer.h`):** aritmética entera bit-exacta `int16_t` + LUT 512 (idéntica a la verificación RTL FPGA, `~3 KB`).
3. **`RBF-SVM Nyström` (`rbf_svm_arm_infer.h`):** rama ML clásica no neuronal con `M = 150` prototipos (`~60 KB` FP32).

## Cómo ejecutarlo cuando tengas la Red Pitaya Gen 2

```bash
scp -r hil_afe_rp2/arm_inference_pack root@rp-xxxxxx.local:/root/
ssh root@rp-xxxxxx.local "cd /root/arm_inference_pack && chmod +x run_bench_redpitaya.sh && ./run_bench_redpitaya.sh"
```

## Cómo generar los ficheros `.tflite` (LiteRT) desde los pesos BN-fusionados

Si además quieres probar `ResConv1D-LiteRT` bajo el *runtime* oficial de **LiteRT** (`FP32` e `INT8`), ejecuta en Google Colab (o cualquier entorno con TensorFlow/LiteRT):

```bash
python export_resconv1d_to_litert_tflite.py --fused-npz resconv1d_fused_weights_c012_calibrado_ale_robusta.npz
```
