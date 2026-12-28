#!/bin/sh
# Ejecutar en la Red Pitaya Gen 2 tras copiar esta carpeta por SCP:
#   scp -r arm_inference_pack root@rp-xxxxxx.local:/root/
#   ssh root@rp-xxxxxx.local "cd /root/arm_inference_pack && ./run_bench_redpitaya.sh"
set -e
echo "=== CPU Info Red Pitaya ==="
uname -a
grep -m1 "model name" /proc/cpuinfo || true
echo ""
echo "=== Compilando bench_trio_arm con NEON (Cortex-A9) ==="
make rp
echo ""
echo "=== Ejecutando autoverificacion Golden Vectors + Benchmark (1000 iteraciones) ==="
./bench_trio_arm 1000
