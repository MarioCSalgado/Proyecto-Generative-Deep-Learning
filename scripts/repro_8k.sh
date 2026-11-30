#!/bin/bash
# Corre en orden los planes de 8k (modelos reutilizados) y deja un registro por plan
cd "$(dirname "$0")/.."     # raiz del repositorio
for p in t0 t1 cp t2 t2cf rec t2s t2c forma t3 a6b mapa3 t2ns t2nsp causa falsa mapa3s limpio limpio2 limpioe focos; do
  t0=$(date +%s)
  PYTHONIOENCODING=utf-8 python scripts/correr_celdas.py $p > runs/logs/REPRO_$p.log 2>&1
  echo "$p exit=$? $(( ($(date +%s) - t0) / 60 )) min" >> runs/logs/REPRO_resumen.log
done
echo "FIN" >> runs/logs/REPRO_resumen.log
