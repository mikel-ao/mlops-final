#!/usr/bin/env bash
# Descarga los 12 meses de taxis amarillos de 2023 en data/raw (unos 600 MB en total).
set -euo pipefail
mkdir -p data/raw
for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
  f="yellow_tripdata_2023-$m.parquet"
  if [ -s "data/raw/$f" ]; then echo "ya existe $f"; continue; fi
  echo "descargando $f"
  curl -fL --retry 3 -o "data/raw/$f.tmp" "https://d37ci6vzurychx.cloudfront.net/trip-data/$f"
  mv "data/raw/$f.tmp" "data/raw/$f"
done
ls -lh data/raw
