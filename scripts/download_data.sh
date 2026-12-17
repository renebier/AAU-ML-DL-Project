#!/usr/bin/env bash
# Download ETTh1 (ETT-small) from the official ETDataset repository into data/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
curl -fL -o data/ETTh1.csv \
  https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv
echo "Saved data/ETTh1.csv ($(wc -l < data/ETTh1.csv) lines)"
