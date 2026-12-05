#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
for chapter in 01_data_collection 02_classical_neural_networks 03_convolutional_neural_networks 04_transformer; do
    (cd "$ROOT/$chapter" && PYTHONPATH=. python -m pytest -q)
done
PYTHONPATH="$ROOT" python -m pytest -q tests
