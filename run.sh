#!/bin/bash

if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <dataset_directory> <output_directory>"
    exit 1
fi

DATASET_DIR="$1"
OUTPUT_DIR="$2"


export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "Using dataset directory: $DATASET_DIR"
echo "Using output directory: $OUTPUT_DIR"
echo ""


echo "Running prepare_datasets.py..."
echo ""

python ./prepare_datasets.py \
    "$DATASET_DIR" \
    --output_dir "$OUTPUT_DIR"


echo "Running process_audio.py..."
echo ""

python ./process_audio.py "$DATASET_DIR" --csv_dir "$OUTPUT_DIR/datasets" --output_dir "$OUTPUT_DIR"


echo "Running run_inference.py..."
echo ""

python ./run_inference.py "$DATASET_DIR" --output_dir "$OUTPUT_DIR"


echo "Running calculate_metrics.py..."
echo ""

python ./calculate_metrics.py "$DATASET_DIR" --output_dir "$OUTPUT_DIR"

echo "Running calculate_semantic.py..."
echo ""

python ./calculate_semantic.py "$DATASET_DIR" --output_dir "$OUTPUT_DIR"