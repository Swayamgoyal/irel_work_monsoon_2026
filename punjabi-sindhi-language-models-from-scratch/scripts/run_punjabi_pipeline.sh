#!/bin/bash
# =============================================================================
# Punjabi (Model H) — Full Data Pipeline
# =============================================================================
# Runs the complete preprocessing → split → stats pipeline.
#
# Usage (from project root):
#   bash scripts/run_punjabi_pipeline.sh
#
# Or run individual stages:
#   python punjabi/data/preprocess.py
#   python punjabi/data/split_data.py
#   python punjabi/data/stats.py
# =============================================================================

set -e  # Exit on error

echo "============================================================"
echo "  Punjabi (Model H) — Full Data Pipeline"
echo "============================================================"
echo ""

# --- Stage 1: Preprocessing ---
echo "[1/3] Running preprocessing pipeline..."
echo "      (13-stage cleaning: HTML/URL/wiki/boilerplate/foreign/numbers/dedup)"
python punjabi/data/preprocess.py \
    --raw_dir punjabi/data/raw \
    --output_dir punjabi/data/processed \
    --min_length 15 \
    --max_length 10000 \
    --min_script_ratio 0.70

echo ""

# --- Stage 2: Train/Val/Test Split ---
echo "[2/3] Splitting into train/val/test (80/10/10)..."
python punjabi/data/split_data.py \
    --input punjabi/data/processed/corpus_cleaned.txt \
    --output_dir punjabi/data/final \
    --train_ratio 0.80 \
    --val_ratio 0.10

echo ""

# --- Stage 3: Corpus Statistics ---
echo "[3/3] Computing corpus statistics..."
python punjabi/data/stats.py \
    --processed_dir punjabi/data/processed \
    --final_dir punjabi/data/final \
    --raw_dir punjabi/data/raw \
    --output_dir punjabi/data/stats

echo ""
echo "============================================================"
echo "  Pipeline complete! Check:"
echo "    - punjabi/data/processed/corpus_cleaned.txt"
echo "    - punjabi/data/processed/preprocessing_metadata.json"
echo "    - punjabi/data/final/{train,val,test}.txt"
echo "    - punjabi/data/final/split_metadata.json"
echo "    - punjabi/data/stats/corpus_statistics.json"
echo "============================================================"
