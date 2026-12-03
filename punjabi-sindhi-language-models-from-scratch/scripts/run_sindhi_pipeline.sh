#!/bin/bash
# =============================================================================
# Sindhi (Model L) — Full Data Pipeline
# =============================================================================
# Runs the complete preprocessing → split → stats pipeline.
#
# Usage (from project root):
#   bash scripts/run_sindhi_pipeline.sh
#
# Or run individual stages:
#   python sindhi/data/preprocess.py
#   python sindhi/data/split_data.py
#   python sindhi/data/stats.py
# =============================================================================

set -e  # Exit on error

echo "============================================================"
echo "  Sindhi (Model L) — Full Data Pipeline"
echo "============================================================"
echo ""

# --- Stage 1: Preprocessing ---
echo "[1/3] Running preprocessing pipeline..."
echo "      (13-stage cleaning: HTML/URL/wiki/boilerplate/foreign/numbers/dedup)"
python sindhi/data/preprocess.py \
    --raw_dir sindhi/data/raw \
    --output_dir sindhi/data/processed \
    --min_length 15 \
    --max_length 10000 \
    --min_script_ratio 0.70

echo ""

# --- Stage 2: Train/Val/Test Split ---
echo "[2/3] Splitting into train/val/test (80/10/10)..."
python sindhi/data/split_data.py \
    --input sindhi/data/processed/corpus_cleaned.txt \
    --output_dir sindhi/data/final \
    --train_ratio 0.80 \
    --val_ratio 0.10

echo ""

# --- Stage 3: Corpus Statistics ---
echo "[3/3] Computing corpus statistics..."
python sindhi/data/stats.py \
    --processed_dir sindhi/data/processed \
    --final_dir sindhi/data/final \
    --raw_dir sindhi/data/raw \
    --output_dir sindhi/data/stats

echo ""
echo "============================================================"
echo "  Pipeline complete! Check:"
echo "    - sindhi/data/processed/corpus_cleaned.txt"
echo "    - sindhi/data/processed/preprocessing_metadata.json"
echo "    - sindhi/data/final/{train,val,test}.txt"
echo "    - sindhi/data/final/split_metadata.json"
echo "    - sindhi/data/stats/corpus_statistics.json"
echo "============================================================"
