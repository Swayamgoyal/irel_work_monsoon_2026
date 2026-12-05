#!/bin/bash
# =============================================================================
# BONUS ABLATION - run the FULL Phase 2 evaluation suite on the no-positional-
# embeddings model, writing to ablation-specific output paths.
# =============================================================================
# Deliberately invokes the *same three Phase 2 eval scripts* used for the
# standard model, with only --checkpoint and the output paths changed. No
# ablation-specific evaluation code exists, which is the point: any difference
# in the numbers comes from the model, not from a different measurement.
#
# Usage:
#   bash scripts/run_ablation_eval.sh [CHECKPOINT]
# Default checkpoint: punjabi/model/ablation_nopos/best.pt

set -e
CKPT="${1:-punjabi/model/ablation_nopos/best.pt}"

if [ ! -f "$CKPT" ]; then
  echo "Ablation checkpoint not found: $CKPT" >&2
  exit 1
fi

echo "=== [1/3] Intrinsic: perplexity / bits-per-byte ==="
python -m punjabi.eval.run_intrinsic_eval \
  --checkpoint "$CKPT" \
  --output punjabi/eval/results/ablation_nopos_intrinsic_metrics.json

echo "=== [2/3] Generation: BLEU-4 / chrF++ / ROUGE-L / diversity ==="
python -m punjabi.eval.run_generation_eval \
  --checkpoint "$CKPT" \
  --metrics_output punjabi/eval/results/ablation_nopos_generation_metrics.json \
  --samples_output punjabi/eval/results/ablation_nopos_generation_samples.json

echo "=== [3/3] Attention: heatmaps / entropy / mean distance ==="
python -m punjabi.eval.run_attention_eval \
  --checkpoint "$CKPT" \
  --figures_dir report/figures/punjabi/ablation_nopos \
  --output punjabi/eval/results/ablation_nopos_attention_summary.json

echo "=== Building the standard-vs-ablated comparison ==="
python -m punjabi.ablation.compare_ablation

echo "Done. Results in punjabi/eval/results/ablation_nopos_*.json"
