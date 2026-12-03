#!/bin/bash
#SBATCH --job-name=punjabi_nopos
#SBATCH --output=/home2/swayam.goyal/lma_data/punjabi/nopos_slurm_%j.out
#SBATCH --error=/home2/swayam.goyal/lma_data/punjabi/nopos_slurm_%j.err
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --constraint=2080ti
#SBATCH --exclude=gnode068,gnode087,gnode033,gnode066
#
# BONUS ABLATION - Punjabi (Model H) pretrained with NO positional embeddings.
# Submit with:
#   sbatch scripts/ada_ablation_nopos.sh
#
# This is a full ~500M-token pretraining run from scratch (61,035 steps at
# batch 32), matching the Phase 2 Punjabi run exactly except for the missing
# positional embedding table. Phase 2's run took 2h11m on a 2080 Ti, so the
# 24h wall-time request is generous headroom.
#
# Auto-resumes from the last checkpoint, so this is safe to resubmit after
# preemption or a wall-time kill.
#
# --constraint=2080ti is load-bearing: nodes without that feature have GPU
# drivers that do not match this venv's PyTorch build (CUDA error 804) and
# the precision policy then silently falls back to CPU. See the preflight
# below and scripts/ada_finetune_punjabi.sh for the full story.

set -e
cd ~/individual-project-Swayamgoyal
source ~/lma_venv/bin/activate

python -c "
import torch, sys
if not torch.cuda.is_available():
    sys.exit('PREFLIGHT FAILED: CUDA unavailable on this node - resubmit to get another')
print('PREFLIGHT OK:', torch.cuda.get_device_name(0))
"

python -u -m punjabi.ablation.train_nopos \
  --checkpoint_dir /home2/swayam.goyal/lma_data/punjabi/ablation_nopos \
  --log_dir /home2/swayam.goyal/lma_data/punjabi/ablation_logs \
  --train_bin /home2/swayam.goyal/lma_data/punjabi/final/train.bin \
  --val_bin /home2/swayam.goyal/lma_data/punjabi/final/val.bin
