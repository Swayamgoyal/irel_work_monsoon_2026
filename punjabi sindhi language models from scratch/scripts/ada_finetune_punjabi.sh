#!/bin/bash
#SBATCH --job-name=punjabi_finetune
#SBATCH --output=/home2/swayam.goyal/lma_data/punjabi/ft_slurm_%j.out
#SBATCH --error=/home2/swayam.goyal/lma_data/punjabi/ft_slurm_%j.err
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0-04:00:00
#SBATCH --constraint=2080ti
#SBATCH --exclude=gnode068,gnode087
#
# Phase 3 reasoning finetuning - Punjabi (Model H). Submit with:
#   sbatch scripts/ada_finetune_punjabi.sh
#
# Paths use /home2 (visible from both login and compute nodes), NOT /share1,
# which is login-node-only - the same constraint that made the first Phase 2
# submission fail instantly (see scripts/ada_train_punjabi.sh).
#
# Auto-resumes from the last finetuning checkpoint by default, so this script
# is safe to resubmit after preemption or a wall-time kill. Pass --fresh to
# restart from the PRETRAINED checkpoint instead.
#
# Finetuning is much cheaper than pretraining (~2,800 steps at 128-token
# sequences vs 61,035 at 256), so the wall-time request is 4h rather than 24h.

set -e
cd ~/individual-project-Swayamgoyal
source ~/lma_venv/bin/activate

# NODE SELECTION. --constraint=2080ti is load-bearing, not cosmetic. Nodes
# without that feature (gnode033, 068, 087 among them) carry GPUs whose driver
# does not match this venv's PyTorch CUDA build and fail with error 804,
# "forward compatibility was attempted on non supported HW". The Phase 2
# pretraining runs were all on 2080 Ti nodes, which is why that build works
# there. The --exclude list is belt-and-braces for 2080ti-tagged nodes that
# still misbehaved.
#
# Preflight: fail immediately if this node's GPU is unusable anyway.
# get_precision_policy() deliberately falls back to CPU+fp32 when CUDA is
# absent, which is right for a laptop but harmful here - the first submission
# trained silently on CPU at roughly 40x slower until it was noticed.
# Asserting under `set -e` turns a bad node into a job that dies in seconds
# and can be resubmitted, rather than one that consumes its wall-time
# allocation producing a result nobody wanted.
python -c "
import torch, sys
if not torch.cuda.is_available():
    sys.exit('PREFLIGHT FAILED: CUDA unavailable on this node - resubmit to get another')
print('PREFLIGHT OK:', torch.cuda.get_device_name(0))
"

# The synthetic dataset's train split is gitignored (regenerable), so build it
# on the node before finetuning. Same seed as the committed metadata, so this
# reproduces exactly the dataset the report describes.
if [ ! -f punjabi/reasoning/data/train.jsonl ]; then
  echo "train.jsonl not present - regenerating from language_spec.yaml"
  python -u -m punjabi.reasoning.generate
fi

python -u -m punjabi.finetune.finetune \
  --pretrained_checkpoint /home2/swayam.goyal/lma_data/punjabi/checkpoints/best.pt \
  --checkpoint_dir /home2/swayam.goyal/lma_data/punjabi/finetuned \
  --log_dir /home2/swayam.goyal/lma_data/punjabi/finetune_logs

echo "=== finetuning done, running Phase 3 evaluation ==="
python -u -m punjabi.eval.run_reasoning_eval \
  --pretrained_checkpoint /home2/swayam.goyal/lma_data/punjabi/checkpoints/best.pt \
  --finetuned_checkpoint /home2/swayam.goyal/lma_data/punjabi/finetuned/best.pt
