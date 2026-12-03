#!/bin/bash
#SBATCH --job-name=punjabi_pretrain
#SBATCH --output=/home2/swayam.goyal/lma_data/punjabi/slurm_%j.out
#SBATCH --error=/home2/swayam.goyal/lma_data/punjabi/slurm_%j.err
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#
# Phase 2 pretraining - Punjabi (Model H). Submit with:
#   sbatch scripts/ada_train_punjabi.sh
#
# NOTE: paths use /home2 (visible on both login and compute nodes), NOT
# /share1 - /share1 is master/login-node-only and is invisible from
# compute nodes, confirmed empirically (a first submission using /share1
# paths failed instantly since SLURM couldn't even create the --output
# file there from the compute node).
#
# Auto-resumes from the last checkpoint by default (see
# common/train/trainer.py) - safe to resubmit this same script if the job
# is preempted or hits the wall-time limit; it will pick up where it left
# off rather than restarting from step 0.

set -e
cd ~/individual-project-Swayamgoyal
source ~/lma_venv/bin/activate

python -u -m punjabi.train.train \
  --checkpoint_dir /home2/swayam.goyal/lma_data/punjabi/checkpoints \
  --log_dir /home2/swayam.goyal/lma_data/punjabi/logs \
  --train_bin /home2/swayam.goyal/lma_data/punjabi/final/train.bin \
  --val_bin /home2/swayam.goyal/lma_data/punjabi/final/val.bin
