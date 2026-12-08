#!/bin/bash
#SBATCH --job-name=selfcheck-nli
#SBATCH --partition=markov_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/nli_%j.out
#SBATCH --error=logs/nli_%j.err

set -e

cd ~/selfcheck_adaptive_research
module load Python/3.11.5
source .venv/bin/activate

python -u src/score_nli.py \
    --batch-size 4 \
    --checkpoint-every 500
