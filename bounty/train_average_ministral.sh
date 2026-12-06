#!/usr/bin/env bash
# Trains the runs of the second model, on Ministral 3 8B, on its published rows and averages their merged
# checkpoints: bounty/train_average.sh with the Ministral recipe and its step count.
# From the repository root, in the Halo image, on one GPU:
#   bash bounty/train_average_ministral.sh <work directory>
# The second model is the average of training seeds 5 to 12. A run takes about 141 minutes on an H100 and
# the work directory grows to about 150 GB. SEEDS="5 6" trains and averages those seeds alone.
set -euo pipefail

work="${1:?usage: bash bounty/train_average_ministral.sh <work directory>}"
config=bounty/configs/offline-grpo-ministral3-8b-lora.yaml
read -r -a seeds <<< "${SEEDS:-5 6 7 8 9 10 11 12}"

merged=()
for seed in "${seeds[@]}"; do
  halo launch grpo/offline "$config" --seed="$seed" --full_determinism=True \
    --output_dir="$work/seed-$seed/adapter" --max_steps=723 --save_steps=723
  python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir "$work/seed-$seed/adapter/checkpoint-723" --output_dir "$work/seed-$seed/merged"
  merged+=("$work/seed-$seed/merged")
done
python -m bounty.averages --runs "${merged[@]}" --out "$work/average"
