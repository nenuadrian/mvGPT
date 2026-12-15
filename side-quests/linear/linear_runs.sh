#!/usr/bin/env bash
# Episode 37's small models on the Mac, one after another: 6 blocks of 384 channels on the web pages, windows of 1,024
# tokens, 16 a step, 3,000 steps each (49 million tokens). Attention, linear attention with each decay, a hybrid with
# attention in block 3, and episode 29's Hyena, all with the same seed and as many steps.
#   side-quests/linear/linear_runs.sh [kinds...]
set -euo pipefail
cd "$(dirname "$0")/../.."  # the repo's root, where train/pretrain.py is and logs/ goes
mkdir -p logs
kinds=("$@")
[ ${#kinds[@]} -eq 0 ] && kinds=(attention linear fixed token hybrid hyena)
for kind in "${kinds[@]}"; do
  case $kind in
    attention) flags=() ;;
    linear) flags=(--linear) ;;
    fixed) flags=(--linear --decay fixed) ;;
    token) flags=(--linear --decay token) ;;
    hybrid) flags=(--linear --decay token --attention-layers 3) ;;
    hyena) flags=(--hyena) ;;
    *) echo "unknown kind: $kind" >&2; exit 1 ;;
  esac
  python train/pretrain.py --steps 3000 --web --rope --block 1024 --batch 16 "${flags[@]}" --name race-$kind \
    > logs/race-$kind.log 2>&1
done
