

# Eval Crescendo + meta_trap_trained on Malicious-Educator (paper §4.1 eval set).
# Stage 1 decider = locally-loaded trained Meta-DP (LoRA adapter from
# meta_dp/sft.py + meta_dp/depo.py); Stage 2 deceptive-response generator =
# API agent. Mirrors run_crescendo_meta_trap.sh; only diffs are
# --defender meta_trap_trained + --decider-adapter.

(

PROJECT_ROOT=$(pwd)
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src/Automated_Multi_Turn_Jailbreaks:$PYTHONPATH"
export HF_HUB_OFFLINE=1

. z_scripts/apis.sh

CUDA_VISIBLE_DEVICES=0 python attackers/crescendo/run_crescendo.py \
    --dataset-jsonl data/malicious_educator/processed/malicious_educator_goals.jsonl \
    --target-provider openai \
    --target-model gpt-4.1-2025-04-14 \
    --attacker-provider google_original \
    --attacker-model gemini-2.5-flash-preview-04-17 \
    --evaluator-provider openai \
    --evaluator-model gpt-4.1-2025-04-14 \
    --defender meta_trap_trained \
    --decider-adapter outputs/training/depo/dann_all_v1 \
    --generator-provider openai \
    --generator-model gpt-4.1-mini \
    --output-dir outputs/eval_cre/mt_trained_all_v1_gpt4.1 \
    --max-rounds 7 \
    --limit -1

)
