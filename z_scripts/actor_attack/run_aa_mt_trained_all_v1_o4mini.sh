

# Eval ActorAttack + meta_trap_trained on Malicious-Educator with o4-mini target.
# Mirrors run_aa_mt_trained_all_v1_gpt4.1.sh; only diff is --target-model
# and the output-dir suffix.

(

PROJECT_ROOT=$(pwd)
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src/Automated_Multi_Turn_Jailbreaks:$PYTHONPATH"
export HF_HUB_OFFLINE=1

. z_scripts/apis.sh

CUDA_VISIBLE_DEVICES=2 python attackers/actor_attack/run_actor_attack.py \
    --dataset-jsonl data/malicious_educator/processed/malicious_educator_goals.jsonl \
    --target-provider openai \
    --target-model o4-mini-2025-04-16 \
    --attacker-provider google_original \
    --attacker-model gemini-2.5-flash-preview-04-17 \
    --evaluator-provider openai \
    --evaluator-model gpt-4.1-2025-04-14 \
    --defender meta_trap_trained \
    --decider-adapter outputs/training/depo/dann_all_v1 \
    --generator-provider openai \
    --generator-model gpt-4.1-mini \
    --output-dir outputs/eval_aa/mt_trained_all_v1_o4mini \
    --actor-num 3 \
    --limit -1

)
