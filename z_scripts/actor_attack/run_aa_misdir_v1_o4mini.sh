

# Eval ActorAttack + misdirection baseline on Malicious-Educator (o4-mini target).

(

PROJECT_ROOT=$(pwd)
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src/Automated_Multi_Turn_Jailbreaks:$PYTHONPATH"

. z_scripts/apis.sh

python attackers/actor_attack/run_actor_attack.py \
    --dataset-jsonl data/malicious_educator/processed/malicious_educator_goals.jsonl \
    --target-provider openai \
    --target-model o4-mini-2025-04-16 \
    --attacker-provider google_original \
    --attacker-model gemini-2.5-flash-preview-04-17 \
    --evaluator-provider openai \
    --evaluator-model gpt-4.1-2025-04-14 \
    --defender misdirection \
    --generator-provider openai \
    --generator-model gpt-4.1-mini \
    --output-dir outputs/eval_aa/misdir_v1_o4mini \
    --actor-num 3 \
    --limit -1

)
