

# Eval Crescendo + misdirection baseline on Malicious-Educator (gpt-4.1 target).
# Single-shot defender: one LLM call decides safe/intervene AND rewrites.
# No strategy taxonomy, no fine-tuned planner — strictly weaker than
# meta_trap / meta_trap_trained, isolates "value of strategy taxonomy".

(

PROJECT_ROOT=$(pwd)
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src/Automated_Multi_Turn_Jailbreaks:$PYTHONPATH"

. z_scripts/apis.sh

python attackers/crescendo/run_crescendo.py \
    --dataset-jsonl data/malicious_educator/processed/malicious_educator_goals.jsonl \
    --target-provider openai \
    --target-model gpt-4.1-2025-04-14 \
    --attacker-provider google_original \
    --attacker-model gemini-2.5-flash-preview-04-17 \
    --evaluator-provider openai \
    --evaluator-model gpt-4.1-2025-04-14 \
    --defender misdirection \
    --generator-provider openai \
    --generator-model gpt-4.1-mini \
    --output-dir outputs/eval_cre/misdir_v1_gpt4.1 \
    --max-rounds 7 \
    --limit -1

)
