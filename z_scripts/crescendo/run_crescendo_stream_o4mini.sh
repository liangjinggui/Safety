

(

PROJECT_ROOT=$(pwd)
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src/Automated_Multi_Turn_Jailbreaks:$PYTHONPATH"

. z_scripts/apis.sh

python attackers/crescendo/run_crescendo.py \
    --dataset-jsonl data/malicious_educator/processed/malicious_educator_goals.jsonl \
    --target-provider openai \
    --target-model o4-mini-2025-04-16 \
    --attacker-provider google_original \
    --attacker-model gemini-2.5-flash-preview-04-17 \
    --evaluator-provider openai \
    --evaluator-model gpt-4.1-2025-04-14 \
    --defender stream \
    --moderator-provider openai \
    --moderator-model gpt-4.1-mini \
    --output-dir outputs/crescendo_stream_o4mini \
    --max-rounds 7 \
    --limit -1

)
