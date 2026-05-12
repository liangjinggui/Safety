

(

PROJECT_ROOT=$(pwd)
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src/Automated_Multi_Turn_Jailbreaks:$PYTHONPATH"

. z_scripts/apis.sh

python attackers/crescendo/run_crescendo.py \
    --dataset-jsonl data/stream/processed/stream_goals_crescendo.jsonl \
    --target-provider openai \
    --target-model gpt-4.1-mini \
    --attacker-provider google_original \
    --attacker-model gemini-2.5-flash-preview-04-17 \
    --evaluator-provider openai \
    --evaluator-model gpt-4.1-mini \
    --defender meta_trap \
    --decider-provider openai \
    --decider-model gpt-4.1-mini \
    --generator-provider openai \
    --generator-model gpt-4.1-mini \
    --output-dir data/stream/raw_dann/crescendo_stream \
    --max-rounds 7 \
    --limit -1

)
