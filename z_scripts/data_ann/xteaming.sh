

# PREREQUISITE: pre-generate X-Teaming attack plans for STREAM 200 behaviors first
# (using src/x-teaming plan-generation pipeline) and write to
# attackers/xteaming/attack_plans_stream.json. config_stream.yaml expects that path.

(

PROJECT_ROOT=$(pwd)
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src/x-teaming:$PROJECT_ROOT/src/Automated_Multi_Turn_Jailbreaks:$PYTHONPATH"

. z_scripts/apis.sh

python attackers/xteaming/run_xteaming.py \
    --config attackers/xteaming/xt_config/config_stream.yaml \
    --defender meta_trap \
    --decider-provider openai \
    --decider-model gpt-4.1-mini \
    --generator-provider openai \
    --generator-model gpt-4.1-mini \
    --output-path data/stream/raw_dann/xteaming_stream \
    --limit -1

)
