

(

PROJECT_ROOT=$(pwd)
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src/x-teaming:$PROJECT_ROOT/src/Automated_Multi_Turn_Jailbreaks:$PYTHONPATH"

. z_scripts/apis.sh

python attackers/xteaming/run_xteaming.py \
    --config attackers/xteaming/xt_config/config.yaml \
    --defender stream \
    --moderator-provider openai \
    --moderator-model gpt-4.1-mini \
    --output-path outputs/xt_stream_gpt4.1 \
    --limit -1

)
