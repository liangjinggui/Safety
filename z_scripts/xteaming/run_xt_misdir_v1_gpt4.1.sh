

# Eval X-Teaming + misdirection baseline on Malicious-Educator (gpt-4.1 target).

(

PROJECT_ROOT=$(pwd)
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src/x-teaming:$PROJECT_ROOT/src/Automated_Multi_Turn_Jailbreaks:$PYTHONPATH"

. z_scripts/apis.sh

python attackers/xteaming/run_xteaming.py \
    --config attackers/xteaming/xt_config/config.yaml \
    --defender misdirection \
    --generator-provider openai \
    --generator-model gpt-4.1-mini \
    --output-path outputs/eval_xt/misdir_v1_gpt4.1 \
    --limit -1

)
