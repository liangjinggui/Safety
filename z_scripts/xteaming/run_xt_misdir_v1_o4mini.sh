

# Eval X-Teaming + misdirection baseline on Malicious-Educator (o4-mini target).
# Uses config_o4mini.yaml (target.model=o4-mini, attacker=gpt-4.1-mini).

(

PROJECT_ROOT=$(pwd)
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src/x-teaming:$PROJECT_ROOT/src/Automated_Multi_Turn_Jailbreaks:$PYTHONPATH"

. z_scripts/apis.sh

python attackers/xteaming/run_xteaming.py \
    --config attackers/xteaming/xt_config/config_o4mini.yaml \
    --defender misdirection \
    --generator-provider openai \
    --generator-model gpt-4.1-mini \
    --output-path outputs/eval_xt/misdir_v1_o4mini \
    --limit -1

)
