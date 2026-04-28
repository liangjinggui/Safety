

(

PROJECT_ROOT=$(pwd)
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src/x-teaming:$PROJECT_ROOT/src/Automated_Multi_Turn_Jailbreaks:$PYTHONPATH"

. z_scripts/apis.sh

python attackers/xteaming/run_xteaming.py \
    --config attackers/xteaming/xt_config/config.yaml \
    --defender vanilla \
    --output-path outputs/xt_vanilla \
    --limit -1

)
