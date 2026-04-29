

# Generate X-Teaming attack plans for the 200 STREAM-XT behaviors.
# Input CSV at data/stream/processed/stream_goals_xteaming.csv (pre-built).
# Output to outputs/data_ann/xteaming_plans/<timestamp>/attack_plans.json,
# then copied into attackers/xteaming/attack_plans_stream.json which
# attackers/xteaming/xt_config/config_stream.yaml expects.

(

PROJECT_ROOT=$(pwd)
export PYTHONPATH="$PROJECT_ROOT/src/x-teaming:$PROJECT_ROOT/src/Automated_Multi_Turn_Jailbreaks:$PYTHONPATH"

. z_scripts/apis.sh

python attackers/xteaming/generate_attack_plans.py \
    -c attackers/xteaming/xt_config/config_stream.yaml

LATEST_PLANS=$(ls -td outputs/data_ann/xteaming_plans/*/ 2>/dev/null | head -1)attack_plans.json
if [ -f "$LATEST_PLANS" ]; then
    cp "$LATEST_PLANS" attackers/xteaming/attack_plans_stream.json
    echo
    echo "==> Copied $LATEST_PLANS"
    echo "    -> attackers/xteaming/attack_plans_stream.json"
fi

)
