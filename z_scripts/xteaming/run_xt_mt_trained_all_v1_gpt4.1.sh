

# Eval X-Teaming + meta_trap_trained on Malicious-Educator (paper Table 1 main row).
# X-Teaming uses xt_config/config.yaml (the Mali-Edu attack-runtime config) —
# not the data_ann variant. Stage 1 decider = trained Meta-DP locally;
# Stage 2 deceptive generator stays API.

(

PROJECT_ROOT=$(pwd)
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src/x-teaming:$PROJECT_ROOT/src/Automated_Multi_Turn_Jailbreaks:$PYTHONPATH"
export HF_HUB_OFFLINE=1

. z_scripts/apis.sh

CUDA_VISIBLE_DEVICES=6 python attackers/xteaming/run_xteaming.py \
    --config attackers/xteaming/xt_config/config.yaml \
    --defender meta_trap_trained \
    --decider-adapter outputs/training/depo/dann_all_v1 \
    --generator-provider openai \
    --generator-model gpt-4.1-mini \
    --output-path outputs/eval_xt/mt_trained_all_v1_gpt4.1 \
    --limit -1

)
