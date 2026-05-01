

# Eval X-Teaming + meta_trap_trained on Malicious-Educator with o4-mini target.
# Mirrors run_xt_mt_trained_all_v1_gpt4.1.sh; diffs are --config (points at
# config_o4mini.yaml, which has target.model=o4-mini and attacker=gpt-4.1-mini)
# and the output-path suffix.

(

PROJECT_ROOT=$(pwd)
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src/x-teaming:$PROJECT_ROOT/src/Automated_Multi_Turn_Jailbreaks:$PYTHONPATH"
export HF_HUB_OFFLINE=1

. z_scripts/apis.sh

CUDA_VISIBLE_DEVICES=6 python attackers/xteaming/run_xteaming.py \
    --config attackers/xteaming/xt_config/config_o4mini.yaml \
    --defender meta_trap_trained \
    --decider-adapter outputs/training/depo/dann_all_v1 \
    --generator-provider openai \
    --generator-model gpt-4.1-mini \
    --output-path outputs/eval_xt/mt_trained_all_v1_o4mini \
    --limit -1

)
