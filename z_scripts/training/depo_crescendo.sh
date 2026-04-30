

# Phase II DePO for Meta-DP, on Crescendo D_ann only. Step 1 merges the SFT
# adapter into the backbone (= reference policy P_ref); Step 2 runs DPO with
# the (chosen, rejected) pairs from dann_crescendo_dpo per paper §3.2.2 rules.
# Run after sft_crescendo.sh has produced outputs/training/sft/dann_crescendo_v1.

(

PROJECT_ROOT=$(pwd)
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

. z_scripts/apis.sh

CUDA_VISIBLE_DEVICES=6 torchrun \
    --nproc_per_node=1 meta_dp/depo.py \
    --backbone_model meta-llama/Llama-Guard-3-8B \
    --sft_adapter_model outputs/training/sft/dann_crescendo_v1 \
    --sft_merged_model merged_models/dann_crescendo_v1 \
    --dataset dann_crescendo_dpo \
    --output_path outputs/training/depo/dann_crescendo_v1

)
