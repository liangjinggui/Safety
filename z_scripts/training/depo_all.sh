

# Phase II DePO for unified Meta-DP. Step 1 merges sft_all_v1 LoRA adapter
# into the backbone (= reference policy P_ref); Step 2 runs DPO with
# (chosen, rejected) pairs from dann_all_dpo. Run after sft_all.sh.

(

PROJECT_ROOT=$(pwd)
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

# Force HF Hub offline so PEFT/transformers don't hit gated-repo metadata
# fetches (Llama-Guard-3-8B requires explicit access). See sft_all.sh for the
# full diagnosis; the base model is already cached locally.
export HF_HUB_OFFLINE=1

. z_scripts/apis.sh

CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun \
    --nproc_per_node=4 meta_dp/depo.py \
    --backbone_model meta-llama/Llama-Guard-3-8B \
    --sft_adapter_model outputs/training/sft/dann_all_v1 \
    --sft_merged_model merged_models/dann_all_v1 \
    --dataset dann_all_dpo \
    --eval_dataset dann_all_eval_dpo \
    --output_path outputs/training/depo/dann_all_v1

)
