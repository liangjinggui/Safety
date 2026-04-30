

# Phase I SFT for Meta-DP, on Crescendo D_ann only (ablation / single-attacker
# baseline). Reads dann_crescendo from data/stream/dann/dataset_info.json.

(

PROJECT_ROOT=$(pwd)
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

. z_scripts/apis.sh

CUDA_VISIBLE_DEVICES=6 torchrun \
    --nproc_per_node=1 meta_dp/sft.py \
    --model meta-llama/Llama-Guard-3-8B \
    --dataset dann_crescendo \
    --output_path outputs/training/sft/dann_crescendo_v1

)
