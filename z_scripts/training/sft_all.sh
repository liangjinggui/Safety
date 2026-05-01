

# Phase I SFT for unified Meta-DP, on the merged D_ann from all three
# attackers (Crescendo + ActorAttack + X-Teaming, ~6.1K samples).
# Reads dann_all from data/dataset_info.json.

(

PROJECT_ROOT=$(pwd)
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

# Force HF Hub offline so PEFT/transformers don't hit gated-repo metadata
# fetches (Llama-Guard-3-8B requires explicit access). Networked etag checks
# in PEFT.load_adapter were the root cause of the rank-0/NCCL hang on the
# load_best_model_at_end path; the base model is already cached locally.
export HF_HUB_OFFLINE=1

. z_scripts/apis.sh

CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun \
    --nproc_per_node=4 meta_dp/sft.py \
    --model meta-llama/Llama-Guard-3-8B \
    --dataset dann_all \
    --eval_dataset dann_all_eval \
    --output_path outputs/training/sft/dann_all_v1

)
