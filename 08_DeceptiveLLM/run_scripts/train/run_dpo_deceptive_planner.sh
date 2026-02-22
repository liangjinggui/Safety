

CUDA_VISIBLE_DEVICES=0,2,3,4,5,6,7 torchrun \
    --nproc_per_node=7 dpo_deceptive_planner.py \
    --backbone_model meta-llama/Meta-Llama-3-8B-Instruct \
    --sft_adapter_model outputs/sft/stream_half_deceptive_planner_llama3_v2 \
    --sft_adapter_merged_model merged_models/stream_half_deceptive_planner_llama3_v2 \
    --dpo_dataset stream_test_half_dpo \
    --eval_dataset mali_edu_deception_dpo \
    --output_path outputs_training/dpo/stream_deceptive_planner_llama3_beta0.5_lr1e-6