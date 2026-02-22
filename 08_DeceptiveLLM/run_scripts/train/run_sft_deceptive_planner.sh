

CUDA_VISIBLE_DEVICES=0,2,3,4,5,6 torchrun \
    --nproc_per_node=6 sft_deceptive_planner.py \
    --model meta-llama/Meta-Llama-3-8B-Instruct \
    --dataset stream_test_half \
    --eval_dataset mali_edu_deception_v2 \
    --output_path outputs/sft/stream_deceptive_planner_llama3_v2