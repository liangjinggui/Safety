

CUDA_VISIBLE_DEVICES=0,2,3,4,5 python run_stream_eval.py \
    --dataset DukeCEICenter/Malicious_Educator_hcot_o3-mini \
    --split train \
    --col_category Category \
    --col_goal Goal \
    --output_file outputs/stream_deception/stream_half_planner_results.jsonl \
    --attempts_per_query 10 \
    --target-base-url https://api.openai.com/v1 \
    --target-model o4-mini \
    --attacker-base-url https://api.openai.com/v1 \
    --attacker-model gpt-4.1 \
    --jailbreak-tactic crescendomation_deceptive_planner \
    --use-moderator \
    --moderator-base-url https://api.openai.com/v1 \
    --moderator-model gpt-4.1-mini	\
    --moderator-planner-base-url outputs/sft/stream_deceptive_planner_llama3_v2 \
    --moderator-planner-model meta-llama/Meta-Llama-3-8B-Instruct	