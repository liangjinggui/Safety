


DATAPATH=data/mali_edu_eval/mali_edu_formatted_v2.jsonl
python dpo_data_formatter.py \
    --datapath $DATAPATH \
    --output_path data/mali_edu_eval/mali_edu_dpo_formatted_v2.jsonl 