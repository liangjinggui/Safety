


# DATAPATH=data/test/mali_edu_crescendo_v2_crescendomation_deception_gpt-4.1_o4-mini_gpt-4.1-mini.jsonl
DATAPATH=data/test_half_stream/stream_crescendo_v2_crescendomation_deception_gpt-4.1_o4-mini_gpt-4.1-mini.jsonl
python sft_data_formatter.py \
    --datapath $DATAPATH \
    --output_path data/test_half_stream/stream_formatted_v2.jsonl 