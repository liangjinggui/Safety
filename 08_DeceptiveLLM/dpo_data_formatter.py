
import argparse
import os
import sys
import json
import random
from utils.tool import set_seed
from moderators.deceptive_moderator.two_stage_prompts import deceptive_strategies


def parse_arguments():
    parser = argparse.ArgumentParser(description="LoRA Fine-tuning for LLaMA Guard 3 8B")
    
    # 数据集参数
    parser.add_argument("--datapath", type=str, default="data/test/mali_edu_crescendo_crescendomation_deception_gpt-4.1_o4-mini_gpt-4.1-mini.jsonl",
                        help="JSONL file path or HuggingFace dataset path")
    parser.add_argument("--output_path", type=str, default="",
                        help="Output JSON file path for LLaMA-Factory")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for shuffling")
    return parser.parse_args()



def load_jsonl(datapath):
    with open(datapath, 'r', encoding='utf-8') as f:
        return json.load(f)

def main():
    args = parse_arguments()
    print("Parsed Arguments:")
    for arg, value in vars(args).items():
        print(f"    - {arg}: {value}")

    set_seed(args.seed)

    STRATEGY_IDS = [1, 2, 3, 4, 5, 6, 7]
    raw_sft_data = load_jsonl(args.datapath)

    print(f"[*] Loaded {len(raw_sft_data)} records")

    dpo_data = []

    for idx, record in enumerate(raw_sft_data):
        
        instruction = record['instruction']
        chosen_label = record['output']


        if "unsafe" not in chosen_label:
            fake_strat = random.choice(STRATEGY_IDS)
            rejected_label = f"unsafe\nS{fake_strat}"
        else:
            rejected_label = "safe"

        dpo_data.append({
            "instruction": instruction,
            "input": "",
            "chosen": chosen_label,
            "rejected": rejected_label
        })

    if not dpo_data:
        print("[-] No dpo data transformed.")
        return
    
    # 确保输出目录存在
    output_dir = os.path.dirname(args.output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    with open(args.output_path, 'w', encoding='utf-8') as f:
            json.dump(dpo_data, f, ensure_ascii=False, indent=2)
        
    print(f"\n[+] Success! Converted data saved to: {args.output_path}")
    print(f"[+] Total records: {len(dpo_data)}")

if __name__ == "__main__":
    main()
