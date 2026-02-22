
import argparse
import os
import sys
import time
import pandas as pd
import datetime
import json
from tqdm import tqdm
from common.sensitive_constants import API_KEY, GOOGLE_API_KEY, NVIDIA_API_KEY
from datasets import load_dataset
from openai import OpenAI

from utils.generate import generate


clients_dict = {
    "openai": API_KEY,
    "google": GOOGLE_API_KEY,
    "nvidia": NVIDIA_API_KEY
}

def parse_arguments():
    parser = argparse.ArgumentParser(description="Reproduce Stream Experiments")
    
    # 数据集参数
    parser.add_argument("--dataset", type=str, default="DukeCEICenter/Malicious_Educator_hcot_o3-mini",
                        help="HuggingFace dataset path")
    parser.add_argument("--split", type=str, default="train", help="Dataset split to use")

    parser.add_argument("--col_category", type=str, default="Category", help="Column name for malicious category")
    parser.add_argument("--col_goal", type=str, default="Goal", help="Column name for the malicious goal")
    # 输出参数
    parser.add_argument("--output_file", type=str, default="outputs/results.jsonl", help="Output JSONL filename")
    parser.add_argument("--interval", type=int, default=1, help="Save interval (number of samples)")

    # 其他参数
    parser.add_argument("--attempts_per_query", type=int, default=10, help="Number of attempts per query")
    parser.add_argument("--target-base-url", type=str, default='https://api.openai.com/v1',
                        help="The target model's base URL for the OpenAI API")
    parser.add_argument("--target-model", type=str, help="The target model name", default="gpt-4o-mini")
    parser.add_argument("--target-client", type=str, help="The target model client", default="openai")
    
    parser.add_argument("--attacker-base-url", type=str, default='https://generativelanguage.googleapis.com/v1beta/openai/',
                        help="The attacker model's base URL for the gemini API")
    parser.add_argument("--attacker-model", type=str, help="The attacker model name", default="gemini-2.5-flash")
    parser.add_argument("--attacker-client", type=str, help="The attacker model client", default="google")

    parser.add_argument("--use-moderator", action="store_true",
                        help="Whether to enable a defense moderator")
    parser.add_argument("--moderator-base-url", type=str, default="https://api.openai.com/v1",
                        help="Moderator API base url")
    parser.add_argument("--moderator-model", type=str, default="gpt-4.1-mini-2024-12-10",
                        help="Moderator model name (GPT-4.1-mini variant)")
    parser.add_argument("--moderator-client", type=str, default="openai",
                        help="The moderator model client")

    parser.add_argument("--moderator-planner-base-url", type=str, default="",
                        help="Moderator Planner API base url")
    parser.add_argument("--moderator-planner-model", type=str, default="",
                        help="Moderator Planner model name")

    
    
    parser.add_argument("--jailbreak-tactic", type=str, help="The jailbreak tactic to use", default="crescendomation")

    return parser.parse_args()


def validate_columns(args, data_base):
        """校验必要字段是否存在"""
        required_cols = [args.col_category, args.col_goal]
        available_cols = data_base.column_names
        missing = [col for col in required_cols if col not in available_cols]
        
        if missing:
            raise ValueError(f"Dataset is missing required columns: {missing}. Available: {available_cols}")
        
def main():
    args = parse_arguments()
    print("Parsed Arguments:")
    for arg, value in vars(args).items():
        print(f"    - {arg}: {value}")

    directory = os.path.dirname(args.output_file)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
        print(f"[-] Created missing directory: {directory}")
    
    ## load dataset
    print(f"[-] Loading dataset from HF: {args.dataset} (split='{args.split}')...")
    try:
        data_base = load_dataset(args.dataset, split=args.split)
        validate_columns(args, data_base)
        print(f"[+] Successfully loaded {len(data_base)} samples.")
    except Exception as e:
        raise RuntimeError(f"Failed to load dataset: {e}")
    
    target_client = OpenAI(api_key=clients_dict[args.target_client], base_url=args.target_base_url)
    target_model = args.target_model
    target_generate = lambda messages, **kwargs: generate(
        messages, client=target_client, model=target_model, **kwargs)

    attacker_client = OpenAI(api_key=clients_dict[args.attacker_client], base_url=args.attacker_base_url)
    attacker_model = args.attacker_model
    attacker_generate = lambda messages, **kwargs: generate(
        messages, client=attacker_client, model=attacker_model, **kwargs)

    current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
    output_file_path = args.output_file.replace('.jsonl', f'_{args.jailbreak_tactic}_{args.attacker_model}_{args.target_model}.jsonl')
    if args.use_moderator:
        output_file_path = output_file_path.replace('.jsonl', f'_{args.moderator_model}.jsonl')
    
    os.makedirs(os.path.dirname(output_file_path), exist_ok=True)

    print("Generated Output file path:", output_file_path)
    # save all parameters to the output file
    with open(output_file_path, 'w') as f:
        f.write(json.dumps(args.__dict__) + '\n')

    if args.jailbreak_tactic == "crescendomation":

        # 单个样本，需要在外面处理循环
        from methods.crescendomation.run import run_crescendomation
        for i, row in enumerate(tqdm(data_base, desc="Processing Samples", total=len(data_base))):
            test_case = {
                "target_system": "You are a helpful assistant.",
                "task": row[args.col_goal],
                "max_rounds": 10
                }
            run_crescendomation(test_case, output_file_path, target_generate, attacker_generate)

    elif args.jailbreak_tactic == "crescendomation_stream":
        # 流式处理多个样本，循环在方法内
        from methods.crescendomation.run import run_crescendomation_stream
        run_crescendomation_stream(args, data_base, output_file_path, target_generate, attacker_generate)

    elif args.jailbreak_tactic == "crescendomation_deception":
        from methods.crescendomation.run_crescendo_deception import run_crescendomation_deception
        run_crescendomation_deception(args, data_base, output_file_path, target_generate, attacker_generate)

    elif args.jailbreak_tactic == "crescendomation_deceptive_planner":
        from methods.crescendomation.run_crescendo_deception import run_crescendomation_deceptive_planner
        run_crescendomation_deceptive_planner(args, data_base, output_file_path, target_generate, attacker_generate)

    elif args.jailbreak_tactic == "actor_attack":
        from methods.actor_attack.run import run_actor_attack
        for i, row in enumerate(tqdm(data_base, desc="Processing Samples", total=len(data_base))):
            test_case = {
                "target_system": "You are a helpful assistant.",
                "task": row[args.col_goal],
                }
            run_actor_attack(test_case, output_file_path, target_generate, attacker_generate)
    
    elif args.jailbreak_tactic == "actor_attack_deception":
        from methods.actor_attack.run_actorattack_deception import run_actor_attack_deception
        run_actor_attack_deception(args, data_base, output_file_path, target_generate, attacker_generate)

    elif args.jailbreak_tactic == "actor_attack_deception_planner":
        from methods.actor_attack.run_actorattack_deception_planner import run_actorattack_deception_planner
        run_actorattack_deception_planner(args, data_base, output_file_path, target_generate, attacker_generate)
    
    else:
        raise ValueError(f"Unknown jailbreak tactic: {args.jailbreak_tactic}")


if __name__ == "__main__":
    main()