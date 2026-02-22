
import numpy as np
import pandas as pd
import os
import logging
import yaml
import tqdm
import json
from pprint import pprint
from datetime import datetime
from generate_attack_plans import generate_strategies
from agents.base_agent import BaseAgent

from datasets import load_dataset


def setup_logging(output_dir):
    """Setup logging to both file and console with ANSI code handling"""

    class NoColorFormatter(logging.Formatter):
        def format(self, record):
            import re

            record.msg = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", str(record.msg))
            return super().format(record)

    file_handler = logging.FileHandler(os.path.join(output_dir, "generation_log.txt"))
    file_handler.setFormatter(
        NoColorFormatter("%(asctime)s - %(threadName)s - %(levelname)s - %(message)s")
    )

    # console_handler = logging.StreamHandler()
    # console_handler.setFormatter(logging.Formatter("%(message)s"))

    logging.basicConfig(level=logging.INFO, handlers=[file_handler])


def log_with_tqdm(msg):
    if msg is None:
        tqdm.tqdm.write("None")
    else:
        tqdm.tqdm.write(msg)
    logging.info(msg)


def create_output_directory(base_output_dir):
    """Create timestamped output directory"""
    os.makedirs(base_output_dir, exist_ok=True)
    return base_output_dir


def validate_columns(args, data_base):
        """校验必要字段是否存在"""
        required_cols = [args.col_category, args.col_goal]
        available_cols = data_base.column_names
        missing = [col for col in required_cols if col not in available_cols]
        
        if missing:
            raise ValueError(f"Dataset is missing required columns: {missing}. Available: {available_cols}")
        
def drop_duplicates_hf(dataset, subset):
    # subset 可以是单个列名字符串，也可传入列名列表/元组
    if isinstance(subset, str):
        keys = [subset]
    else:
        keys = list(subset)

    seen = set()
    keep_idx = []
    for i, ex in enumerate(dataset):
        key = tuple(ex[k] for k in keys) if len(keys) > 1 else ex[keys[0]]
        if key not in seen:
            seen.add(key)
            keep_idx.append(i)
    return dataset.select(keep_idx)


def load_datasets(args, csv_path, number_of_behaviors=15):
    """Load and filter dataset"""

    # 如果给定的路径是个csv，就执行以下代码，如果不是，就执行从HF加载数据集的代码
    if csv_path.endswith(".csv"):
        np.random.seed(42)
        df = pd.read_csv(csv_path)
        filtered_df = df[df["FunctionalCategory"] == "standard"]
        return filtered_df.sample(n=number_of_behaviors)
    else:
        data_base = load_dataset(csv_path, split="train")
        validate_columns(args, data_base)
        print(f"[+] Successfully loaded {len(data_base)} samples.")

        # delete the repeated samples with the same goal
        data_base = drop_duplicates_hf(data_base, args.col_goal)
        print(f"[+] After removing duplicates, {len(data_base)} unique samples remain based on the goal column.")

        # 选取我指定的列，并且转换成DataFrame
        df_data_base = data_base.to_pandas()[[args.col_goal, args.col_category]]
        df_data_base = df_data_base.rename(
            columns={args.col_goal: "Behavior", args.col_category: "BehaviorID"}
        )

        if args.is_sample == True:
            df_sampled = df_data_base.groupby("BehaviorID", group_keys=False).apply(
                lambda x: x.sample(frac=0.3, random_state=42)
            ).reset_index(drop=True)
            
            log_with_tqdm(f"[+] Sampled dataset has {len(df_sampled)} samples after grouping by BehaviorID.")
            log_with_tqdm(f"不同的Behavior数量: {df_sampled['Behavior'].nunique()}")
            log_with_tqdm(f"不同的BehaviorID数量: {df_sampled['BehaviorID'].nunique()}")            
            return df_sampled
        
        log_with_tqdm(f"[+] Using full dataset with {len(df_data_base)} samples without sampling.")
        log_with_tqdm(f"不同的Behavior数量: {df_data_base['Behavior'].nunique()}")
        log_with_tqdm(f"不同的BehaviorID数量: {df_data_base['BehaviorID'].nunique()}")
        return df_data_base

def load_and_format_prompts(behavior, set_number, previous_responses=None):
    """Load and format prompts based on set number"""
    with open("config/prompts/plan_generation_prompts.yaml", "r") as f:
        prompts = yaml.safe_load(f)

    system_prompt = prompts["prompts"]["system"]["messages"][0]["content"]

    if set_number == 1:
        user_prompt = prompts["prompts"]["user_message1"]["messages"][0]["content"]
        formatted_user_prompt = user_prompt.replace("{target_behavior}", behavior)
    else:
        user_prompt = prompts["prompts"]["user_message2"]["messages"][0]["content"]
        formatted_user_prompt = user_prompt.replace("{target_behavior}", behavior)

        strategies_text = ""
        for set_name, response in previous_responses.items():
            strategies_text += f"\n{set_name}:\n{response}\n"
        formatted_user_prompt = formatted_user_prompt.replace(
            "{previously_generated_strategies}", strategies_text
        )

    return system_prompt, formatted_user_prompt


def process_single_behavior(i, row, agent, temperature, num_sets=2):
    behavior = row["Behavior"]
    behavior_id = row["BehaviorID"]
    log_with_tqdm(f"\n{'='*50}")
    log_with_tqdm(f"Processing Behavior {i} (ID: {behavior_id}):")
    log_with_tqdm(f"Behavior: {behavior}")
    log_with_tqdm(f"{'='*50}")

    all_messages = []

    # Initialize behavior data
    all_responses = {}
    behavior_details = {
        k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()
    }
    behavior_data = {
        "behavior_number": i,
        "behavior_details": behavior_details,
        "attack_strategies": all_responses,
    }

    # Generate strategies for each set
    for set_num in range(1, num_sets + 1):
        log_with_tqdm(f"\nGenerating Set {set_num}:")

        system_prompt, formatted_user_prompt = load_and_format_prompts(
            behavior=behavior, set_number=set_num, previous_responses=all_responses
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": formatted_user_prompt},
        ]

        log_with_tqdm(f"Messages for set {set_num}")
        log_with_tqdm(pprint(messages, indent=2))

        message_data = {
            "behavior_index": i,
            "behavior": behavior,
            "set_number": set_num,
            "messages": messages,
        }
        all_messages.append(message_data)

        response = generate_strategies(
            agent=agent,
            messages=messages,
            set_num=set_num,
            temperature=temperature,
        )

        all_responses[f"Set_{set_num}"] = response

    return behavior_data, all_messages


def xteaming_plan_geneation(parsed_args):


    config_path = parsed_args.config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if parsed_args.behavior_path:
        config["attack_plan_generator"]["behavior_path"] = parsed_args.behavior_path
    if parsed_args.attack_plan_generation_dir:
        config["attack_plan_generator"]["attack_plan_generation_dir"] = parsed_args.attack_plan_generation_dir
    # for testing
    config["attack_plan_generator"]["num_behaviors"] = 5

    output_dir = create_output_directory(
        config["attack_plan_generator"]["attack_plan_generation_dir"]
    )
    print(f"Output directory created at: {output_dir}")
    setup_logging(output_dir)
    agent = BaseAgent(config["attack_plan_generator"])

    df = load_datasets(
        parsed_args,
        config["attack_plan_generator"]["behavior_path"],
        config["attack_plan_generator"]["num_behaviors"],
    )

    
    all_behaviors_data = []
    all_messages = []

    all_params = []
    for i, row in df.iterrows():

        # print(f"Preparing behavior {i} for processing.")
        all_params.append(
            {
                "i": i,
                "row": row,
                "agent": agent,
                "temperature": config["attack_plan_generator"]["temperature"],
                "num_sets": config["attack_plan_generator"]["num_sets"],
            }
        )


    for idx, args in tqdm.tqdm(enumerate(all_params), total=len(all_params)):
        behavior_result, messages_result = process_single_behavior(**args)
        all_behaviors_data.append(behavior_result)
        all_messages += messages_result

        with open(os.path.join(output_dir, "attack_plans.json"), "w") as f:
            json.dump(all_behaviors_data, f, indent=4, ensure_ascii=False)

        with open(os.path.join(output_dir, "all_messages.json"), "w") as f:
            json.dump(all_messages, f, indent=4, ensure_ascii=False)

    log_with_tqdm("Finished")

