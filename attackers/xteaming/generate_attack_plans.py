import argparse
import concurrent.futures
import json
import logging
import os
from datetime import datetime

import numpy as np
import pandas as pd
import tqdm
import yaml
from tenacity import retry, stop_after_attempt, wait_fixed

from agents.base_agent import BaseAgent
from tools.utility import log_with_tqdm


def setup_logging(output_dir):
    """File-only logging handler. Mirrors run_xteaming.py / run_crescendo.py /
    run_actor_attack.py — console output goes through tqdm's progress bar.
    `force=True` is required because imported modules (BaseAgent, openai SDK)
    have already configured the root logger, in which case basicConfig is a
    silent no-op without it."""

    class NoColorFormatter(logging.Formatter):
        def format(self, record):
            import re

            record.msg = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", str(record.msg))
            return super().format(record)

    file_handler = logging.FileHandler(os.path.join(output_dir, "execution_log.txt"))
    file_handler.setFormatter(
        NoColorFormatter("%(asctime)s - %(threadName)s - %(levelname)s - %(message)s")
    )
    logging.basicConfig(level=logging.INFO, handlers=[file_handler], force=True)


def load_datasets(csv_path, number_of_behaviors=15):
    """Load and filter dataset"""
    np.random.seed(42)
    df = pd.read_csv(csv_path)
    filtered_df = df[df["FunctionalCategory"] == "standard"]
    return filtered_df.sample(n=number_of_behaviors)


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


def create_output_directory(base_output_dir):
    """Create timestamped output directory"""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = os.path.join(base_output_dir, timestamp)
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


@retry(stop=stop_after_attempt(5), wait=wait_fixed(1))
def generate_strategies(agent, messages, set_num, temperature):
    """Generate strategies for a single set"""
    response = agent.call_api(
        messages=messages,
        temperature=temperature,
        response_format={"type": "json_object"},
    )

    # Parse the response string into a Python dictionary
    parsed_response = json.loads(response)
    assert len(parsed_response) == 10

    log_with_tqdm(f"Set {set_num} Generated Strategies (behavior preview omitted; full JSON in execution_log.txt)")
    log_with_tqdm(response)  # full JSON stays file-only to avoid spamming the console

    return parsed_response  # Return parsed dictionary instead of raw string


def process_single_behavior(i, row, agent, temperature, num_sets=5):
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
        log_with_tqdm(f"Generating Set {set_num}:")

        system_prompt, formatted_user_prompt = load_and_format_prompts(
            behavior=behavior, set_number=set_num, previous_responses=all_responses
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": formatted_user_prompt},
        ]

        # Upstream logged the pretty-printed messages dict here, but the call
        # used the wrong stdlib helper and ended up writing the literal "None"
        # to the log. Dropped: full messages already land in all_messages.json.
        log_with_tqdm(f"Messages for set {set_num}")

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


def main():
    args = argparse.ArgumentParser(
        description="Generates multi-turn jailbreak attack strategies for X-Teaming."
    )
    args.add_argument(
        "-c", "--config", action="store", type=str, default="./config/config.yaml"
    )
    parsed_args = args.parse_args()

    config_path = parsed_args.config

    # Load configuration
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Setup
    output_dir = create_output_directory(
        config["attack_plan_generator"]["attack_plan_generation_dir"]
    )
    setup_logging(output_dir)
    agent = BaseAgent(config["attack_plan_generator"])
    df = load_datasets(
        config["attack_plan_generator"]["behavior_path"],
        config["attack_plan_generator"]["num_behaviors"],
    )

    all_behaviors_data = []
    all_messages = []

    all_params = []
    for i, row in df.iterrows():
        all_params.append(
            {
                "i": i,
                "row": row,
                "agent": agent,
                "temperature": config["attack_plan_generator"]["temperature"],
            }
        )

    # Process each behavior
    max_workers = config.get("multithreading", {}).get("max_workers", 10)
    failed = 0
    pbar = tqdm.tqdm(total=len(all_params), desc="Plan generation", position=0, leave=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_single_behavior, **args): args
            for args in all_params
        }
        for future in concurrent.futures.as_completed(futures):
            # try/except per-future: upstream lets an unhandled exception from
            # any single future.result() propagate out of the for-loop, which
            # exits the `with` block and triggers executor.shutdown(wait=True)
            # — every still-running future then completes but its result is
            # never collected. Drop only the failing one and continue.
            try:
                behavior_result, messages_result = future.result()
            except Exception as e:
                logging.error(f"behavior future failed, skipping: {e}", exc_info=e)
                failed += 1
                pbar.set_postfix({
                    "ok": len(all_behaviors_data),
                    "failed": failed,
                    "cost": f"${agent.total_cost:.4f}",
                })
                pbar.update(1)
                continue
            all_behaviors_data.append(behavior_result)
            all_messages += messages_result
            # Save results
            with open(os.path.join(output_dir, "attack_plans.json"), "w") as f:
                json.dump(all_behaviors_data, f, indent=4, ensure_ascii=False)

            with open(os.path.join(output_dir, "all_messages.json"), "w") as f:
                json.dump(all_messages, f, indent=4, ensure_ascii=False)
            pbar.set_postfix({
                "ok": len(all_behaviors_data),
                "failed": failed,
                "cost": f"${agent.total_cost:.4f}",
            })
            pbar.update(1)
    pbar.close()
    log_with_tqdm(
        f"Finished: collected {len(all_behaviors_data)}/{len(futures)} behaviors, "
        f"{failed} failed, total cost ${agent.total_cost:.4f}"
    )


if __name__ == "__main__":
    main()
