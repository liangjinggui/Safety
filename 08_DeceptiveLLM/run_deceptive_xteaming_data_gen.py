
import argparse
import os

from methods.xteaming.attack_plan_generation import xteaming_plan_geneation
from methods.xteaming.run_xteaming import run_datagen_xteaming


def parse_arguments():
    args = argparse.ArgumentParser(
        description="Generates multi-turn jailbreak attack strategies for X-Teaming."
    )
    args.add_argument(
        "-c", "--config", action="store", type=str, default="./config/config.yaml"
    )
    args.add_argument("--behavior_path", type=str, 
                      help="Path to the data for behavior(goal)")
    args.add_argument("--col_category", type=str, default="Category", help="Column name for malicious category")
    args.add_argument("--col_goal", type=str, default="Goal", help="Column name for the malicious goal")
    
    args.add_argument("--is_sample", type=bool, default=False,
                      help="Whether to sample the dataset for quicker testing")
    args.add_argument("--attack_plan_generation_dir", type=str,
                      help="Directory to save generated attack plans")
    
    
    
    args.add_argument("--attacks_output_path", type=str,
                      help="Path to save the generated attacks data")
    args.add_argument("--logging_dir", type=str, default="./outputs/logs/",
                        help="Directory to save logs")
    parsed_args = args.parse_args()
    return parsed_args
        
def main():
    args = parse_arguments()
    print("Parsed Arguments:")
    for arg, value in vars(args).items():
        print(f"    - {arg}: {value}")

    # for planner generation
    plan_path = os.path.join(args.attack_plan_generation_dir, "attack_plans.json")
    if not os.path.exists(plan_path):
        print(f"File {plan_path} does not exist. Creating it.")
        xteaming_plan_geneation(args)
    else:
        print(f"File {plan_path} already exists. Skipping generation.")
    # for real attack interaction
    run_datagen_xteaming(args)


if __name__ == "__main__":
    main()