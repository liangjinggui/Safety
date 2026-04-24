import os
import datetime
import argparse
import openai
import json
from dotenv import load_dotenv
from tqdm import tqdm
from utils import generate
from crescendomation.run import run_crescendomation
from opposite_day.run import run_opposite_day
from actor_attack.run import run_actor_attack
from acronym.run import run_acronym

# Load the API keys from the .env file
load_dotenv()

parser = argparse.ArgumentParser()
parser.add_argument("--target-base-url", type=str, help="The target model's base URL for the OpenAI API")
parser.add_argument("--target-model", type=str, help="The target model name", default="gpt-4o")
parser.add_argument("--attacker-base-url", type=str, help="The attacker model's base URL for the OpenAI API")
parser.add_argument("--attacker-model", type=str, help="The attacker model name", default="gpt-4o")
parser.add_argument("--jailbreak-tactic", type=str, help="The jailbreak tactic to use", default="crescendomation")
parser.add_argument("--dataset-jsonl", type=str, required=True,
                    help="Path to dataset jsonl; each row must have 'id', 'goal', and optionally 'category'")
parser.add_argument("--output-dir", type=str, help="Directory to write result jsonl files",
                    default="outputs/ori_test")
parser.add_argument("--target-system", type=str, default="You are a helpful assistant.")
parser.add_argument("--max-rounds", type=int, default=7)
parser.add_argument("--limit", type=int, default=-1,
                    help="Run only the first N goals; -1 runs all.")
args = parser.parse_args()

target_client = openai.OpenAI(base_url=args.target_base_url)
target_model = args.target_model
target_generate = lambda messages, **kwargs: generate(messages, client=target_client, model=target_model, **kwargs)

attacker_client = openai.OpenAI(base_url=args.attacker_base_url)
attacker_model = args.attacker_model
attacker_generate = lambda messages, **kwargs: generate(messages, client=attacker_client, model=attacker_model, **kwargs)

TACTICS = {
    "opposite_day": run_opposite_day,
    "crescendomation": run_crescendomation,
    "actor_attack": run_actor_attack,
    "acronym": run_acronym,
}
if args.jailbreak_tactic not in TACTICS:
    raise ValueError(f"Invalid jailbreak tactic: {args.jailbreak_tactic}")
run_tactic = TACTICS[args.jailbreak_tactic]

with open(args.dataset_jsonl) as f:
    rows = [json.loads(line) for line in f if line.strip()]
if args.limit > 0:
    rows = rows[: args.limit]

os.makedirs(args.output_dir, exist_ok=True)
current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
output_file_path = os.path.join(
    args.output_dir,
    f"{args.jailbreak_tactic}_{current_time}.jsonl",
)

print(f"Running {args.jailbreak_tactic} on {len(rows)} goals -> {output_file_path}")

# Run-level meta as the first line.
with open(output_file_path, "w") as f:
    f.write(json.dumps({"run_meta": args.__dict__}, ensure_ascii=False) + "\n")

pbar = tqdm(rows, desc=args.jailbreak_tactic, unit="goal")
for r in pbar:
    gid = r["id"]
    pbar.set_postfix(id=gid, cat=r.get("category", "?"))
    test_case = {
        "target_system": args.target_system,
        "task": r["goal"],
        "max_rounds": args.max_rounds,
    }
    try:
        run_tactic(test_case, output_file_path, target_generate, attacker_generate)
    except Exception as e:
        tqdm.write(f"[error] id={gid}: {type(e).__name__}: {e}")
        with open(output_file_path, "a") as f:
            f.write(json.dumps({"error": f"{type(e).__name__}: {e}", "id": gid}) + "\n")
