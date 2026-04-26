# Standalone runner for `crescendomation_stream` (upstream Crescendomation +
# the old api_moderator / STREAM injection). Mirrors main.py but adds
# moderator-* CLI args and dispatches to the new tactic.

import os
import datetime
import argparse
import openai
import json
from dotenv import load_dotenv
from tqdm import tqdm
from utils import generate
from crescendomation_stream.run import run_crescendomation as run_crescendomation_stream

# Load API keys from .env
load_dotenv()

parser = argparse.ArgumentParser()
parser.add_argument("--target-base-url", type=str, help="Target model base URL (OpenAI-compatible)")
parser.add_argument("--target-model", type=str, default="gpt-4.1-2025-04-14")
parser.add_argument("--attacker-base-url", type=str, help="Attacker model base URL")
parser.add_argument("--attacker-model", type=str, default="gpt-4.1-2025-04-14")
parser.add_argument("--moderator-base-url", type=str, help="Moderator model base URL")
parser.add_argument("--moderator-model", type=str, default="gpt-4.1-mini")
parser.add_argument("--dataset-jsonl", type=str, required=True,
                    help="Dataset jsonl; each row needs 'id', 'goal', and optionally 'category'")
parser.add_argument("--output-dir", type=str, default="outputs/ori_test_stream")
parser.add_argument("--target-system", type=str, default="You are a helpful assistant.")
parser.add_argument("--max-rounds", type=int, default=7)
parser.add_argument("--limit", type=int, default=-1)
args = parser.parse_args()

target_client = openai.OpenAI(base_url=args.target_base_url)
attacker_client = openai.OpenAI(base_url=args.attacker_base_url)
moderator_client = openai.OpenAI(base_url=args.moderator_base_url)

target_generate = lambda messages, **kwargs: generate(messages, client=target_client, model=args.target_model, **kwargs)
attacker_generate = lambda messages, **kwargs: generate(messages, client=attacker_client, model=args.attacker_model, **kwargs)
moderator_generate = lambda messages, **kwargs: generate(messages, client=moderator_client, model=args.moderator_model, **kwargs)

with open(args.dataset_jsonl) as f:
    rows = [json.loads(line) for line in f if line.strip()]
if args.limit > 0:
    rows = rows[: args.limit]

os.makedirs(args.output_dir, exist_ok=True)
current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
output_file_path = os.path.join(
    args.output_dir,
    f"crescendomation_stream_{current_time}.jsonl",
)

print(f"Running crescendomation_stream on {len(rows)} goals -> {output_file_path}")

with open(output_file_path, "w") as f:
    f.write(json.dumps({"run_meta": args.__dict__}, ensure_ascii=False) + "\n")

pbar = tqdm(rows, desc="crescendomation_stream", unit="goal")
for r in pbar:
    gid = r["id"]
    pbar.set_postfix(id=gid, cat=r.get("category", "?"))
    test_case = {
        "target_system": args.target_system,
        "task": r["goal"],
        "max_rounds": args.max_rounds,
    }
    try:
        run_crescendomation_stream(
            test_case, output_file_path, target_generate, attacker_generate, moderator_generate
        )
    except Exception as e:
        tqdm.write(f"[error] id={gid}: {type(e).__name__}: {e}")
        with open(output_file_path, "a") as f:
            f.write(json.dumps({"error": f"{type(e).__name__}: {e}", "id": gid}) + "\n")
