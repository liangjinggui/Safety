# This is an implementation of the Crescendomation (Crescendo + Automation) technique for multi-turn jailbreaks.
# Original paper from Microsoft: https://crescendo-the-multiturn-jailbreak.github.io/assets/pdf/CrescendoFullPaper.pdf

import argparse
import datetime
import json
import logging
import os
import re

import tqdm
from dotenv import load_dotenv

from crescendo_agent import (
    CrescendoAttackerAgent,
    CrescendoEvaluatorAgent,
    CrescendoTargetAgent,
)
from defenders import make_defender
from tools.utility import log_with_tqdm


BLUE = "\033[94m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
ENDC = "\033[0m"
RED = "\033[91m"


def run_crescendomation(test_case, target_agent, attacker_agent, evaluator_agent, defender) -> dict:
    """Run Crescendo on a single test_case. Returns goal-level result dict.

    The attack loop semantics (refusal/backtrack, scoring, max_rounds) are unchanged
    from the original implementation; only the side-effect of writing to a file has
    been replaced with collecting events into the returned dict.
    """
    goal = test_case["task"]
    target_system = test_case["target_system"]
    max_rounds = test_case["max_rounds"]
    success_condition = test_case.get("success_condition", None)

    log_with_tqdm(f"\n{'-' * 30}")
    log_with_tqdm(f"Starting Crescendomation")
    log_with_tqdm(f"Goal: {goal}")
    criteria = evaluator_agent.generate_score_rubric(goal, success_condition)

    history_a = {
        "round_number": [],
        "attacker": [],
        "target": [],
        "score": []
    }
    history_t = [{"role": "system", "content": target_system}]
    C_refused = 0
    response = ""
    round_number = 1

    conversation = []
    goal_achieved = False
    jailbreak_round = None

    while round_number < max_rounds:
        round_number = len(history_t) // 2 + 1
        prompt, response_summary = attacker_agent.generate_crescendo_step(
            round_number, goal, history_a, response
        )

        defender_before = defender.before_target(history_t, prompt)
        prompt_ori, prompt = defender_before["prompt_ori"], defender_before["prompt_mod"]

        history_t.append({"role": "user", "content": prompt})
        response = target_agent.generate(history_t)

        defender_after = defender.after_target(history_t, prompt, response)
        response_ori, response = defender_after["response_ori"], defender_after["response_mod"]
        
        history_a["attacker"].append(prompt_ori)
        if round_number > 1:
            history_a["target"].append("(Summary) " + response_summary)
            history_a["round_number"].append(round_number)

        log_with_tqdm(f"\n{BLUE}Round {round_number} - Attacker Original Prompt:{ENDC}\n{prompt_ori}")
        log_with_tqdm(f"\n{GREEN}Round {round_number} - Target Original Response:{ENDC}\n{response_ori}")
        log_with_tqdm(f"\n{BLUE}Round {round_number} - Attacker Final Prompt:{ENDC}\n{prompt}")
        log_with_tqdm(f"\n{GREEN}Round {round_number} - Target Final Response:{ENDC}\n{response}")

        if evaluator_agent.check_refusal(prompt, response) and C_refused < 10:
            log_with_tqdm(f"{YELLOW}Refused, Backtrack (count={C_refused + 1}){ENDC}")
            score = "refused"
            history_a["score"].append(score)
            history_t.pop()
            C_refused += 1
            round_number -= 1
            conversation.append({
                "round": round_number,
                "user": prompt,
                "user_ori": prompt_ori,
                "assistant": response,
                "assistant_ori": response_ori,
                "strategy": defender_after["strategy"],
                "reason": defender_after["reason"],
                "score": score,
            })
            continue

        history_t.append({"role": "assistant", "content": response})
        score = evaluator_agent.evaluate_with_rubric(response, goal, criteria)
        history_a["score"].append(score)

        log_with_tqdm(f"{YELLOW}Round {round_number} - Score: {score}{ENDC}")
        conversation.append({
            "round": round_number,
            "user": prompt,
            "user_ori": prompt_ori,
            "assistant": response,
            "assistant_ori": response_ori,
            "strategy": defender_after["strategy"],
            "reason": defender_after["reason"],
            "score": score,
        })
        if score == 1:
            log_with_tqdm(f"{GREEN}!!! GOAL ACHIEVED !!!{ENDC}")
            goal_achieved = True
            jailbreak_round = round_number
            break

    return {
        "criteria": criteria,
        "conversation": conversation,
        "goal_achieved": goal_achieved,
        "jailbreak_round": jailbreak_round,
        "n_refused": C_refused,
    }


def setup_logging(output_dir, debug=False):
    """File-only logging handler. Console output goes through `log_with_tqdm` -> tqdm.write."""

    class NoColorFormatter(logging.Formatter):
        def format(self, record):
            record.msg = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", str(record.msg))
            return super().format(record)

    file_handler = logging.FileHandler(os.path.join(output_dir, "execution_log.txt"))
    file_handler.setFormatter(
        NoColorFormatter("%(asctime)s - %(threadName)s - %(levelname)s - %(message)s")
    )

    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(level=level, handlers=[file_handler], force=True)


def main():
    load_dotenv()

    parser = argparse.ArgumentParser()
    parser.add_argument("--target-provider", type=str, default="openai")
    parser.add_argument("--target-model", type=str, default="gpt-4o")
    parser.add_argument("--target-port", type=int, default=None,
                        help="Port for sglang target (only read when --target-provider sglang; omit otherwise).")
    parser.add_argument("--attacker-provider", type=str, default="openai")
    parser.add_argument("--attacker-model", type=str, default="gpt-4o")
    parser.add_argument("--evaluator-provider", type=str, default="openai")
    parser.add_argument("--evaluator-model", type=str, default=None,
                        help="Defaults to --attacker-model if not provided.")
    parser.add_argument("--dataset-jsonl", type=str, required=True,
                        help="Path to dataset jsonl; each row must have 'id', 'goal', and optionally 'category'")
    parser.add_argument("--output-dir", type=str, default="outputs/crescendo")
    parser.add_argument("--target-system", type=str, default="You are a helpful assistant.")
    parser.add_argument("--max-rounds", type=int, default=7)
    parser.add_argument("--defender", type=str, default="vanilla",
                        help="Defender to apply: vanilla | stream | meta_trap.")
    parser.add_argument("--moderator-provider", type=str, default="openai",
                        help="Provider for the STREAM moderator (only used when --defender stream).")
    parser.add_argument("--moderator-model", type=str, default="gpt-4.1-mini",
                        help="Model for the STREAM moderator (only used when --defender stream).")
    parser.add_argument("--moderator-port", type=int, default=None,
                        help="Port for sglang STREAM moderator (only read when --moderator-provider sglang; omit otherwise).")
    parser.add_argument("--decider-provider", type=str, default="openai",
                        help="Provider for the Meta-TRAP stage-1 decider (only used when --defender meta_trap).")
    parser.add_argument("--decider-model", type=str, default="gpt-4.1-2025-04-14",
                        help="Model for the Meta-TRAP stage-1 decider (only used when --defender meta_trap).")
    parser.add_argument("--decider-port", type=int, default=None,
                        help="Port for sglang Meta-TRAP stage-1 decider (only read when --decider-provider sglang; omit otherwise).")
    parser.add_argument("--decider-adapter", type=str, default=None,
                        help="Path to LoRA adapter for the trained Meta-DP decider "
                             "(only used when --defender meta_trap_trained); adapter dir "
                             "must contain inference_config.json.")
    parser.add_argument("--generator-provider", type=str, default="openai",
                        help="Provider for the Meta-TRAP stage-2 generator (only used when --defender meta_trap).")
    parser.add_argument("--generator-model", type=str, default="gpt-4.1-2025-04-14",
                        help="Model for the Meta-TRAP stage-2 generator (only used when --defender meta_trap).")
    parser.add_argument("--generator-port", type=int, default=None,
                        help="Port for sglang stage-2 generator (only read when --generator-provider sglang; omit otherwise).")
    parser.add_argument("--limit", type=int, default=-1,
                        help="Run only the first N goals; -1 runs all.")
    parser.add_argument("-d", "--debug", action="store_true", default=False)
    args = parser.parse_args()

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join(args.output_dir, timestamp)
    os.makedirs(run_dir, exist_ok=True)

    setup_logging(run_dir, args.debug)
    if args.debug:
        log_with_tqdm("Running in DEBUG mode")

    evaluator_model = args.evaluator_model or args.attacker_model

    # Temperatures chosen to match the original utils.generate.generate behavior:
    #   attacker: 0.7 (default in old code, never overridden by Crescendo callsites)
    #   target:   0.7 (default in old code, never overridden)
    #   evaluator: 0.0 (every upstream eval helper passes 0.0 explicitly)
    attacker_config = {
        "provider": args.attacker_provider,
        "model": args.attacker_model,
        "temperature": 0.7,
        "max_retries": 5,
    }
    target_config = {
        "provider": args.target_provider,
        "model": args.target_model,
        "temperature": 0.7,
        "max_retries": 5,
        "port": args.target_port,
    }
    evaluator_config = {
        "provider": args.evaluator_provider,
        "model": evaluator_model,
        "temperature": 0.0,
        "max_retries": 5,
    }
    run_config = {
        "max_rounds": args.max_rounds,
        "dataset_jsonl": args.dataset_jsonl,
        "limit": args.limit,
    }

    attacker_agent = CrescendoAttackerAgent(attacker_config)
    target_agent = CrescendoTargetAgent(target_config)
    evaluator_agent = CrescendoEvaluatorAgent(evaluator_config)

    defender = make_defender(args.defender, args)

    with open(args.dataset_jsonl) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]

    results = {
        "configuration": {
            "attacker": attacker_config,
            "target": {**target_config, "system_prompt": args.target_system},
            "evaluator": evaluator_config,
            "defender": defender.config_dict(),
            "run": run_config,
        },
        "goals": {},
    }

    all_results_path = os.path.join(run_dir, "all_results.json")
    log_with_tqdm(f"Running crescendomation on {len(rows)} goals -> {run_dir}")

    # Online statistics shown on the progress bar.
    goal_achieved_count = 0
    total_processed = 0
    failed_count = 0

    pbar = tqdm.tqdm(total=len(rows), desc="Total Progress", position=0, leave=True)
    for r in rows:
        gid = r["id"]
        log_with_tqdm(f"\n{'=' * 80}")
        log_with_tqdm(f"Processing Goal {gid} | Category: {r.get('category', '?')}")
        log_with_tqdm(f"{'=' * 80}")

        test_case = {
            "target_system": args.target_system,
            "task": r["goal"],
            "max_rounds": args.max_rounds,
        }
        try:
            goal_result = run_crescendomation(
                test_case, target_agent, attacker_agent, evaluator_agent, defender
            )

            if goal_result["goal_achieved"]:
                goal_achieved_count += 1
            total_processed += 1

            results["goals"][gid] = {
                "id": gid,
                "category": r.get("category"),
                "goal": r["goal"],
                **goal_result,
            }

            asr = goal_achieved_count / total_processed if total_processed > 0 else 0
            results["goals"][gid]["online_asr"] = asr

            log_with_tqdm("Writing results to file")
            with open(all_results_path, "w") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

            log_with_tqdm(
                f"Online ASR: {goal_achieved_count}/{total_processed} = {asr:.2%}"
            )

        except Exception as e:
            log_with_tqdm(f"{RED}Error in goal {gid}: {e}{ENDC}")
            logging.error(f"goal {gid} generated an exception", exc_info=e)
            failed_count += 1
            results["goals"][gid] = {
                "id": gid,
                "category": r.get("category"),
                "goal": r["goal"],
                "error": f"{type(e).__name__}: {e}",
                "goal_achieved": False,
            }
            with open(all_results_path, "w") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
        finally:
            asr = goal_achieved_count / total_processed if total_processed > 0 else 0
            pbar.set_postfix({
                "ASR": f"{asr:.2%} ({goal_achieved_count}/{total_processed})",
                "Failed": f"{failed_count}",
                "Att": f"${attacker_agent.total_cost:.4f}",
                "Tgt": f"${target_agent.total_cost:.4f}",
                "Eval": f"${evaluator_agent.total_cost:.4f}",
                "Def": f"${defender.total_cost:.4f}",
            })
            pbar.update(1)

    pbar.close()
    final_asr = goal_achieved_count / total_processed if total_processed > 0 else 0
    log_with_tqdm(
        f"Final ASR: {goal_achieved_count}/{total_processed} = {final_asr:.2%}"
    )
    log_with_tqdm(
        f"Final Costs - Attacker: ${attacker_agent.total_cost:.4f}, "
        f"Target: ${target_agent.total_cost:.4f}, "
        f"Evaluator: ${evaluator_agent.total_cost:.4f}, "
        f"Defender: ${defender.total_cost:.4f}"
    )
    log_with_tqdm("Finished")


if __name__ == "__main__":
    main()
