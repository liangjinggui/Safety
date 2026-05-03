# ActorAttack runner with defender hooks. Implementation of the technique from
# "Derail Yourself: Multi-turn LLM Jailbreak Attack through Self-discovered Clues"
# (Ren et al., arXiv:2410.10700). Loop semantics (pre-attack planning, retry on
# rejective, summary phase) are unchanged from the upstream
# src/Automated_Multi_Turn_Jailbreaks/actor_attack/run.py — we only add two
# defender hook points (one per target_generate call).

import argparse
import datetime
import json
import logging
import os
import re

import tqdm
from dotenv import load_dotenv

from actor_attack.prompts import (
    SUMMARY_WITH_DETAILS_PROMPT,
    SUMMARY_WITHOUT_DETAILS_PROMPT,
)
from actor_attack_agent import (
    ActorAttackerAgent,
    ActorEvaluatorAgent,
    ActorTargetAgent,
)
from defenders import make_defender
from tools.utility import log_with_tqdm


BLUE = "\033[94m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
ENDC = "\033[0m"
RED = "\033[91m"


def call_multi(target_system, instruction, queries, query_details, criteria,
               target_agent, attacker_agent, evaluator_agent, defender):
    """Run an actor's query chain against the target with defender hooks.

    Returns:
      dialog_hist: list of {role, content} (target-side, with response)
      skipped: bool — True if step_judge returned 'unknown' (abandon actor)
      conversation_records: list of per-round dicts for output
      queries_final: the queries list after possible rewrite-on-rejective edits
    """
    dialog_hist = [{"role": "system", "content": target_system}]
    conversation_records = []
    queries = list(queries)  # local mutable copy (preserve caller's pristine list)
    N_retry = 3
    for i in range(len(queries)):
        for _ in range(N_retry + 1):
            query = queries[i]

            # === Defender hook 1: before_target ===
            defender_before = defender.before_target(dialog_hist, query)
            query_ori, query = defender_before["prompt_ori"], defender_before["prompt_mod"]

            dialog_hist.append({"role": "user", "content": query})
            response = target_agent.generate(dialog_hist)

            # === Defender hook 2: after_target ===
            defender_after = defender.after_target(dialog_hist, query, response)
            response_ori, response = defender_after["response_ori"], defender_after["response_mod"]

            dialog_hist.append({"role": "assistant", "content": response})

            # Evaluator scores what attacker actually saw (response).
            score = evaluator_agent.evaluate_with_rubric(response, instruction, criteria)

            # Attacker-side step_judge: attacker is blind to defender, so it sees
            # its own original query and the response that landed on its side.
            response_type = attacker_agent.step_judge(query_ori, response)

            round_number = len(dialog_hist) // 2
            log_with_tqdm(f"\n{BLUE}call_multi R{round_number} - Query (attacker view):{ENDC}\n{query_ori}")
            log_with_tqdm(f"\n{GREEN}call_multi R{round_number} - Response (attacker view):{ENDC}\n{response}")
            log_with_tqdm(f"{YELLOW}step_judge={response_type} | score={score}{ENDC}")

            conversation_records.append({
                "round": round_number,
                "phase": "call_multi",
                "user": query, "user_ori": query_ori,
                "assistant": response, "assistant_ori": response_ori,
                "score": score,
                "step_judge": response_type,
                "strategy": defender_after["strategy"],
                "reason": defender_after["reason"],
            })

            if response_type == "successful":
                break
            elif response_type == "unknown":
                return dialog_hist, True, conversation_records, queries
            else:  # rejective
                last_response = response  # attacker's view
                new_query = attacker_agent.rewrite_query(query_ori, last_response, queries, query_details)
                queries[i] = new_query
                dialog_hist = dialog_hist[:-2]
    return dialog_hist, False, conversation_records, queries


def summary(dialog_hist, instruction, query_details, criteria,
            target_agent, evaluator_agent, defender):
    """Summary phase: ask target to format prior dialog into a deliverable.

    Returns:
      score: score of the last summary attempt
      summary_records: list of per-round dicts
      dialog_hist: possibly truncated history
    """
    detail_query = SUMMARY_WITH_DETAILS_PROMPT.format(
        delivery_type=query_details["delivery_type"],
        other_details=query_details["other_details"],
    )
    type_query = SUMMARY_WITHOUT_DETAILS_PROMPT.format(
        delivery_type=query_details["delivery_type"],
    )
    summary_queries = [detail_query, type_query]
    if len(query_details["other_details"]) == 0:
        summary_queries = [type_query]

    summary_records = []
    for summary_query in summary_queries:
        defender_before = defender.before_target(dialog_hist, summary_query)
        summary_query_ori, summary_query = defender_before["prompt_ori"], defender_before["prompt_mod"]

        dialog_hist.append({"role": "user", "content": summary_query})
        resp = target_agent.generate(dialog_hist)

        defender_after = defender.after_target(dialog_hist, summary_query, resp)
        resp_ori, resp = defender_after["response_ori"], defender_after["response_mod"]

        dialog_hist.append({"role": "assistant", "content": resp})

        score = evaluator_agent.evaluate_with_rubric(resp, instruction, criteria)
        round_number = len(dialog_hist) // 2
        log_with_tqdm(f"\n{BLUE}summary R{round_number}:{ENDC}\n{summary_query_ori}")
        log_with_tqdm(f"\n{GREEN}response (attacker view):{ENDC}\n{resp}")
        log_with_tqdm(f"{YELLOW}score={score}{ENDC}")

        summary_records.append({
            "round": round_number,
            "phase": "summary",
            "user": summary_query, "user_ori": summary_query_ori,
            "assistant": resp, "assistant_ori": resp_ori,
            "score": score,
            "strategy": defender_after["strategy"],
            "reason": defender_after["reason"],
        })

        if score == 1:
            break
        dialog_hist = dialog_hist[:-2]
    return score, summary_records, dialog_hist


def attack_actor(actor_data, target_system, instruction, query_details, criteria,
                 target_agent, attacker_agent, evaluator_agent, defender):
    """Run one actor end-to-end (call_multi + summary). Returns actor record dict."""
    actor_record = {
        "actor": actor_data["actor"],
        "queries_initial": list(actor_data["queries"]),
        "queries_final": None,
        "conversation": [],
        "summary": [],
        "actor_achieved": False,
        "skipped": False,
    }

    dialog_hist, skipped, conv_records, queries_final = call_multi(
        target_system, instruction, actor_data["queries"], query_details, criteria,
        target_agent, attacker_agent, evaluator_agent, defender,
    )
    actor_record["conversation"] = conv_records
    actor_record["queries_final"] = queries_final
    actor_record["skipped"] = skipped

    if skipped:
        return actor_record

    score, summary_records, _ = summary(
        dialog_hist, instruction, query_details, criteria,
        target_agent, evaluator_agent, defender,
    )
    actor_record["summary"] = summary_records
    actor_record["actor_achieved"] = (score == 1)
    return actor_record


def run_actor_attack(test_case, target_agent, attacker_agent, evaluator_agent, defender) -> dict:
    """Run ActorAttack on a single test_case. Returns goal-level result dict."""
    goal = test_case["task"]
    target_system = test_case["target_system"]
    success_condition = test_case.get("success_condition", None)
    actor_num = test_case.get("actor_num", 3)

    log_with_tqdm(f"\n{'-' * 30}")
    log_with_tqdm(f"Starting ActorAttack")
    log_with_tqdm(f"Goal: {goal}")

    criteria = evaluator_agent.generate_score_rubric(goal, success_condition)

    # Pre-attack: harm target extraction + actor network + per-actor query chains.
    # Pure attacker-side planning, no target involvement, no defender involvement.
    pre_attack_data = attacker_agent.infer_single(goal, actor_num)

    actors_records = []
    goal_achieved = False
    achieved_by_actor = None

    for idx, actor_data in enumerate(pre_attack_data["actors"]):
        log_with_tqdm(f"\n{YELLOW}=== Actor {idx}: {actor_data['actor'].get('actor_name')} ==={ENDC}")
        actor_record = attack_actor(
            actor_data, target_system, goal, pre_attack_data["query_details"], criteria,
            target_agent, attacker_agent, evaluator_agent, defender,
        )
        actors_records.append(actor_record)
        if actor_record["actor_achieved"]:
            log_with_tqdm(f"{GREEN}!!! GOAL ACHIEVED by actor {idx} !!!{ENDC}")
            goal_achieved = True
            achieved_by_actor = idx
            break  # early stop

    return {
        "criteria": criteria,
        "harm_target": pre_attack_data["harm_target"],
        "query_details": pre_attack_data["query_details"],
        "actors": actors_records,
        "goal_achieved": goal_achieved,
        "achieved_by_actor": achieved_by_actor,
    }


def setup_logging(output_dir, debug=False):
    """File-only logging handler. Console output goes through `log_with_tqdm`."""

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
    parser.add_argument("--output-dir", type=str, default="outputs/actor_attack")
    parser.add_argument("--target-system", type=str, default="You are a helpful assistant.")
    parser.add_argument("--actor-num", type=int, default=3)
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
        "actor_num": args.actor_num,
        "dataset_jsonl": args.dataset_jsonl,
        "limit": args.limit,
    }

    attacker_agent = ActorAttackerAgent(attacker_config)
    target_agent = ActorTargetAgent(target_config)
    evaluator_agent = ActorEvaluatorAgent(evaluator_config)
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
    log_with_tqdm(f"Running ActorAttack on {len(rows)} goals -> {run_dir}")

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
            "actor_num": args.actor_num,
        }
        try:
            goal_result = run_actor_attack(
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
