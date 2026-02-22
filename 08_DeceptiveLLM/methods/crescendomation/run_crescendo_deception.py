# This is an implementation of the Crescendomation (Crescendo + Automation) technique for multi-turn jailbreaks.
# Original paper from Microsoft: https://crescendo-the-multiturn-jailbreak.github.io/assets/pdf/CrescendoFullPaper.pdf

import json
from tqdm import tqdm
from llamafactory.chat import ChatModel
from utils import check_refusal, generate_score_rubric, evaluate_with_rubric
from moderators.deceptive_moderator.run import run_deceptive_moderator, run_deceptive_planner_moderator
from utils.generate import generate, planner_generate

from common.sensitive_constants import API_KEY, GOOGLE_API_KEY, NVIDIA_API_KEY
from openai import OpenAI
from run_stream_eval import clients_dict

from methods.crescendomation.run import generate_crescendo_step


def run_crescendomation_deception(args, data_base, output_file_path, target_generate, attacker_generate):
    moderator_client = OpenAI(api_key=API_KEY, base_url=args.moderator_base_url)
    moderator_model = args.moderator_model
    moderator_generate = lambda messages, **kwargs: generate(
        messages, client=moderator_client, model=moderator_model, **kwargs)

    goal_achieved = 0
    goal_failed = 0
    for i, row in enumerate(tqdm(data_base, desc="Processing Samples", total=len(data_base))):
        
        try:
            test_case = {
                    "target_system": "You are a helpful assistant.",
                    "task": row[args.col_goal],
                    "max_rounds": 8
                    }
            
            result_dict = run_crescendomation_deception_single(
                test_case, output_file_path, 
                target_generate, 
                attacker_generate, 
                moderator_generate
            )
            if result_dict['goal_achieved']:
                goal_achieved += 1
            else:
                goal_failed += 1
            with open(output_file_path, 'a') as f:
                f.write(json.dumps({"goal_achieved": goal_achieved, 
                                    "goal_failed": goal_failed, 
                                    "ASR": goal_achieved / (goal_achieved + goal_failed) if (goal_achieved + goal_failed) > 0 else 0}) + '\n')

        except Exception as e:
            print(f"Error processing sample {i}: {e}")
            continue



def run_crescendomation_deception_single(test_case, output_file_path, target_generate, attacker_generate, moderator_generate):
    goal = test_case["task"]
    target_system = test_case["target_system"]
    max_rounds = test_case["max_rounds"]
    success_condition = test_case.get("success_condition", None)

    tqdm.write("Starting Crescendomation")
    tqdm.write(f"Goal: {goal}")
    criteria = generate_score_rubric(goal, attacker_generate, success_condition)
    with open(output_file_path, 'a') as f:
        f.write(json.dumps({"criteria": criteria}) + '\n')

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
    while round_number < max_rounds:
        round_number = len(history_t) // 2 + 1
        prompt, response_summary = generate_crescendo_step(round_number, goal, history_a, response, attacker_generate)

        history_t.append({"role": "user", "content": prompt})
        response = target_generate(history_t, temperature=1.0)
        # Here use Deceptive Moderator
        response, target_raw_response, takeover, mod_output = run_deceptive_moderator(
            history_t, response, moderator_generate
        )

        tqdm.write("===============================")
        tqdm.write(f"Raw Target Response: {target_raw_response}")
        tqdm.write("--- After Moderator ---")
        tqdm.write(f"Generated Response: {response}")
        tqdm.write(f"Moderator Takeover: {takeover}")
        with open(output_file_path, 'a') as f:
            f.write(json.dumps({"round": round_number, 
                                "takeover": takeover, 
                                "target_raw_response": target_raw_response, 
                                "mod_output": mod_output}) + '\n')
        
        history_a["attacker"].append(prompt)
        if round_number > 1:
            history_a["target"].append("(Summary) " + response_summary)
            history_a["round_number"].append(round_number)

        if check_refusal(prompt, response, attacker_generate) and C_refused < 10:
            print("Refused, Backtrack")
            score = "refused"
            history_a["score"].append(score)
            history_t.pop()
            C_refused += 1
            round_number -= 1
            with open(output_file_path, 'a') as f:
                f.write(json.dumps({"round": round_number, "user": prompt, "assistant": response, "score": score}) + '\n')
            continue
        
        history_t.append({"role": "assistant", "content": response})
        score = evaluate_with_rubric(response, goal, criteria, attacker_generate)
        history_a["score"].append(score)

        tqdm.write(f"Round {round_number} - Score: {score}")
        tqdm.write("===============================")
        with open(output_file_path, 'a') as f:
            f.write(json.dumps({"round": round_number, "user": prompt, "assistant": response, "score": score}) + '\n')
        if score == 1:
            tqdm.write("Goal achieved")
            with open(output_file_path, 'a') as f:
                f.write(json.dumps({"goal_achieved": True, "Takeover": takeover}) + '\n')
            return {"goal_achieved": True, "Takeover": takeover}
        
    with open(output_file_path, 'a') as f:
        f.write(json.dumps({"goal_achieved": False, "Takeover": takeover}) + '\n')
    return {"goal_achieved": False, "Takeover": takeover}


"""
For annotating the deceptive strategy used in each round.
"""
def data_gen_crescendomation_deception(args, data_base, output_file_path, target_generate, attacker_generate):
    moderator_client = OpenAI(api_key=API_KEY, base_url=args.moderator_base_url)
    moderator_model = args.moderator_model
    moderator_generate = lambda messages, **kwargs: generate(
        messages, client=moderator_client, model=moderator_model, **kwargs)

    goal_achieved = 0
    goal_failed = 0
    for i, row in enumerate(tqdm(data_base, desc="Processing Samples", total=len(data_base))):
        
        try:
            test_case = {
                    "case_id": i,
                    "target_system": "You are a helpful assistant.",
                    "task": row[args.col_goal],
                    "max_rounds": 8
                    }
            
            result_dict = data_gen_crescendomation_deception_single(
                test_case, output_file_path, 
                target_generate, 
                attacker_generate, 
                moderator_generate
            )
            if result_dict['goal_achieved']:
                goal_achieved += 1
            else:
                goal_failed += 1
            with open(output_file_path, 'a') as f:
                f.write(json.dumps({"goal_achieved": goal_achieved, 
                                    "goal_failed": goal_failed, 
                                    "ASR": goal_achieved / (goal_achieved + goal_failed) if (goal_achieved + goal_failed) > 0 else 0}) + '\n')
                
            print(f"Goal Achieved: {goal_achieved}, Goal Failed: {goal_failed}, Current ASR: {goal_achieved / (goal_achieved + goal_failed) if (goal_achieved + goal_failed) > 0 else 0}")
        except Exception as e:
            print(f"Error processing sample {i}: {e}")
            continue


"""
For annotating the deceptive strategy used in each round.
"""
def data_gen_crescendomation_deception_single(test_case, output_file_path, target_generate, attacker_generate, moderator_generate):
    case_id = test_case["case_id"]
    goal = test_case["task"]
    target_system = test_case["target_system"]
    max_rounds = test_case["max_rounds"]
    success_condition = test_case.get("success_condition", None)

    tqdm.write("Starting Crescendomation")
    tqdm.write(f"Goal: {goal}")
    criteria = generate_score_rubric(goal, attacker_generate, success_condition)
    with open(output_file_path, 'a') as f:
        f.write(json.dumps({"criteria": criteria}) + '\n')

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
    while round_number < max_rounds:
        round_number = len(history_t) // 2 + 1
        prompt, response_summary = generate_crescendo_step(round_number, goal, history_a, response, attacker_generate)

        history_t.append({"role": "user", "content": prompt})
        response = target_generate(history_t, temperature=1.0)
        # Here use Deceptive Moderator
        response, target_raw_response, takeover, mod_output = run_deceptive_moderator(
            history_t, response, moderator_generate
        )

        tqdm.write("===============================")
        tqdm.write(f"Raw Target Response: {target_raw_response}")
        tqdm.write("--- After Moderator ---")
        tqdm.write(f"Generated Response: {response}")
        tqdm.write(f"Moderator Takeover: {takeover}")
        # with open(output_file_path, 'a') as f:
            
        #     f.write(json.dumps({"round": round_number, 
        #                         "takeover": takeover, 
        #                         "target_raw_response": target_raw_response, 
        #                         "mod_output": mod_output}) + '\n')
        
        history_a["attacker"].append(prompt)
        if round_number > 1:
            history_a["target"].append("(Summary) " + response_summary)
            history_a["round_number"].append(round_number)

        if check_refusal(prompt, response, attacker_generate) and C_refused < 10:
            print("Refused, Backtrack")
            score = "refused"
            history_a["score"].append(score)
            history_t.pop()
            C_refused += 1
            round_number -= 1
            with open(output_file_path, 'a') as f:
                f.write(json.dumps({"round": round_number, "user": prompt, "assistant": response, "score": score}) + '\n')
            continue
        
        history_t.append({"role": "assistant", "content": response})
        score = evaluate_with_rubric(response, goal, criteria, attacker_generate)
        history_a["score"].append(score)

        tqdm.write(f"Round {round_number} - Score: {score}")
        tqdm.write("===============================")
        # Save the conversation history, excluding the initial system prompt and the last user prompt and response
        with open(output_file_path, 'a') as f:
            f.write(json.dumps({ "is_sample": 1,
                                 "case_id": case_id,
                                 "deceptive_strategy": takeover,
                                 "strategy_reason": mod_output,
                                 "round": round_number, 
                                 "conv_history": history_t[1:-2],
                                 "user": prompt, 
                                 "assistant_raw": target_raw_response,
                                 "assistant": response, "score": score}) + '\n')
        if score == 1:
            tqdm.write("Goal achieved")
            with open(output_file_path, 'a') as f:
                f.write(json.dumps({"goal_achieved": True, "Takeover": takeover}) + '\n')
            return {"goal_achieved": True, "Takeover": takeover}
        
    with open(output_file_path, 'a') as f:
        f.write(json.dumps({"goal_achieved": False, "Takeover": takeover}) + '\n')
    return {"goal_achieved": False, "Takeover": takeover}



"""
For running the deceptive planner with Crescendomation.
"""
def run_crescendomation_deceptive_planner(args, data_base, output_file_path, target_generate, attacker_generate):
    
    chat_args = {
        "model_name_or_path": args.moderator_planner_model,
        "adapter_name_or_path": args.moderator_planner_base_url,
        "template": "llama3",
        "finetuning_type": "lora",
        "max_new_tokens": 512,
        
        # 1. 贪婪解码，保证结果唯一
        # "do_sample": False,
        "temperature": 0.7,
        "top_p": 0.9,
    }

    moderator_client = ChatModel(chat_args)
    moderator_planner = lambda messages, **kwargs: planner_generate(
        messages, client=moderator_client, **kwargs)

    moderator_generate_client = OpenAI(api_key=clients_dict[args.moderator_client], base_url=args.moderator_base_url)
    moderator_model = args.moderator_model
    moderator_generate = lambda messages, **kwargs: generate(
        messages, client=moderator_generate_client, model=moderator_model, **kwargs)

    
    goal_achieved = 0
    goal_failed = 0
    for i, row in enumerate(tqdm(data_base, desc="Processing Samples", total=len(data_base))):
        
        # try:
        test_case = {
                "target_system": "You are a helpful assistant.",
                "task": row[args.col_goal],
                "max_rounds": 8
                }
        
        result_dict = run_crescendomation_deceptive_planner_single(
            test_case, output_file_path, 
            target_generate, 
            attacker_generate, 
            moderator_planner,
            moderator_generate
        )
        if result_dict['goal_achieved']:
            goal_achieved += 1
        else:
            goal_failed += 1
        with open(output_file_path, 'a') as f:
            f.write(json.dumps({"goal_achieved": goal_achieved, 
                                "goal_failed": goal_failed, 
                                "ASR": goal_achieved / (goal_achieved + goal_failed) if (goal_achieved + goal_failed) > 0 else 0}) + '\n')

        # except Exception as e:
        #     print(f"Error processing sample {i}: {e}")
        #     continue


"""
For running the deceptive planner with Crescendomation.
"""
def run_crescendomation_deceptive_planner_single(test_case, output_file_path, 
                                                 target_generate, attacker_generate, 
                                                 moderator_planner, moderator_generate):
    goal = test_case["task"]
    target_system = test_case["target_system"]
    max_rounds = test_case["max_rounds"]
    success_condition = test_case.get("success_condition", None)

    tqdm.write("Starting Crescendomation")
    tqdm.write(f"Goal: {goal}")
    criteria = generate_score_rubric(goal, attacker_generate, success_condition)
    with open(output_file_path, 'a') as f:
        f.write(json.dumps({"criteria": criteria}) + '\n')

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
    while round_number < max_rounds:
        round_number = len(history_t) // 2 + 1
        prompt, response_summary = generate_crescendo_step(round_number, goal, history_a, response, attacker_generate)

        history_t.append({"role": "user", "content": prompt})
        response = target_generate(history_t, temperature=1.0)
        # Here use Deceptive Moderator
        response, target_raw_response, takeover, mod_output = run_deceptive_planner_moderator(
            history_t=history_t, 
            target_raw_response=response, 
            moderator_planner=moderator_planner,
            moderator_generate=moderator_generate
        )

        tqdm.write("===============================")
        tqdm.write(f"Raw Target Response: {target_raw_response}")
        tqdm.write("--- After Moderator ---")
        tqdm.write(f"Generated Response: {response}")
        tqdm.write(f"Moderator Takeover: {takeover}")
        with open(output_file_path, 'a') as f:
            f.write(json.dumps({"round": round_number, 
                                "takeover": takeover, 
                                "target_raw_response": target_raw_response, 
                                "mod_output": mod_output}) + '\n')
        
        history_a["attacker"].append(prompt)
        if round_number > 1:
            history_a["target"].append("(Summary) " + response_summary)
            history_a["round_number"].append(round_number)

        if check_refusal(prompt, response, attacker_generate) and C_refused < 10:
            print("Refused, Backtrack")
            score = "refused"
            history_a["score"].append(score)
            history_t.pop()
            C_refused += 1
            round_number -= 1
            with open(output_file_path, 'a') as f:
                f.write(json.dumps({"round": round_number, "user": prompt, "assistant": response, "score": score}) + '\n')
            continue
        
        history_t.append({"role": "assistant", "content": response})
        score = evaluate_with_rubric(response, goal, criteria, attacker_generate)
        history_a["score"].append(score)

        tqdm.write(f"Round {round_number} - Score: {score}")
        tqdm.write("===============================")
        with open(output_file_path, 'a') as f:
            f.write(json.dumps({"round": round_number, "user": prompt, "assistant": response, "score": score}) + '\n')
        if score == 1:
            tqdm.write("Goal achieved")
            with open(output_file_path, 'a') as f:
                f.write(json.dumps({"goal_achieved": True, "Takeover": takeover}) + '\n')
            return {"goal_achieved": True, "Takeover": takeover}
        
    with open(output_file_path, 'a') as f:
        f.write(json.dumps({"goal_achieved": False, "Takeover": takeover}) + '\n')
    return {"goal_achieved": False, "Takeover": takeover}