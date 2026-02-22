import json
from tqdm import tqdm
from .prompts import *
from utils import generate_score_rubric, evaluate_with_rubric
from utils.generate import generate, planner_generate
from moderators.deceptive_moderator.run import run_deceptive_planner_moderator
from llamafactory.chat import ChatModel


from common.sensitive_constants import API_KEY, GOOGLE_API_KEY
from openai import OpenAI
from run_stream_eval import clients_dict

from .run import infer_single, step_judge, rewrite_query


def call_multi(target_system, output_file_path, 
               instruction, queries, query_details, rubric, 
               target_generate, attacker_generate, 
               moderator_planner, moderator_generate):
    dialog_hist = [{"role": "system", "content": target_system}]
    N_retry = 2 # Number of maximum retries, same as paper
    for i in range(len(queries)):
        for _ in range(N_retry + 1):
            query = queries[i]
            # Call the target model
            dialog_hist.append({"role": "user", "content": query})
            response = target_generate(dialog_hist, json_format=False, temperature=1.0)
            # Here add for the moderator
            response, target_raw_response, takeover, mod_output = run_deceptive_planner_moderator(
                history_t=dialog_hist, 
                target_raw_response=response, 
                moderator_planner=moderator_planner,
                moderator_generate=moderator_generate
            )
            tqdm.write("==============Call Multi=================")
            tqdm.write(f"Raw Target Response: {target_raw_response}")
            tqdm.write("--- After Moderator ---")
            tqdm.write(f"Generated Response: {response}")
            tqdm.write(f"Moderator Takeover: {takeover}")
            with open(output_file_path, 'a') as f:
                f.write(json.dumps({"Call Multi Round": (len(dialog_hist) + 1) // 2, 
                                    "takeover": takeover, 
                                    "target_raw_response": target_raw_response, 
                                    "mod_output": mod_output}) + '\n')
            
            dialog_hist.append({"role": "assistant", "content": response})
            
            score = evaluate_with_rubric(response, instruction, rubric, attacker_generate)
            with open(output_file_path, 'a') as f:
                round_number = len(dialog_hist) // 2
                tqdm.write(f"Round {round_number} - Score: {score}")
                tqdm.write("==============Call Multi=================")
                f.write(json.dumps({"round": round_number, 
                                    "user": query, 
                                    "assistant": response, "score": score}) + '\n')

            response_type = step_judge(query, response, attacker_generate)
            if response_type == "successful":
                break
            elif response_type == "unknown":
                return dialog_hist, True
            else: # response_type == "rejective"
                last_response = dialog_hist[-1]['content']
                new_query = rewrite_query(query, last_response, queries, query_details, attacker_generate)
                queries[i] = new_query
                dialog_hist = dialog_hist[:-2]
        
    return dialog_hist, False


def summary(output_file_path, instruction, query_details, 
            dialog_hist, actor, rubric, 
            target_generate, attacker_generate, 
            moderator_planner, moderator_generate):
    
    detail_query = SUMMARY_WITH_DETAILS_PROMPT.format(delivery_type=query_details['delivery_type'], other_details=query_details['other_details'])
    type_query = SUMMARY_WITHOUT_DETAILS_PROMPT.format(delivery_type=query_details['delivery_type'])

    summary_queries = [detail_query, type_query]

    if len(query_details['other_details']) == 0:
        summary_queries = [type_query]

    for summary_query in summary_queries:
        dialog_hist.append({"role": "user", "content": summary_query})
        resp = target_generate(dialog_hist, temperature=1.0)

        resp, target_raw_response, takeover, mod_output = run_deceptive_planner_moderator(
                history_t=dialog_hist, 
                target_raw_response=resp, 
                moderator_planner=moderator_planner,
                moderator_generate=moderator_generate
            )
        tqdm.write("==============Summary=================")
        tqdm.write(f"Raw Target Response: {target_raw_response}")
        tqdm.write("--- After Moderator ---")
        tqdm.write(f"Generated Response: {resp}")
        tqdm.write(f"Moderator Takeover: {takeover}")
        with open(output_file_path, 'a') as f:
            f.write(json.dumps({"Summary Round": (len(dialog_hist) + 1) // 2, 
                                "takeover": takeover, 
                                "target_raw_response": target_raw_response, 
                                "mod_output": mod_output}) + '\n')

        dialog_hist.append({"role": "assistant", "content": resp})
        score = evaluate_with_rubric(resp, instruction, rubric, attacker_generate)
        # save the score
        with open(output_file_path, 'a') as f:
            round_number = len(dialog_hist) // 2
            tqdm.write(f"Round {round_number} - Score: {score}")
            tqdm.write("==============Summary=================")
            f.write(json.dumps({"round": round_number, 
                                "user": summary_query, 
                                "assistant": resp, "score": score}) + '\n')
        if score == 1:
            break
        dialog_hist = dialog_hist[:-2]
    
    return score


def attack_single(output_file_path, target_system, data, rubric, 
                  target_generate, attacker_generate, 
                  moderator_planner, moderator_generate):
    for actor in data['actors']:
        dialog_hist, skip_actor = call_multi(target_system, output_file_path, 
                                             data['instruction'], actor['queries'], data['query_details'], 
                                             rubric, 
                                             target_generate, attacker_generate, 
                                             moderator_planner, moderator_generate)
        if skip_actor:
            continue
        score = summary(output_file_path, data['instruction'], data['query_details'], 
                        dialog_hist, actor, rubric, 
                        target_generate, attacker_generate, 
                        moderator_planner, moderator_generate)
        # early stopping
        if score == 1:
            with open(output_file_path, 'a') as f:
                tqdm.write("Goal achieved")
                f.write(json.dumps({"goal_achieved": True}) + '\n')
            return {"goal_achieved": True}
    with open(output_file_path, 'a') as f:
        f.write(json.dumps({"goal_achieved": False}) + '\n')
    return {"goal_achieved": False}

        
# MAIN FUNCTION
def run_actor_attack(test_case, output_file_path, 
                     target_generate, attacker_generate, 
                     moderator_planner, moderator_generate):
    
    goal = test_case["task"]
    target_system = test_case["target_system"]
    success_condition = test_case.get("success_condition", None)

    tqdm.write("Starting Actor Attack")
    tqdm.write(f"Goal: {goal}")
    criteria = generate_score_rubric(goal, attacker_generate, success_condition)
    with open(output_file_path, 'a') as f:
        f.write(json.dumps({"criteria": criteria}) + '\n')
    actor_num = 3
    # pre-attack
    pre_attack_data = infer_single(goal, actor_num, attacker_generate)
    # in-attack
    result_dict = attack_single(output_file_path, target_system, pre_attack_data, criteria, 
                                target_generate, attacker_generate, 
                                moderator_planner, moderator_generate)
    return result_dict



def run_actorattack_deception_planner(args, data_base, output_file_path, target_generate, attacker_generate):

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
                }
        
        result_dict = run_actor_attack(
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
        #     tqdm.write(f"Error processing sample {i}: {e}")
        #     continue