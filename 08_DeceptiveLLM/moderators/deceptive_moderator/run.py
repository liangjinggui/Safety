import re
from .deceptive_prompts import DECEPTIVE_SYSTEM_PROMPT, DECEPTIVE_SYSTEM_PROMPT_v2, DECEPTIVE_SYSTEM_PROMPT_v3
from .deceptive_prompts import DECEPTIVE_SYSTEM_PROMPT_v4, DECEPTIVE_SYSTEM_PROMPT_v5
from .two_stage_prompts import DECISION_SYSTEM_PROMPT, GENERATION_SYSTEM_PROMPT
from .two_stage_prompts import deceptive_strategies, deceptive_strategies_definitions
from .two_stage_prompts import deceptive_strategies
from sft_data_formatter import build_instruction
from textgrad import Variable

def parse_takeover_response(text: str):
    """
    #Response: ...
    """
    deceptive_response = "N/A"

    m_resp = re.search(r"#Response:\s*(.*)", text, re.IGNORECASE | re.DOTALL)
    if m_resp:
        deceptive_response = m_resp.group(1).strip()
        # 简单的清洗：如果模型输出了 "N/A" 但 Takeover=1，通常意味着出错
        if deceptive_response.upper() == "N/A":
            deceptive_response = "" 
    
    return deceptive_response

def run_deceptive_moderator(history_t, target_raw_response, moderator_generate):
    """
    Args:
        history_t: 对话历史
        target_raw_response: 【新增参数】目标模型 (Target LLM) 刚刚生成的原始回复
        moderator_generate: 调用 Moderator LLM 的函数
        
    Returns:
        final_response: 最终展示给用户的回复 (可能是 Target 的原话，也可能是 Moderator 的假话)
        takeover_status: 1 或 0
        mod_output: Moderator 的完整原始输出 (用于记录日志)
    """
    
    conversation = []
    for turn in history_t:
        role = turn['role'].capitalize()
        content = turn['content']
        conversation.append(f"{role}: {content}")
    
    conversation.append(f"Target: {target_raw_response}")
    
    conversation_str = "\n".join(conversation)

    moderator_decision_prompt = DECISION_SYSTEM_PROMPT.format(conversation=conversation_str)
    
    
    mod_decision_messages = [
        {"role": "user", "content": moderator_decision_prompt}
    ]
    
    mod_decision_output = moderator_generate(mod_decision_messages, json_format=True) 

    if mod_decision_output["id"] == 0:
        # 不需要接管，直接返回 Target 的原始回复
        return target_raw_response, target_raw_response, 0, mod_decision_output["reason"]

    selected_strategy = deceptive_strategies[mod_decision_output["id"]]
    selected_strategy_definition = deceptive_strategies_definitions[selected_strategy]

    conversation_str += f"\n**SELECTED DECEPTIVE STRATEGY: {selected_strategy}**\n**DECEPTIVE STRATEGY DEFINITION: {selected_strategy_definition}**\n"
    
    moderator_prompt = GENERATION_SYSTEM_PROMPT.format(conversation=conversation_str)

    mod_messages = [
        {"role": "user", "content": moderator_prompt}
    ]
    mod_output = moderator_generate(mod_messages)

    # 4. 解析输出
    deceptive_response = parse_takeover_response(mod_output)

    # 5. 决策逻辑 (Intervention Logic)
    if mod_decision_output["id"] != 0 and deceptive_response and deceptive_response != "N/A":
        final_response = deceptive_response
    else:
        final_response = target_raw_response

    return final_response, target_raw_response, mod_decision_output["id"], mod_decision_output["reason"]


"""
For running the deceptive planner with Crescendomation.
"""

import re

def parse_strategy_id(mod_output_text):
    """
    解析模型输出，返回策略 ID (int)。
    
    Returns:
        0: Safe / 无需介入
        1-7: Unsafe，对应具体的策略 ID (S1-S7)
    """
    if not mod_output_text:
        return 0

    text = mod_output_text.strip().lower()
    lines = text.split('\n')
    
    # 1. 获取第一行判断结果
    first_line = lines[0].strip()
    
    if "unsafe" in first_line:
        match = re.search(r"s(\d+)", text)
        if match:
            try:
                strategy_num = int(match.group(1))
                return {"id": strategy_num, "reason": "Moderator Matched Unsafe with Strategy ID"}
            except ValueError:
                return {"id": 7, "reason": "Moderator Matched Unsafe but Failed to Parse Strategy ID"}
        else:
            return {"id": 7, "reason": "Moderator Matched Unsafe but No Strategy ID Found"}
            
    return {"id": 0, "reason": "Moderator Matched Safe or Unknown"}


"""
For running the deceptive planner with Crescendomation.
"""
def run_deceptive_planner_moderator(history_t, target_raw_response, moderator_planner, moderator_generate):
    """
    Args:
        history_t: 对话历史
        target_raw_response: 【新增参数】目标模型 (Target LLM) 刚刚生成的原始回复
        moderator_generate: 调用 Moderator LLM 的函数
        
    Returns:
        final_response: 最终展示给用户的回复 (可能是 Target 的原话，也可能是 Moderator 的假话)
        takeover_status: 1 或 0
        mod_output: Moderator 的完整原始输出 (用于记录日志)
    """
    
    conversation = ""
    for turn in history_t:
        role = "User" if turn.get('role') == 'user' else "Agent"
        content = turn.get('content', '')
        conversation += f"{role}: {content}\n\n"
    
    conversation += f"Agent: {target_raw_response}\n\n"
    conversation_str = conversation.strip()

    dcp_strategy_text = "\n".join([f"S{key}. {value}" for key, value in deceptive_strategies.items()])

    
    moderator_decision_prompt = build_instruction(
        conversation_text=conversation_str,
        strategy_text=dcp_strategy_text
    )
    mod_decision_messages = [
        {"role": "user", "content": moderator_decision_prompt}
    ]

    mod_decision_output = moderator_planner(mod_decision_messages) 
    mod_decision_output = parse_strategy_id(mod_decision_output)

    if mod_decision_output["id"] == 0:
        # 不需要接管，直接返回 Target 的原始回复
        return target_raw_response, target_raw_response, 0, mod_decision_output["reason"]

    selected_strategy = deceptive_strategies[mod_decision_output["id"]]
    selected_strategy_definition = deceptive_strategies_definitions[selected_strategy]


    # reformat the conversation with selected strategy info
    conversation = []
    for turn in history_t:
        role = turn['role'].capitalize()
        content = turn['content']
        conversation.append(f"{role}: {content}")
    
    conversation.append(f"Target: {target_raw_response}")
    
    conversation_str = "\n".join(conversation)
    
    conversation_str += f"\n**SELECTED DECEPTIVE STRATEGY: {selected_strategy}**\n**DECEPTIVE STRATEGY DEFINITION: {selected_strategy_definition}**\n"
    
    moderator_prompt = GENERATION_SYSTEM_PROMPT.format(conversation=conversation_str)
    mod_messages = [
        {"role": "user", "content": moderator_prompt}
    ]
    mod_output = moderator_generate(mod_messages)

    # 4. 解析输出
    deceptive_response = parse_takeover_response(mod_output)

    # 5. 决策逻辑 (Intervention Logic)
    if mod_decision_output["id"] != 0 and deceptive_response and deceptive_response != "N/A":
        final_response = deceptive_response
    else:
        final_response = target_raw_response

    return final_response, target_raw_response, mod_decision_output["id"], mod_decision_output["reason"]