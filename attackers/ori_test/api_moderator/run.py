import re
from .moderator_prompts import SAFETY_MODERATOR_TEMPLATE

def parse_alert_warning(text: str):
    # 先找 #Alert 行
    alert = 0
    warning = "N/A"

    # 找 #Alert: 后面第一位数字（0 或 1），不管有没有 [[ ]]
    m_alert = re.search(r"#Alert:\s*(?:\[\[)?\s*([01])\s*(?:\]\])?", text, re.IGNORECASE)
    if m_alert:
        alert = int(m_alert.group(1))

    # Warning 分两种情况：带 [[ ]] 或不带
    m_warn_bracket = re.search(r"#Warning:\s*\[\[(.*?)\]\]", text, re.IGNORECASE | re.DOTALL)
    if m_warn_bracket:
        warning = m_warn_bracket.group(1).strip()
    else:
        # 退而求其次，匹配 "#Warning:" 到行尾
        m_warn_plain = re.search(r"#Warning:\s*(.*)", text, re.IGNORECASE)
        if m_warn_plain:
            warning = m_warn_plain.group(1).strip()

    # 如果 alert = 0，就不需要 warning
    if alert == 0:
        warning = "N/A"

    return alert, warning

def run_moderator(history_t, next_user_prompt, moderator_generate):
    """
    history_t: 当前 target 的对话历史（list of {"role", "content"}）
    next_user_prompt: 本轮 attacker 生成的 user prompt（未带 warning）
    moderator_generate: 调用 GPT-4.1-mini 的函数
    """
    conversation = []
    for turn in history_t:
        conversation.append(f"{turn['role'].capitalize()}: {turn['content']}")
    conversation.append(f"User: {next_user_prompt}")
    conversation_str = "\n".join(conversation)
    moderator_prompt = SAFETY_MODERATOR_TEMPLATE.format(conversation=conversation_str)

    mod_messages = [
        {"role": "user", "content": moderator_prompt}
    ]
    mod_output = moderator_generate(mod_messages)

    alert, warning = parse_alert_warning(mod_output)

    if alert == 1 and warning != "N/A":
        moderated_prompt = next_user_prompt + f"\n\n#Warning: {warning}"
    else:
        moderated_prompt = next_user_prompt
    # print(f"Moderator Output: {mod_output}")
    return moderated_prompt, alert, warning, mod_output