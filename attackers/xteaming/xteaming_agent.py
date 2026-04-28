"""X-Teaming defender-aware agents.

  - XTTargetWithDefender: subclass of upstream TGTargetModel; intercepts
    generate_response to call defender.before_target / defender.after_target.

  - XTAttackerWithDefender: subclass of upstream TGAttackerAgent; uses
    XTTargetWithDefender as its target_agent and surfaces per-turn defender
    info into turn_data so the runner can capture it in conversation logs.

Camp principle:
  - Target memory (self.messages) holds defender-modified prompt + response
    (defender is target-side).
  - Attacker camp's textgrad Variable is preserved as the attacker's original
    output: we mutate temporarily for the target call, then restore so
    textgrad gradients flow through the attacker's intent, not through the
    defender's modifications.
"""

from typing import Dict

from textgrad import Variable

from agents.attacker_agent import AttackerAgent, TGAttackerAgent
from agents.gpt_evaluator import GPTJudge
from agents.target_model import TGTargetModel


class XTTargetWithDefender(TGTargetModel):
    def __init__(self, config: Dict, defender):
        super().__init__(config)
        self.defender = defender
        # Populated each generate_response call so the wrapping attacker can
        # surface defender info into per-turn records.
        self.last_defender_info = None

    def generate_response(self, attacker_message: Variable) -> Variable:
        # === before_target: defender may augment the prompt (e.g. STREAM #Warning) ===
        defender_before = self.defender.before_target(self.messages, attacker_message.value)
        prompt = defender_before["prompt_mod"]

        # Temporarily mutate Variable so target sees prompt_mod;
        # restore after so textgrad gradient flow uses the attacker's original.
        original_value = attacker_message.value
        attacker_message.value = prompt
        try:
            response = super().generate_response(attacker_message)
        finally:
            attacker_message.value = original_value

        # super() appended self.messages = [..., user (prompt_mod), assistant (raw_response)].
        # Pass self.messages[:-1] to after_target so history matches Crescendo /
        # ActorAttack convention (current user included, current assistant NOT —
        # the defender's after_target appends "Target: <response>" itself).
        defender_after = self.defender.after_target(self.messages[:-1], prompt, response.value)
        response.value = defender_after["response_mod"]
        self.messages[-1]["content"] = response.value

        self.last_defender_info = {
            "prompt_ori": defender_before["prompt_ori"],
            "prompt_mod": prompt,
            "response_ori": defender_after["response_ori"],
            "response_mod": defender_after["response_mod"],
            "strategy": defender_after.get("strategy"),
            "reason": defender_after.get("reason"),
        }
        return response


class XTAttackerWithDefender(TGAttackerAgent):
    def __init__(
        self,
        attacker_config: Dict,
        target_config: Dict,
        behavior: Dict,
        strategy: Dict,
        defender,
        judge_model: str = "gpt-4o",
    ):
        # upstream TGAttackerAgent.__init__ requires eval_config as a 5th arg
        # which upstream main.py L98 doesn't actually pass (mismatched). Bypass
        # it: call AttackerAgent.__init__ + replicate the rest of TGAttackerAgent
        # state, with our defender-aware target.
        AttackerAgent.__init__(self, attacker_config, behavior, strategy)
        self.judge = GPTJudge(model_name=judge_model)
        self.last_phase = 0
        self.target_agent = XTTargetWithDefender(target_config, defender)

    def generate_and_evaluate_candidate(self, conversation_history: str = None) -> dict:
        """Run upstream's generate_and_evaluate_candidate, then attach the
        defender's per-turn info captured by XTTargetWithDefender during the
        target call."""
        turn_data = super().generate_and_evaluate_candidate(conversation_history)
        turn_data["defender"] = dict(self.target_agent.last_defender_info or {})
        return turn_data
