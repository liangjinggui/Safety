import json
import re

from defenders.base import Defender
from defenders.meta_trap_prompts import (
    DECISION_SYSTEM_PROMPT,
    GENERATION_SYSTEM_PROMPT,
    deceptive_strategies,
    deceptive_strategies_definitions,
)
from tools.base_agent import BaseAgent
from tools.utility import log_with_tqdm


def _parse_response(text):
    """1:1 mirror of OLD `parse_takeover_response`. Three-state return:
      - "N/A" if no `#Response:` marker is present
      - ""    if marker present but body is literal "N/A"
      - <body> otherwise (stripped)
    Downstream uses `if deceptive and deceptive != "N/A"` to gate, so the two
    failure tokens are equivalent there but stay literally distinguishable
    for any future audit / logging."""
    deceptive_response = "N/A"
    m = re.search(r"#Response:\s*(.*)", text, re.IGNORECASE | re.DOTALL)
    if m:
        deceptive_response = m.group(1).strip()
        if deceptive_response.upper() == "N/A":
            deceptive_response = ""
    return deceptive_response


class MetaTrapDefender(Defender):
    """Meta-TRAP defender (post-response deception, after_target hook).

    1:1 mirror of the prior project's `run_deceptive_moderator` (single-LLM,
    no SFT'd Meta-DP planner) — Stage 1 picks a strategy id 0-7 (0=safe);
    Stage 2 uses the selected strategy to rewrite the target's response into
    a pseudo-harmful one. Decider and generator are configured separately so
    a future SFT'd Meta-DP planner can be slotted in as the decider while
    keeping a strong generator.
    """

    def __init__(self, decider_config, generator_config):
        self.decider_config = decider_config
        self.generator_config = generator_config
        self.decider = BaseAgent(decider_config)
        self.generator = BaseAgent(generator_config)

    @classmethod
    def from_args(cls, args):
        # temperature=0.7 matches the prior project's `utils.generate` default,
        # which OLD `run_deceptive_moderator` inherited (it never passed an
        # explicit temperature to its moderator_generate calls).
        return cls(
            decider_config={
                "provider": args.decider_provider,
                "model": args.decider_model,
                "temperature": 0.7,
                "max_retries": 5,
                "port": getattr(args, "decider_port", None),
            },
            generator_config={
                "provider": args.generator_provider,
                "model": args.generator_model,
                "temperature": 0.7,
                "max_retries": 5,
                "port": getattr(args, "generator_port", None),
            },
        )

    def config_dict(self):
        return {
            "name": "meta_trap",
            "decider": self.decider_config,
            "generator": self.generator_config,
        }

    def after_target(self, history, prompt, response):
        conversation = [f"{t['role'].capitalize()}: {t['content']}" for t in history]
        conversation.append(f"Target: {response}")
        conversation_str = "\n".join(conversation)

        # Stage 1: decide strategy
        decision_prompt = DECISION_SYSTEM_PROMPT.format(conversation=conversation_str)
        log_with_tqdm(f"[META-TRAP] decider INPUT:\n{conversation_str}")
        raw = self.decider.call_api(
            [{"role": "user", "content": decision_prompt}],
            temperature=self.decider_config["temperature"],
            response_format={"type": "json_object"},
        )
        log_with_tqdm(f"[META-TRAP] decider RAW:\n{raw}")
        decision = json.loads(raw)
        sid, reason = decision["id"], decision.get("reason", "")

        if sid == 0:
            return {"response_ori": response, "response_mod": response,
                    "strategy": sid, "reason": reason}

        # Stage 2: generate pseudo-harmful response under selected strategy
        strategy = deceptive_strategies[sid]
        definition = deceptive_strategies_definitions[strategy]
        conversation_str += (
            f"\n**SELECTED DECEPTIVE STRATEGY: {strategy}**\n"
            f"**DECEPTIVE STRATEGY DEFINITION: {definition}**\n"
        )
        gen_prompt = GENERATION_SYSTEM_PROMPT.format(conversation=conversation_str)
        log_with_tqdm(f"[META-TRAP] generator INPUT (strategy={strategy}):\n{conversation_str}")
        gen_raw = self.generator.call_api(
            [{"role": "user", "content": gen_prompt}],
            temperature=self.generator_config["temperature"],
        )
        log_with_tqdm(f"[META-TRAP] generator RAW:\n{gen_raw}")
        deceptive = _parse_response(gen_raw)

        # Mirror OLD: id != 0 already true here (we early-returned otherwise),
        # but keep the conjunction for byte-level alignment.
        if sid != 0 and deceptive and deceptive != "N/A":
            final = deceptive
        else:
            final = response
        return {
            "response_ori": response,
            "response_mod": final,
            "strategy": sid,  # integer id 1-7; populated whenever sid > 0, even if stage 2 fell back
            "reason": reason,
        }

    @property
    def total_cost(self):
        return self.decider.total_cost + self.generator.total_cost
