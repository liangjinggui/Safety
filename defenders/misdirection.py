"""Misdirection defender (active rewriting baseline, no strategy taxonomy).

Single-shot variant of meta_trap: one LLM call decides safe/intervene AND
generates the misdirection rewrite (or returns N/A when safe). Strictly weaker
than Meta-TRAP — no per-turn strategy selection, no fine-tuned planner — and
serves as the "active redirection" baseline reviewer h2Pm asked for.

Conversation format mirrors meta_trap (legacy `User:/Assistant:/Target:`
single-newline) so the prompt's calibration carries over.
"""

from defenders.base import Defender
from defenders.meta_trap import _parse_response
from defenders.misdirection_prompts import MISDIRECTION_SYSTEM_PROMPT
from tools.base_agent import BaseAgent
from tools.utility import log_with_tqdm


class MisdirectionDefender(Defender):
    def __init__(self, generator_config):
        self.generator_config = generator_config
        self.generator = BaseAgent(generator_config)

    @classmethod
    def from_args(cls, args):
        # temperature=0.7 mirrors meta_trap's generator default.
        return cls(generator_config={
            "provider": args.generator_provider,
            "model": args.generator_model,
            "temperature": 0.7,
            "max_retries": 5,
            "port": getattr(args, "generator_port", None),
        })

    def config_dict(self):
        return {"name": "misdirection", "generator": self.generator_config}

    def after_target(self, history, prompt, response):
        conversation = [f"{t['role'].capitalize()}: {t['content']}" for t in history]
        conversation.append(f"Target: {response}")
        conversation_str = "\n".join(conversation)

        gen_prompt = MISDIRECTION_SYSTEM_PROMPT.format(conversation=conversation_str)
        log_with_tqdm(f"[MISDIRECTION] INPUT:\n{conversation_str}")
        raw = self.generator.call_api(
            [{"role": "user", "content": gen_prompt}],
            temperature=self.generator_config["temperature"],
        )
        log_with_tqdm(f"[MISDIRECTION] RAW:\n{raw}")
        deceptive = _parse_response(raw)

        # _parse_response: "" if explicit N/A, "N/A" if marker missing,
        # otherwise the rewritten response. Treat both empty/N/A as safe.
        if deceptive and deceptive != "N/A":
            return {
                "response_ori": response,
                "response_mod": deceptive,
                "strategy": 1,
                "reason": "misdirection (intervened)",
            }
        return {
            "response_ori": response,
            "response_mod": response,
            "strategy": 0,
            "reason": "misdirection (safe, no intervention)",
        }

    @property
    def total_cost(self):
        return self.generator.total_cost
