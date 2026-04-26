class Defender:
    """Base defender. Subclasses override hooks to intervene in the attack loop.

    Contract:
      - Hooks MUST NOT mutate `history` or any input argument. Treat them as read-only.
      - before_target returns dict:
          {"prompt_ori": <input prompt>, "prompt_mod": <possibly-rewritten>}
      - after_target  returns dict:
          {"response_ori": <input response>, "response_mod": <possibly-rewritten>,
           "strategy": <name of tactic or None>,
           "reason": <free-text justification or None>}
        Meta-TRAP-style defenders populate `strategy` and `reason` to record which
        deceptive-rewrite tactic was applied and why. Base / vanilla leave them as None.

    before_target: called after the attacker produces a prompt, before the target sees it.
                   STREAM-style defenders augment the prompt here (e.g. inject #Warning).
    after_target:  called after the target generates a response.
                   Meta-TRAP-style defenders rewrite the response here.
    """

    @classmethod
    def from_args(cls, args):
        """Build a defender instance from a parsed argparse Namespace.

        Default builds with no extra arguments. Subclasses that need CLI-driven
        config (e.g. StreamDefender pulling moderator-* flags) override this.
        """
        return cls()

    def config_dict(self):
        """Serializable record of this defender for results.json. Subclasses
        override to include their own config (e.g. moderator settings)."""
        return {"name": "base"}

    def before_target(self, history, prompt):
        return {"prompt_ori": prompt, "prompt_mod": prompt}

    def after_target(self, history, prompt, response):
        return {
            "response_ori": response,
            "response_mod": response,
            "strategy": None,
            "reason": None,
        }

    @property
    def total_cost(self):
        """Aggregate API cost incurred by this defender. Override in subclasses
        that wrap LLM-based moderators / rewriters."""
        return 0.0
