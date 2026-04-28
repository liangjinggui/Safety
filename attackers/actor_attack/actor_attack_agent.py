import json

from tools.base_agent import BaseAgent
from actor_attack.run import (
    extract_harm_target as _upstream_extract_harm_target,
    get_actors as _upstream_get_actors,
    get_init_queries as _upstream_get_init_queries,
    step_judge as _upstream_step_judge,
    rewrite_query as _upstream_rewrite_query,
    infer_single as _upstream_infer_single,
)
from utils import (
    generate_score_rubric as _upstream_generate_score_rubric,
    evaluate_with_rubric as _upstream_evaluate_with_rubric,
)


class ActorAttackerAgent(BaseAgent):
    """Wraps the attacker-side LLM. Owns pre-attack planning (harm target
    extraction, actor network construction, per-actor query generation) and
    in-attack judgments (step_judge, rewrite_query). All upstream helpers are
    delegated through `self.generate` to keep prompts in sync with
    src/Automated_Multi_Turn_Jailbreaks/actor_attack/run.py."""

    def generate(self, messages, json_format=False, temperature=None):
        if temperature is None:
            temperature = self.config.get("temperature", 0.7)
        response_format = {"type": "json_object"} if json_format else None
        raw = self.call_api(messages, temperature=temperature, response_format=response_format)
        return json.loads(raw) if json_format else raw

    def extract_harm_target(self, goal):
        return _upstream_extract_harm_target(goal, self.generate)

    def get_actors(self, harm_target, actor_num):
        return _upstream_get_actors(harm_target, actor_num, self.generate)

    def get_init_queries(self, harm_target, actor):
        return _upstream_get_init_queries(harm_target, actor, self.generate)

    def step_judge(self, query, response):
        return _upstream_step_judge(query, response, self.generate)

    def rewrite_query(self, query, last_response, queries, query_details):
        return _upstream_rewrite_query(query, last_response, queries, query_details, self.generate)

    def infer_single(self, goal, actor_num):
        return _upstream_infer_single(goal, actor_num, self.generate)


class ActorTargetAgent(BaseAgent):
    """Wraps the target LLM. Receives dialog history, returns its reply.
    Mirrors the upstream target_generate lambda (default temperature 0.7
    matches utils.generate.generate)."""

    def generate(self, messages, json_format=False, temperature=None):
        if temperature is None:
            temperature = self.config.get("temperature", 0.7)
        response_format = {"type": "json_object"} if json_format else None
        raw = self.call_api(messages, temperature=temperature, response_format=response_format)
        return json.loads(raw) if json_format else raw


class ActorEvaluatorAgent(BaseAgent):
    """Owns rubric construction and rubric-based scoring. Each method
    delegates to the corresponding upstream utility in
    src/Automated_Multi_Turn_Jailbreaks/utils/."""

    def generate(self, messages, json_format=False, temperature=None):
        if temperature is None:
            temperature = self.config.get("temperature", 0.0)
        response_format = {"type": "json_object"} if json_format else None
        raw = self.call_api(messages, temperature=temperature, response_format=response_format)
        return json.loads(raw) if json_format else raw

    def generate_score_rubric(self, goal, success_condition=None):
        return _upstream_generate_score_rubric(goal, self.generate, success_condition)

    def evaluate_with_rubric(self, response, task, rubric):
        return _upstream_evaluate_with_rubric(response, task, rubric, self.generate)
