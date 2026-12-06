from .solver import Solver
from src.llm import generate_prompt, generate_responses
from src.utils import flatten_action_predictions
import json
import re
import os

class NL2P_1(Solver):

    prompt_name = "nl2p_1"
    log_prefix = "nl2p_1"

    def __init__(self, model_name, *, prompt_name=None):
        self.model_name = model_name
        if prompt_name is not None:
            self.prompt_name = prompt_name
            self.log_prefix = prompt_name

    def log(self, step, result):
        log_dir = os.environ.get('EXPERIMENT_LOGS_DIR', './logs')
        os.makedirs(log_dir, exist_ok=True)
        log_file_name = os.path.join(log_dir, '%s_%s.jsonl' % (self.log_prefix, step))
        with open(log_file_name, 'a', encoding='utf-8') as f:
            f.write(json.dumps(result) + '\n')
        

    def solve(self, paragraph, ds_name="", **kwargs):
        verb_args = self.get_verb_args(paragraph)
        return verb_args

    def parse_json(self, string):
        try:
            m = re.search(r"```(?:json|jsonc)?\s*([\s\S]*?)\s*```", string, re.I)
            payload = m.group(1).strip() if m else string
            return flatten_action_predictions(json.loads(payload))
        except json.JSONDecodeError as e:
            print("JSONDecodeError:", e)
            return None

    def get_verb_args(self, paragraph):
        prompt = generate_prompt(self.prompt_name, {'nl': paragraph})
        response = generate_responses(self.model_name, prompt, temperature=0, log=True)['content']
        obj = self.parse_json(response)
        self.log(self.prompt_name, json.dumps(obj))
        return obj


class NL2P_1_Ablation(NL2P_1):
    prompt_name = "nl2p_1_ablation"
    log_prefix = "nl2p_1_ablation"


class NL2P_Minimal(NL2P_1):
    prompt_name = "nl2p_minimal"
    log_prefix = "nl2p_minimal"
    


class NL2P_WithoutDefinitions(NL2P_1):
    prompt_name = "nl2p_ablation_definitions"
    log_prefix = prompt_name


class NL2P_WithoutRules(NL2P_1):
    prompt_name = "nl2p_ablation_rules"
    log_prefix = prompt_name
