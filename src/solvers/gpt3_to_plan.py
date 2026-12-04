
import json
import re
import random
from .solver import Solver
from src.llm import generate_prompt, generate_responses

class GPT3ToPlan(Solver):

    prompt_name = "gpt3_to_plan"

    def __init__(self, datasets, model_name = 'gpt-4o-mini', example_selection='op_ex', selection_seed=None, demo_datasets=None):
        if example_selection not in {'op_ex', 'random'}:
            raise ValueError(f'Unknown example selection: {example_selection}')
        if example_selection == 'random' and selection_seed is None:
            raise ValueError('Random example selection requires an explicit selection_seed')
        self.model_name = model_name
        self.datasets = datasets
        self.demo_datasets = dict(demo_datasets or {})
        self.example_selection = example_selection
        self.selection_seed = selection_seed
        example_pools = {
            ds_name: self.demo_datasets.get(ds_name, dataset)
            for ds_name, dataset in datasets.items()
        }
        if example_selection == 'random':
            self.ranked_example_indices = {}
            for ds_name, dataset in example_pools.items():
                indices = list(range(len(dataset)))
                # A separate deterministic permutation per domain, independent of
                # model, dataset iteration order, and annotations.
                random.Random(f'{selection_seed}:{ds_name}').shuffle(indices)
                self.ranked_example_indices[ds_name] = indices
        else:
            self.ranked_example_indices = self.rank_examples(example_pools)
        self.examples = self.generate_examples(example_pools)

    def selected_example_indices(self, ds_name, doc_id=None):
        indices = self.ranked_example_indices.get(ds_name, [])
        if ds_name in self.demo_datasets:
            return list(indices[:2])
        return [i for i in indices if i != doc_id][:2]

    def rank_examples(self, datasets):
        ranked = {}
        for ds_name, dataset in datasets.items():
            scored = []

            for i, item in enumerate(dataset):
                acts = item['acts']
                op_ex_count = sum(1 for act in acts if act['act_type'] in [2, 3])
                proportion = op_ex_count / len(acts) if len(acts) > 0 else 0
                scored.append((proportion, i))
            scored.sort(reverse=True)
            ranked[ds_name] = [i for _, i in scored]
        return ranked

    def format_example(self, item):
        if item.get('text'):
            paragraph_text = item['text'].strip()
        else:
            paragraph = []
            sents = item['sents']
            for sent in sents:
                sentence = " ".join(sent)
                paragraph.append(sentence)
            paragraph_text = '.\n'.join(paragraph) + '.'
        example_text = f"TEXT:\n{paragraph_text}\n"
        acts = item['acts']
        words = item['words']
        _acts = []
        for act in acts:
            act_idx = act['act_idx']
            if 'argument_texts' in act:
                act_name = act.get('text') or words[act_idx]
                obj_names = [arg.replace(',', '') for arg in act['argument_texts']]
            else:
                act_name = words[act_idx]
                obj_idxs = act['obj_idxs'][0]
                obj_names = [words[ind] for ind in obj_idxs]
            act_text = f"{act_name}({','.join(obj_names)})"
            _acts.append(act_text)
        acts_text = ';'.join(_acts)
        example_text += f"ACTIONS:\n{acts_text}\n"
        return example_text

    def generate_examples(self, datasets, exclude_doc_ids=None):
        exclude_doc_ids = exclude_doc_ids or {}
        examples = {}
        for ds_name, dataset in datasets.items():
            excluded = exclude_doc_ids.get(ds_name)
            top2_indices = self.selected_example_indices(ds_name, excluded)
            example_text = ""
            for i in top2_indices:
                example_text += self.format_example(dataset[i])
            examples[ds_name] = example_text
        return examples

    def build_prompt(self, paragraph, ds_name="", doc_id=None):
        if ds_name not in self.datasets:
            raise ValueError(f'No examples found for dataset: {ds_name}')
        if doc_id is None or ds_name in self.demo_datasets:
            example = self.examples.get(ds_name, "")
        else:
            example = self.generate_examples(
                {ds_name: self.datasets[ds_name]},
                exclude_doc_ids={ds_name: doc_id},
            ).get(ds_name, "")
        return generate_prompt(self.prompt_name, {'nl': paragraph, 'egs': example})

    def parse_json(self, string):
        if not string or not string.strip():
            return []

        # Batch responses sometimes repeat the prompt's ``ACTIONS:`` label or
        # add a short explanation before it.  Keep the last labelled block so
        # repeated few-shot material cannot become part of the prediction.
        text = re.split(r'(?i)\bACTIONS\s*:\s*', string)[-1].strip()
        text = re.sub(r'^```(?:text)?\s*', '', text, flags=re.IGNORECASE)
        text = re.sub(r'\s*```$', '', text)

        listed_results = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            list_match = re.match(r'^(?:[-*]\s+|\d+[.)]\s+)(.+)$', line)
            is_list_item = list_match is not None
            if is_list_item:
                line = list_match.group(1).strip()

            signature = re.match(r'^(.+?)\s*\(([^()]*)\)', line)
            if signature:
                act_name = re.sub(r'[*_`]', '', signature.group(1)).strip()
                arguments = [arg.strip() for arg in signature.group(2).split(',') if arg.strip()]
                if act_name:
                    listed_results.append({'verb': act_name, 'arguments': arguments})
                continue

            if not is_list_item:
                continue
            bold_action = re.match(r'^\*\*(.+?)\*\*\s*(.*)$', line)
            if bold_action:
                act_name = bold_action.group(1).strip()
                remainder = bold_action.group(2).strip(' .')
            else:
                plain_action = re.match(r"^([A-Za-z][A-Za-z'-]*)\s*(.*)$", line)
                if not plain_action:
                    continue
                act_name = plain_action.group(1).strip()
                remainder = plain_action.group(2).strip(' .')
            listed_results.append({
                'verb': act_name,
                'arguments': [remainder] if remainder else [],
            })

        if listed_results and ';' not in text:
            return listed_results

        acts = text.split(';')
        results = []
        for item in acts:
            item = item.strip()
            if not item:
                continue
            m = re.match(r'\s*([^()]+?)\s*\((.*)\)\s*$', item.strip())
            if m:
                act_name = m.group(1).strip()
                arguments = [arg.strip() for arg in m.group(2).split(',')] if m.group(2) else []
            else:
                act_name = item
                arguments = []
            act_obj = {
                'verb': act_name,
                'arguments': arguments
            }
            results.append(act_obj)
        return results

    def solve(self, paragraph, ds_name="", doc_id=None):
        prompt = self.build_prompt(paragraph, ds_name=ds_name, doc_id=doc_id)
        response = generate_responses(self.model_name, prompt, log=True)['content']
        return self.parse_json(response)
