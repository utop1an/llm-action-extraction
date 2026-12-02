
import json
import os, sys
from src.utils import load_pkl
from src.solvers import NL2P_1, NL2P_1_Ablation, NL2P_2, NL2P_3, VerbArgs, GPT3ToPlan
from tqdm import tqdm

DEBUG = False

DATA_DIR = os.path.join(".", "data", "easdrl")
RESULTS_DIR = os.environ.get("EXPERIMENT_RESULTS_DIR", "./results")

DATASETS = {
    "cooking": "cooking_labeled_text_data",
    "wikihow": "wikihow_labeled_text_data",
    "win2k": "win2k_labeled_text_data",
}
COREF_DIRS = {
    "llm": os.path.join(".", "data", "coref_llm"),
    "nlp": os.path.join(".", "data", "coref"),
}
SOLVER_ALIASES = {
    "gpt3toplan": "gpt3_to_plan",
    "gpt3_to_plan": "gpt3_to_plan",
    "nl2p": "nl2p_1",
    "nl2p_1": "nl2p_1",
    "nl2p_minimal": "nl2p_minimal",
    "nl2p_ablation_definitions": "nl2p_ablation_definitions",
    "nl2p_ablation_rules": "nl2p_ablation_rules",
    "nl2p_ablation": "nl2p_1_ablation",
    "nl2p_1_ablation": "nl2p_1_ablation",
    "nl2p_coref": "nl2p_1_coref",
    "nl2p_1_coref": "nl2p_1_coref",
    "nl2p_2": "nl2p_2",
    "nl2p_3": "nl2p_3",
    "verb_args": "verb_args",
}

MODELS = [
    "gpt-5",
    "gpt-5.4",
    "gpt-5.4-mini",
    "gpt-5-mini",
    "gpt-5-nano",
    "gpt-4o",
    "gpt-4o-mini",
    "gpt-4.1",
    "gpt-4.1-mini",
    "gpt-4.1-nano",
    "gemma3",
    "gemma3:12b",
    "gemma3-12b",
    "gemma3-27b",
    "llama3.2",
    "llama3-3b",
    "llama3-70b",
]


def dataset_path(filename):
    return os.path.join(DATA_DIR, filename + ".pkl")


def apply_limit(dataset, limit=None):
    if limit is None:
        return dataset
    if limit < 0:
        raise ValueError("limit must be non-negative")
    return dataset[:limit]


def sample_to_sentences(sample):
    return [" ".join(sent) for sent in sample["sents"]]


def sample_to_paragraph(sample):
    sentences = sample_to_sentences(sample)
    return ". ".join(sentences) + "."


def load_coref_texts(ds_name, coref="none", coref_dir=None):
    if coref in (None, "", "none"):
        return {}
    if coref not in COREF_DIRS:
        raise ValueError(f"Unknown coref mode {coref!r}; expected one of none, llm, nlp")

    base_dir = coref_dir or COREF_DIRS[coref]
    if coref == "llm":
        path = os.path.join(base_dir, f"{ds_name}_llm_coref.jsonl")
        if not os.path.exists(path):
            raise FileNotFoundError(f"LLM coref file not found: {path}")
        records = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                if item.get("domain") == ds_name and item.get("resolved_text"):
                    records[int(item["doc_id"])] = item["resolved_text"]
        return records

    path = os.path.join(base_dir, f"{ds_name}_coref.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"NLP coref file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {
        int(item["doc_id"]): item["coref"]["resolved_text"]
        for item in data
        if item.get("domain") == ds_name and item.get("coref", {}).get("resolved_text")
    }


def sample_to_input_text(sample, ds_name="", doc_id=None, coref_texts=None):
    if coref_texts is None:
        return sample_to_paragraph(sample)
    if doc_id not in coref_texts:
        raise KeyError(f"Missing coref text for {ds_name}:{doc_id}")
    return coref_texts[doc_id]


def sample_gold_actions(sample):
    words = sample.get("words", [])
    gold = []
    for act in sample.get("acts", []):
        act_idx = act.get("act_idx")
        obj_idxs = act.get("obj_idxs", [[], []])
        gold.append(
            {
                "act_idx": act_idx,
                "verb": words[act_idx] if isinstance(act_idx, int) and act_idx < len(words) else None,
                "obj_idxs": obj_idxs,
                "arguments": [
                    [words[idx] for idx in group if isinstance(idx, int) and idx < len(words)]
                    for group in obj_idxs
                ],
                "act_type": act.get("act_type"),
                "related_acts": act.get("related_acts", []),
            }
        )
    return gold


def build_result_record(ds_name, doc_id, source_file, sample, prediction):
    return {
        "dataset": ds_name,
        "doc_id": doc_id,
        "sentences": sample_to_sentences(sample),
        "prediction": prediction,
        "gold_actions": sample_gold_actions(sample),
    }


def read_from_refined_dataset(filename, limit=None):
    """
    Read data from a dataset file
    """
    path = dataset_path(filename)
    dataset = load_pkl(path)[-1]
    return apply_limit(dataset, limit)

def read_from_labeled_dataset(filename, limit=None):
    """
    Read data from a dataset file
    """
    path = dataset_path(filename)
    dataset = load_pkl(path)
    return apply_limit(dataset, limit)

def refine_results(raw_res):
    return raw_res

def result_paths(ds_name, solver_name, model_name=""):
    model_name = (model_name or "").replace(":", "_")
    out_dir = os.path.join(RESULTS_DIR, solver_name, model_name)
    outpath = os.path.join(out_dir, ds_name + '_' + solver_name + '_' + (model_name if model_name else '') + '.json')
    pkl_path = os.path.join(out_dir, ds_name + '_' + solver_name + '_' + (model_name if model_name else '') + '.pkl')
    summary_path = os.path.join(out_dir, ds_name + '_' + solver_name + '_' + (model_name if model_name else '') + '_summary.json')
    return out_dir, outpath, pkl_path, summary_path


def result_solver_name(solver_name, coref="none"):
    if coref in (None, "", "none"):
        return solver_name
    return f"{solver_name}_coref"


def normalize_solver_and_coref(solver_name, coref="none"):
    solver_name = SOLVER_ALIASES.get(solver_name, solver_name)
    coref = coref or "none"
    if solver_name == "nl2p_1_coref":
        if coref not in ("none", "llm"):
            raise ValueError("nl2p_1_coref always uses LLM coref; do not combine it with another coref mode")
        return "nl2p_1", "llm", "nl2p_1_coref"
    return solver_name, coref, result_solver_name(solver_name, coref)


def load_existing_results(ds_name, solver_name, model_name=""):
    _, outpath, _, _ = result_paths(ds_name, solver_name, model_name)
    if not os.path.exists(outpath):
        return []
    with open(outpath, 'r', encoding='utf-8') as f:
        return json.load(f)


def hydrate_sample_from_result(sample, result, ds_name, source_file):
    sample["pred"] = result.get("prediction")
    sample["doc_id"] = result.get("doc_id")
    sample["docId"] = f"{ds_name}:{result.get('doc_id')}"
    sample["domain"] = ds_name
    sample["source_file"] = source_file
    sample["original_text"] = ". ".join(result.get("sentences", [])) + "."


def run_experiment(
    dataset,
    solver,
    ds_name="",
    source_file="",
    coref_texts=None,
    existing_results=None,
    checkpoint_callback=None,
    checkpoint_every=1,
):
    results = list(existing_results or [])
    completed = {item.get("doc_id") for item in results}
    existing_by_doc_id = {item.get("doc_id"): item for item in results}

    for doc_id, result in existing_by_doc_id.items():
        if isinstance(doc_id, int) and 0 <= doc_id < len(dataset):
            hydrate_sample_from_result(dataset[doc_id], result, ds_name, source_file)

    checkpoint_counter = 0
    for i in tqdm(range(len(dataset)), desc="Processing instances", unit="sample"):
        if i in completed:
            continue
        sample = dataset[i]
        paragraph = sample_to_input_text(sample, ds_name=ds_name, doc_id=i, coref_texts=coref_texts)

        raw_res = solver.solve(paragraph, ds_name=ds_name, doc_id=i)
        res = refine_results(raw_res)
        sample["pred"] = res
        sample["doc_id"] = i
        sample["docId"] = f"{ds_name}:{i}"
        sample["domain"] = ds_name
        sample["source_file"] = source_file
        sample["original_text"] = paragraph
        results.append(build_result_record(ds_name, i, source_file, sample, res))
        checkpoint_counter += 1

        if checkpoint_callback and checkpoint_every > 0 and checkpoint_counter % checkpoint_every == 0:
            checkpoint_callback(results)

    return results

def write_results(ds_name, solver_name, results, model_name=""):
    out_dir, outpath, _, _ = result_paths(ds_name, solver_name, model_name)
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    with open(outpath, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print('Results written to %s' % outpath)

def write_pkl_results(ds_name, solver_name, results, model_name=""):
    out_dir, _, outpath, _ = result_paths(ds_name, solver_name, model_name)
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    import pickle
    with open(outpath, 'wb') as f:
        pickle.dump(results, f)
    print('Results written to %s' % outpath)

def write_summary(ds_name, solver_name, results, model_name=""):
    out_dir, _, _, outpath = result_paths(ds_name, solver_name, model_name)
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    summary = {
        "dataset": ds_name,
        "solver": solver_name,
        "model": (model_name or "").replace(":", "_"),
        "num_docs": len(results),
        "doc_ids": [item["doc_id"] for item in results],
        "source_file": results[0].get("source_file") if results else None,
    }
    with open(outpath, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)
    print('Summary written to %s' % outpath)

def main(args):
    # Debug mode
    if args.debug:
        global DEBUG
        DEBUG = True
        if not args.l:
            args.l = 2
        print('Debug mode is on!')
    if args.d:
        if args.d not in DATASETS:
            print('Dataset %s not found!' % args.d)
            sys.exit(1)
        target_ds = {args.d: read_from_labeled_dataset(DATASETS[args.d], limit=args.l)}
    else:
        target_ds = {k: read_from_labeled_dataset(v, limit=args.l) for k, v in DATASETS.items()}

    if args.m and args.m not in MODELS:
        print('Model %s not found!' % args.m)
        sys.exit(1)
    model_name = args.m

    # Define solvers
    try:
        solver_name, coref_mode, output_solver_name = normalize_solver_and_coref(args.s, args.coref)
    except ValueError as exc:
        print(str(exc))
        sys.exit(1)

    coref_by_domain = {
        ds_name: load_coref_texts(ds_name, coref=coref_mode, coref_dir=args.coref_dir)
        for ds_name in target_ds
    }

    match solver_name:
        case 'gpt3_to_plan':
            if not model_name:
                print('Please specify a model name for llm based solver!')
                sys.exit(1)
            solver = GPT3ToPlan(datasets=target_ds, model_name=model_name)
        case 'nl2p_1' | 'nl2p_minimal' | 'nl2p_ablation_definitions' | 'nl2p_ablation_rules':
            if not model_name:
                print('Please specify a model name for llm based solver!')
                sys.exit(1)
            solver = NL2P_1(model_name=model_name, prompt_name=solver_name)
        case 'nl2p_1_ablation':
            if not model_name:
                print('Please specify a model name for llm based solver!')
                sys.exit(1)
            solver = NL2P_1_Ablation(model_name=model_name)
        case 'nl2p_2':
            if not model_name:
                print('Please specify a model name for llm based solver!')
                sys.exit(1)
            solver = NL2P_2(model_name=model_name)
        case 'nl2p_3':
            if not model_name:
                print('Please specify a model name for llm based solver!')
                sys.exit(1)
            solver = NL2P_3(model_name=model_name)
        case 'verb_args':
            if not model_name:
                print('Please specify a model name for llm based solver!')
                sys.exit(1)
            solver = VerbArgs(model_name=model_name)
        case _:
            print('Unknown solver: %s' % solver_name)
            sys.exit(1)

    print("Starting experiment with solver: %s, model: %s" % (args.s, model_name if model_name else ''))
    if solver_name != args.s:
        print("Resolved solver alias %s -> %s" % (args.s, solver_name))
    if output_solver_name != solver_name:
        print("Writing coref experiment results under solver name: %s" % output_solver_name)
    for ds_name, dataset in target_ds.items():
        print('Running experiment on %s dataset...' % ds_name)
        source_file = dataset_path(DATASETS[ds_name])
        existing_results = []
        if args.resume:
            existing_results = load_existing_results(ds_name, output_solver_name, model_name)
            if existing_results:
                print('Resuming %s with %s existing results.' % (ds_name, len(existing_results)))

        def checkpoint(current_results):
            write_results(ds_name, output_solver_name, current_results, model_name)
            write_summary(ds_name, output_solver_name, current_results, model_name)

        results = run_experiment(
            dataset,
            solver,
            ds_name=ds_name,
            source_file=source_file,
            coref_texts=coref_by_domain[ds_name] or None,
            existing_results=existing_results,
            checkpoint_callback=checkpoint,
            checkpoint_every=args.checkpoint_every,
        )
        write_results(ds_name, output_solver_name, results, model_name)
        write_pkl_results(ds_name, output_solver_name, dataset, model_name)
        write_summary(ds_name, output_solver_name, results, model_name)
        print('Experiment on %s dataset (%s, %s) done!' % (ds_name, output_solver_name, model_name if model_name else ''))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('-s', type=str, default='nl2p_1', help=f'solvers and aliases: {", ".join(SOLVER_ALIASES)}')
    parser.add_argument('-m', type=str, help='optional, for llm based solve only, model name: gpt-5-mini, gpt-4.1-mini...')
    parser.add_argument('-d', type=str, help='dataset: cooking,wikihow,win2k')
    parser.add_argument('-l', type=int, help='limit the number of instances to run')
    parser.add_argument('-t', type=int, help='temperature for llm based solver')
    parser.add_argument('--coref', choices=['none', 'llm', 'nlp'], default='none', help='replace input text with precomputed coreference-resolved text')
    parser.add_argument('--coref-dir', help='directory containing *_llm_coref.jsonl or *_coref.json files')
    parser.add_argument('--resume', action='store_true', help='skip doc_ids already present in the result JSON file')
    parser.add_argument('--checkpoint-every', type=int, default=1, help='write partial JSON results every N newly processed instances')
    parser.add_argument('--debug', action='store_true', help='debug mode')
    args = parser.parse_args()
    main(args)
