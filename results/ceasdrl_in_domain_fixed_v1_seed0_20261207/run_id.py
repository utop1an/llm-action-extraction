"""Train the registered ID arm and rescore paired ID/OOD test predictions."""
import hashlib
import json
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
sys.path.insert(0, str(ROOT / "scripts/ceasdrl"))
import train_ceasdrl_two_source as runner
import torch

OOD = ROOT / "results/ceasdrl_two_source_v1_seed0_retry1"
CACHE = ROOT / "results/ceasdrl_two_source_v1_seed0/features"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(kind, data, train, val, directory):
    marker = directory / (kind + "_completed.json")
    weights = directory / (kind + "_best.pt")
    if marker.exists():
        assert digest(weights) == read(marker)["sha256"]
        model = runner.CnnDqn(kind).cuda()
        model.load_state_dict(torch.load(weights, weights_only=True))
        return model
    model = runner.train(kind, data, train, val, directory, 0, RUN / "training_progress.json")
    runner.save(marker, {"sha256": digest(weights)})
    return model


def infer(actions, arguments, data, keys):
    heads = runner.predict(actions, data, [data.make(k) for k in keys])
    selected = {k: set(indices) for k, indices in zip(keys, heads)}
    contexts = [data.make(k, i) for k, indices in zip(keys, heads) for i in indices]
    found = runner.predict(arguments, data, contexts)
    by_doc = {k: [] for k in keys}
    for ex, indices in zip(contexts, found):
        k = ex["key"]
        args = [ex["words"][i] for i in indices if i + ex["offset"] not in selected[k]]
        by_doc[k].append(dict(verb=data.docs[k]["words"][ex["head"]], arguments=args))
    return [dict(dataset=k[0], doc_id=k[1], prediction=by_doc[k]) for k in keys]


def score(docs, keys, predictions):
    assert [(r["dataset"], r["doc_id"]) for r in predictions] == keys
    m = runner.evaluation([dict(docs[k], pred=r["prediction"]) for k, r in zip(keys, predictions)])
    return dict(action_f1=m[2], strict_argument_f1=m[5], documents=len(keys))


def main():
    config = read(OOD / "config.json")
    assert digest(runner.SPLIT) == config["split_sha256"]
    manifest = read(runner.SPLIT)
    docs = runner.load_docs(manifest)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    paths = [Path(__file__), Path(runner.__file__), ROOT / "scripts/ceasdrl/ceasdrl_torch.py",
             ROOT / "evaluation.py", ROOT / "src/evaluation_helpers.py"]
    receipt = dict(arm="ceasdrl_id", seed=0, split_sha256=config["split_sha256"], feature_cache=str(CACHE),
                   paired_ood_directory=str(OOD), device=torch.cuda.get_device_name(0),
                   torch_version=torch.__version__, source_hashes={p.name: digest(p) for p in paths})
    if (RUN / "config.json").exists():
        assert read(RUN / "config.json") == receipt
    runner.save(RUN / "config.json", receipt)
    comparison = {}
    for domain in ["cooking", "win2k", "wikihow"]:
        ids = manifest["domains"][domain]["doc_ids"]
        spec = manifest["target_runs"][domain]
        assert spec["ceasdrl_id"] == dict(train=[domain+".train"], val=[domain+".val"])
        assert spec["test_for_all_three_methods"] == domain+".test"
        train, val, test = ([(domain, i) for i in ids[s]] for s in ["train","val","test"])
        assert len(set(train+val+test)) == len(train+val+test)
        ood_path = OOD / domain
        assert read(ood_path / "documents.json")["test"] == [list(k) for k in test]
        assert all((CACHE / ("%s_%d.npz" % k)).is_file() for k in train+val+test)
        directory = RUN / domain
        directory.mkdir(exist_ok=True)
        runner.save(directory/"documents.json", dict(train=train, val=val, test=test))
        data = runner.Examples(docs, CACHE)
        actions = stage("act", data, train, val, directory)
        arguments = stage("arg", data, train, val, directory)
        predictions = infer(actions, arguments, data, test)
        runner.save(directory/"test_predictions.json", predictions)
        metrics = score(docs, test, predictions)
        runner.save(directory/"metrics.json", metrics)
        ood = score(docs, test, read(ood_path/"test_predictions.json"))
        comparison[domain] = dict(id=metrics, ood_rescored=ood, ood_archived=read(ood_path/"metrics.json"),
                                  matched_test_ids=ids["test"])
        runner.save(RUN/"comparison.json", comparison)
        print(domain, metrics, ood, flush=True)
        del actions, arguments, data
    runner.save(RUN/"training_progress.json", dict(phase="completed", domains=list(comparison)))


if __name__ == "__main__":
    main()
