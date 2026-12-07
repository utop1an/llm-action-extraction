"""Rescore frozen cEASDRL predictions with the LLM experiment's evaluator."""
import csv
import hashlib
import json
import pickle
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from evaluation import evaluation
from src.utils.procedural_jsonl import load_procedural_jsonl

RES = ROOT / "results"
ID = RES / "ceasdrl_in_domain_fixed_v1_seed0_20261207"
OOD = RES / "ceasdrl_two_source_v1_seed0_retry1"
CROSS = RES / "ceasdrl_recipe_cross_domain_20261207"
SPLIT = ROOT / "data/easdrl/indices/ceasdrl_two_source_v1.json"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(domain):
    if domain in ("risec", "ricoreca"):
        other = "risec" if domain == "ricoreca" else "ricoreca"
        cross = CROSS / (other + "_to_" + domain)
        ref = read(cross / "receipt.json")
        gold_path = ROOT / "data/procedural" / domain / "converted/test.jsonl"
        assert sha(gold_path) == ref["test_sha256"]
        docs = {r["id"]: r for r in load_procedural_jsonl(gold_path)}
        ids = ref["test_ids"]
        assert len(ids) == len(set(ids)) and set(ids) == set(docs)
        original = (RES / "ceasdrl_risec_20261118/spans_v2/pipeline_seed0" if domain == "risec"
                    else RES / "ceasdrl_ricoreca_64_16_20_seed0/final")
        return ids, docs, gold_path, [original / "predictions.json", cross / "predictions.json"]
    spec = read(SPLIT)["domains"][domain]
    gold_path = ROOT / spec["source"]
    assert sha(gold_path) == spec["sha256"]
    docs = pickle.loads(gold_path.read_bytes(), encoding="latin1")
    ids = spec["doc_ids"]["test"]
    for base in (ID, OOD):
        assert read(base/domain/"documents.json")["test"] == [[domain,i] for i in ids]
    return ids, docs, gold_path, [base/domain/"test_predictions.json" for base in (ID,OOD)]


def score(domain, ids, docs, path):
    raw = read(path)
    assert len(raw) == len(ids) == len(set(ids))
    by_id = {r["doc_id"]: r for r in raw}
    assert set(ids) == set(by_id)
    rows = []
    for i in ids:
        row = by_id[i]
        if domain in ("risec","ricoreca"):
            assert row["text"] == docs[i]["text"]
            pred = [{"verb": a["name"], "arguments": [b["name"] for b in a["arguments"]]} for a in row["actions"]]
        else:
            assert row["dataset"] == domain
            pred = row["prediction"]
        assert isinstance(pred,list)
        rows.append(dict(docs[i],pred=pred))
    m = evaluation(rows)
    return dict(action_f1=m[2],strict_argument_f1=m[5],matched_actions=m[11],
                predicted_actions=sum(len(r["pred"]) for r in rows),
                prediction_file=str(path.relative_to(ROOT)),prediction_sha256=sha(path))


def main():
    domains = [("CT","cooking","WHS + WHG"),("WHS","win2k","CT + WHG"),("WHG","wikihow","CT + WHS"),
               ("RISeC","risec","RiCoRecA"),("RiCoRecA","ricoreca","RISeC")]
    audit = {}
    table = []
    for label, domain, sources in domains:
        ids, docs, gold, paths = inputs(domain)
        a,b = [score(domain,ids,docs,p) for p in paths]
        if domain in ("cooking","wikihow","win2k"):
            for v,base in [(a,ID),(b,OOD)]:
                previous = read(base/domain/"metrics.json")
                assert all(abs(previous[k]-v[k]) < 1e-12 for k in ("action_f1","strict_argument_f1"))
        audit[label] = dict(test_ids=ids,gold_file=str(gold.relative_to(ROOT)),gold_sha256=sha(gold),id=a,ood=b)
        table.append([label,sources,len(ids),a["action_f1"],b["action_f1"],a["strict_argument_f1"],b["strict_argument_f1"]])
        print(table[-1],flush=True)
    sources = ["evaluation.py","src/evaluation_helpers.py","src/utils/procedural_jsonl.py"]
    (OUT/"receipt.json").write_text(json.dumps(dict(scorer_sha256={p:sha(ROOT/p) for p in sources},datasets=audit),indent=2),encoding="utf8")
    with (OUT/"five_domain_f1.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["target","ood_source","test_documents","id_action_f1","ood_action_f1","id_strict_arg_f1","ood_strict_arg_f1"])
        w.writerows(table)

if __name__ == "__main__":
    main()
