"""Evaluate the two frozen BIO models on the opposite corpus and aggregate all five targets."""
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
RESULTS = ROOT / "results"
DATA = ROOT / "data/procedural"
SCRIPTS = ROOT / "scripts/ceasdrl"
sys.path.insert(0, str(SCRIPTS))
import torch
from ceasdrl_spans import SpanDqn, SpanFeatures, evaluate_spans
from evaluate_ceasdrl_spans import assemble_predictions, evaluate_predictions
from evaluate_ceasdrl_holdout import independent_char_scores, sha, write_json
from risec_spans import embedding_key, predicted_span_contexts
from prepare_procedural_data import tokenize

RI = RESULTS / "ceasdrl_risec_20261118/spans_v2"
RC = RESULTS / "ceasdrl_ricoreca_64_16_20_seed0"
MODELS = {"risec": {m: RI / (m+"_balanced_seed0") for m in ("act","arg")},
          "ricoreca": {m: RC / m for m in ("act","arg")}}
ID = {"risec": RI / "pipeline_seed0", "ricoreca": RC / "final"}
LEGACY = Path.home() / "miniforge3/envs/py36/python.exe"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def dataset(d, split):
    return [json.loads(l) for l in (DATA/d/"converted"/(split+".jsonl")).read_text(encoding="utf8").splitlines()]


def char_scores(target, records, predictions):
    if target == "ricoreca":
        return independent_char_scores(records, predictions)
    from audit_ceasdrl_risec import raw_document, raw_sets, predicted_sets
    from risec_spans import count_scores
    raw = {p.stem: raw_document(p) for p in (DATA/target/"upstream/data/test").glob("*.txt")}
    assert set(raw) == set(records)
    gold = raw_sets(raw)
    predicted = predicted_sets(raw, predictions)
    return {name: count_scores(len(p & g), len(p), len(g))
            for name, p, g in zip(("action_name", "linked_argument_name"), predicted, gold)}


def run_direction(source, target):
    out = RUN / (source+"_to_"+target)
    out.mkdir(exist_ok=True)
    target_receipt = read(ID[target]/"receipt.json")
    test_hash = target_receipt["dataset_sha256"]
    if isinstance(test_hash, dict):
        test_hash = test_hash["test"]
    assert sha(DATA/target/"converted/test.jsonl") == test_hash
    rows = dataset(target,"test")
    records = {r["id"]: r for r in rows}
    assert len(records) == len(rows)
    plain = {}
    for row in rows:
        tokens = tokenize(row["text"])
        words = [t[0] for t in tokens]
        offsets = [[t[1], t[2]] for t in tokens]
        assert words == row["words"] and offsets == row["token_offsets"]
        plain[row["id"]] = dict(text=row["text"], words=words, token_offsets=offsets)
    examples = [dict(id=k,doc_id=k,tokens=r["words"],embedding_key=embedding_key(r["words"])) for k,r in plain.items()]
    normalized = lambda s: " ".join(s.casefold().split())
    seen = {normalized(r["text"]) for split in ("train","dev") for r in dataset(source,split)}
    duplicates = [k for k,r in plain.items() if normalized(r["text"]) in seen]
    checkpoint_hashes = read(ID[source]/"receipt.json")["checkpoint_sha256"]
    caches = [DATA/"risec"/s for s in ("features_v1","features_spans_v2","pipeline_features_seed0","pipeline_spans_v2_seed0")]
    caches += [DATA/"ricoreca/features_train_dev", RC/"final/act_features", RC/"final/arg_features"]
    for mode in ("act","arg"):
        weights = MODELS[source][mode]/"best.pt"
        assert sha(weights) == checkpoint_hashes[mode]
        ck = torch.load(weights,map_location="cpu",weights_only=False)
        device = torch.device("cuda" if source == "risec" else ck["configuration"]["device"])
        feature_dir = out/(mode+"_features")
        job = out/(mode+"_job.json")
        assert all("labels" not in x and "gold_spans" not in x for x in examples)
        write_json(job, dict(mode=mode,output=str(feature_dir),caches=list(map(str,caches)),examples=examples))
        subprocess.run([str(LEGACY),str(SCRIPTS/"predict_ceasdrl_text.py"),"--embed-job",str(job)],check=True)
        features = SpanFeatures(feature_dir,mode,device)
        assert not features.manifest["uses_gold_action_or_argument_labels"]
        model = SpanDqn(mode).to(device)
        model.load_state_dict(ck["state_dict"])
        _, spans = evaluate_spans(model,features,features.examples["test"])
        write_json(out/(mode+"_spans.json"),spans)
        if mode=="act":
            examples=predicted_span_contexts(plain,spans)
            caches.append(feature_dir)
        del model,features,ck
    predictions = assemble_predictions(plain,examples,spans)
    id_predictions = read(ID[target]/"predictions.json")
    assert {r["doc_id"] for r in id_predictions} == set(plain)
    assert all(r["text"]==plain[r["doc_id"]]["text"] for r in id_predictions)
    id_metrics,_ = evaluate_predictions(records,id_predictions)
    assert id_metrics == target_receipt["metrics"] == char_scores(target,records,id_predictions)
    metrics,errors = evaluate_predictions(records,predictions)
    assert metrics == char_scores(target,records,predictions)
    write_json(out/"predictions.json",predictions)
    write_json(out/"errors.json",errors)
    receipt = dict(source=source,target=target,checkpoint_sha256=checkpoint_hashes,test_sha256=test_hash,
                   test_ids=list(plain),id_metrics=id_metrics,ood_metrics=metrics,
                   source_train_dev_normalized_full_text_matches=duplicates,
                   scoring_script_sha256=sha(SCRIPTS/"evaluate_ceasdrl_spans.py"))
    write_json(out/"receipt.json",receipt)
    print(source,target,metrics,flush=True)
    return receipt


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    classic=read(RESULTS/"ceasdrl_in_domain_fixed_v1_seed0_20261207/comparison.json")
    rows=[]
    for d,name,source in [("cooking","CT","WHS + WHG"),("win2k","WHS","CT + WHG"),("wikihow","WHG","CT + WHS")]:
        v=classic[d]
        rows.append([name,source,len(v["matched_test_ids"]),v["id"]["action_f1"],v["ood_rescored"]["action_f1"],
                     v["id"]["strict_argument_f1"],v["ood_rescored"]["strict_argument_f1"],"strict argument on matched actions"])
    for s,t in [("risec","ricoreca"),("ricoreca","risec")]:
        r=run_direction(s,t)
        rows.append([{"ricoreca":"RiCoRecA","risec":"RISeC"}[t],{"ricoreca":"RiCoRecA","risec":"RISeC"}[s],len(r["test_ids"]),
                     *[r[a][metric]["f1"] for metric in ("action_name","linked_argument_name") for a in ("id_metrics","ood_metrics")],
                     "end-to-end exact linked argument span"])
    with (RUN/"five_dataset_f1.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f)
        w.writerow(["target","ood_source","test_documents","id_action_f1","ood_action_f1","id_argument_f1","ood_argument_f1","argument_metric"])
        w.writerows(rows)

if __name__=="__main__":
    main()


