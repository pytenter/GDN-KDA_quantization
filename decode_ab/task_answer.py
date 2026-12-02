"""Independent full-length paired seed-one AIME requests and CPU scoring."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def score_file(kind, path):
    from endpoint_protocol import LING_HISTORY, ints_sha
    from study import ARCH, KMODEL, QMODEL, digest, read, save_json
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    if kind=="gdn":
        sys.path.insert(0,str(ARCH/"source"))
        import common  # Install the same tokenizer setup as the frozen GDN scorer.
    from transformers import AutoTokenizer
    data=LING_HISTORY/"manifests/aime26_frozen_source.jsonl"
    source=LING_HISTORY/"aime26_scorer_v4.py"
    assert digest(data)=="0a744825990f027c6c4455b78776512964bfdbde1e39e8826ad188c6a0d74b9d"
    assert digest(source)=="fa5dd904c7d1887df4b8c23613f37b8d438ea494cb72607b89be8e07d55a343b"
    spec=importlib.util.spec_from_file_location("decode_ab_frozen_scorer",source)
    scorer=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=scorer
    spec.loader.exec_module(scorer)
    record=read(path)
    item=next(r for r in map(json.loads,data.read_text().splitlines()) if r["problem_id"]==record["question"])
    tok=AutoTokenizer.from_pretrained(str(QMODEL if kind=="gdn" else KMODEL),local_files_only=True,trust_remote_code=kind=="kda")
    text=tok.decode(record["tokens"],skip_special_tokens=True)
    assert ints_sha(record["tokens"])==record["ids_sha256"]
    end=record["end"]
    parsed=scorer.extract_v4(text,termination_reason="stop" if kind=="kda" and end=="eos" else end,problem_text=item["problem"])
    save_json(path.with_suffix(".score.json"),dict(answer=parsed.normalized_value,
              correct=bool(scorer.compare_with_gold(parsed,item["answer"])),tokens=len(record["tokens"]),
              model=kind,question=record["question"],scorer_sha256=digest(source),gold_sha256=digest(data),
              result_sha256=digest(path),python=sys.executable))


def score_in_original_env(kind, path):
    from study import HOME, OLD, ROOT
    python = OLD/"runtime/python_env/bin/python" if kind=="gdn" else HOME/".conda/envs/ling-kda/bin/python"
    env = dict(os.environ,CUDA_VISIBLE_DEVICES="",PYTHONPATH=str(ROOT))
    subprocess.run([str(python),"-B",str(Path(__file__).resolve()),"score",kind,str(path)],env=env,check=True)


def confirm(a,pairs,out):
    import torch
    from benchmark import Decoder,endpoints,variants
    from fold import fold_weights
    from endpoint_protocol import ints_sha
    from study import digest,read,save_json
    root=endpoints(a.kind)
    protocol=read(root/"endpoint_protocol.json")
    for feature,label in sorted(pairs):
        records=[]
        for f in (root/"endpoints/formal").glob("*/1/"+label+"/validated.json"):
            x=read(f)
            if x["finish"]=="eos" and f.with_name("score.json").exists():
                records.append((x["token_count"],x["sample"],f))
        _,qid,cert=min(records) # Match on duration/seed only, before opening any score.
        historical=cert.with_name("result.json")
        assert digest(historical)==read(cert)["sha256"]
        case=protocol["cases"][qid]
        destination=out/a.kind/"answers"/(feature+"__"+label)
        save_json(destination/"case.json",dict(id=qid,seed=1,cap=case["cap"],prompt_sha256=ints_sha(case["ids"]),
                  historical_sha256=digest(historical),selection="shortest previously closed seed-one EOS for this method; scores not used"))
        c,mode=next((c,m) for n,c,m in variants(a,label) if n==feature)
        for name,cls,fold in (("reference",a.base,0),("candidate",c,mode)):
            start=time.perf_counter()
            tokens=[]
            with fold_weights(a.wrapper.torch_runner,a.fit,a.kind,fold),cls(a.model,a.methods[label],a.fit) as bank:
                dec=Decoder(a.wrapper,a.tok,a.kind,case["ids"],case["cap"])
                while len(tokens)<case["cap"]:
                    if not torch.isfinite(dec.logits).all():
                        raise FloatingPointError((qid,label,feature,name,len(tokens)))
                    token=int(dec.next.item())
                    tokens.append(token)
                    if len(tokens)%4096==0:
                        save_json(destination/(name+".progress.json"),dict(tokens=len(tokens),cap=case["cap"],
                                  seconds=time.perf_counter()-start))
                    if token in dec.stops or len(tokens)==case["cap"]:break
                    dec.advance(token)
                if a.kind=="gdn":bank.check(len(tokens))
            end="eos" if tokens[-1] in dec.stops else "length"
            path=destination/(name+".json")
            save_json(path,dict(question=qid,label=label,feature=feature,engine=name,seed=1,tokens=tokens,end=end,
                      cap=case["cap"],ids_sha256=ints_sha(tokens),wall_seconds=time.perf_counter()-start))
            score_in_original_env(a.kind,path)
            print("answer",a.kind,label,feature,name,qid,len(tokens),flush=True)
        old=read(historical);ref=read(destination/"reference.json");candidate=read(destination/"candidate.json")
        p=read(destination/"reference.score.json");q=read(destination/"candidate.score.json")
        first=next((i for i,(x,y) in enumerate(zip(ref["tokens"],candidate["tokens"])) if x!=y),None)
        if first is None and len(ref["tokens"])!=len(candidate["tokens"]):
            first=min(len(ref["tokens"]),len(candidate["tokens"]))
        save_json(destination/"comparison.json",dict(id=qid,seed=1,historical_backend=old["runtime"]["backend_id"],
                  reference_matches_historical=ref["tokens"]==old["output_ids"],same_tokens=ref["tokens"]==candidate["tokens"],
                  first_different_token=first,reference=p,candidate=q))


if __name__=="__main__":
    assert sys.argv[1]=="score"
    score_file(sys.argv[2],Path(sys.argv[3]))
