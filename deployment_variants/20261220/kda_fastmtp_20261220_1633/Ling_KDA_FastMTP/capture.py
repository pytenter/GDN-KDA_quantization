"""Private self-distillation data. Run separately from the trainer on the authorized GPU.
The optional HF route needs a locally reviewed Ling checkout with its KDA dependencies.
An existing SGLang collector may call save_record() with the same row semantics.
"""
from pathlib import Path
import argparse, csv, hashlib, json, os, array, unicodedata
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from ling_head import Config, require, sha


def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def digest_ids(ids):
    a = array.array("I",ids)
    if __import__("sys").byteorder!="little":
        a.byteswap()
    return hashlib.sha256(a.tobytes()).hexdigest()


def prompt_rows(rows, excluded, tokenizer):
    seen, rendered_ids = set(), set()
    for row in rows:
        raw, split = row["text"], row["split"]
        require(split in ("train","dev") and isinstance(raw,str) and raw.strip(),"Bad row")
        norm = digest(" ".join(unicodedata.normalize("NFKC",raw).split()))
        require(norm not in seen,"Duplicate normalized prompt within or across splits")
        seen.add(norm)
        text = tokenizer.apply_chat_template([{"role":"user","content":raw}],tokenize=False,
                                             add_generation_prompt=True,enable_thinking=False)
        ids = tokenizer(text,add_special_tokens=False).input_ids
        tid = digest_ids(ids)
        require(tid not in rendered_ids,"Duplicate tokenized prompt")
        rendered_ids.add(tid)
        require(not ({digest(raw),digest(raw.strip()),digest(text),tid} & excluded),
                "Training data intersects a P2.7 evaluation prompt")
        yield split,norm,ids


def save_record(path,ids,h,prompt_len,group,signature):
    """h[j] is exactly the final-normalized TARGET state that scored ids[j+1].
    There is no target state for the last token and it must not be needed.
    """
    path = Path(path)
    require(not path.exists(),"Record already exists")
    require(ids.ndim==1 and 1<=prompt_len<len(ids) and h.ndim==2 and len(h)==len(ids)-1,"Bad causal rows")
    require(h.is_floating_point() and torch.isfinite(h).all().item(),"Invalid hidden states")
    require(group in ("train","dev"),"Bad split")
    tmp = path.with_suffix(".partial")
    save_file({"ids":ids.detach().long().cpu().contiguous().clone(),
               "h":h.detach().cpu().contiguous().clone()},str(tmp),
               metadata={"prompt_len":str(prompt_len),"split":group,"id":path.stem,
                         "signature":signature,"format":"ling-target-before-next-v1"})
    tmp.replace(path)


def meta(path):
    with safe_open(str(path),framework="pt",device="cpu") as f:
        m = f.metadata()
        require(set(f.keys())=={"ids","h"} and m and m["format"]=="ling-target-before-next-v1",
                "Unexpected feature schema")
        require(m["id"]==path.stem,"Record name mismatch")
        n, = f.get_slice("ids").get_shape()
        nh,d = f.get_slice("h").get_shape()
        require(nh==n-1 and 0<int(m["prompt_len"])<n,"Invalid sequence length")
    return m,n,d


@torch.inference_mode()
def greedy(model, prompt, limit, stop, device):
    """Drive the bare trunk, saving the same state that actually makes each decision."""
    from transformers import DynamicCache
    past = DynamicCache()
    states = []
    ids = list(prompt)
    step = torch.tensor([ids],device=device,dtype=torch.long)
    for _ in range(limit):
        pos = torch.arange(len(ids)-step.shape[1],len(ids),device=device)
        out = model.model(input_ids=step, attention_mask=torch.ones(1,len(ids),device=device,dtype=torch.long),
                          position_ids=pos[None],cache_position=pos,past_key_values=past,
                          use_cache=True,return_dict=True)
        past = out.past_key_values
        require(past is not None,"KDA cache unavailable")
        h = out.last_hidden_state[0]
        require(len(h)==step.shape[1],"Unexpected hidden-state shape")
        states.append(h.cpu())
        token = int(model.lm_head(h[-1:]).float().argmax(-1)[0])
        ids.append(token)
        if token in stop:
            break
        step = torch.tensor([[token]],device=device,dtype=torch.long)
    return torch.tensor(ids),torch.cat(states)


def main():
    ap = argparse.ArgumentParser()
    for k in ("target","prompts","exclude","out"):
        ap.add_argument("--"+k,type=Path,required=True)
    ap.add_argument("--max-new",type=int,default=256)
    ap.add_argument("--reviewed-local-model-code", action="store_true")
    a = ap.parse_args()
    require(a.reviewed_local_model_code,"Review and trust only the fixed local Ling model code before importing")
    require(a.max_new>=16 and torch.cuda.is_available(),"Need a CUDA teacher and >=16 new tokens")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    root = a.target.resolve()
    Config().check(json.loads((root/"config.json").read_text()))
    require(sha(a.exclude)=="dc6cfb6c857ae3bef9f114e14f26d4d5b0c3adc4a82e0ee21546adaff28de2f5",
            "Expected original P2.7 inputs.csv (keep original line endings)")
    with a.exclude.open(encoding="utf-8-sig",newline="") as f:
        exclude = {r[k] for r in csv.DictReader(f) for k in ("text_sha256","ling_sha256","rendered_sha256")}
    tok = AutoTokenizer.from_pretrained(str(root),local_files_only=True,trust_remote_code=True)
    rows = [json.loads(s) for s in a.prompts.read_text().splitlines() if s.strip()]
    batch = list(prompt_rows(rows,exclude,tok))
    require({x[0] for x in batch}=={"train","dev"},"Need independent train and dev prompts")
    os.umask(0o077)
    a.out.mkdir(parents=True,exist_ok=True)
    target_files = ["config.json","model.safetensors.index.json","tokenizer.json","modeling_bailing_moe_v3.py"]
    fingerprint = {n:sha(root/n) for n in target_files}
    run = dict(target=fingerprint,inputs=sha(a.prompts),max_new=a.max_new,mode="HF-eager-greedy-nothink",
               code=sha(Path(__file__)))
    signature = digest(json.dumps(run,sort_keys=True))
    desc = a.out/"capture.json"
    if desc.exists():
        require(run==json.loads(desc.read_text()),"Use a fresh directory for different capture settings")
    else:
        require(not list(a.out.glob("*.safetensors")),"Output has foreign files")
        desc.write_text(json.dumps(run,indent=2))
    model = AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,trust_remote_code=True,
                   torch_dtype=torch.bfloat16,attn_implementation="eager").eval().requires_grad_(False).to("cuda")
    require(not getattr(model.model,"_use_sdpa",True) and not getattr(model.model,"_use_flash_attention_2",True),
            "Explicit eager causal attention required")
    stop = set()
    for eos in (tok.eos_token_id,model.generation_config.eos_token_id,model.config.eos_token_id):
        if eos is not None:
            stop.update(eos if isinstance(eos,list) else [eos])
    for i,(split,key,prompt) in enumerate(batch):
        path = a.out/(key+".safetensors")
        if path.exists():
            m,n,d = meta(path)
            require(m["signature"]==signature and m["split"]==split and d==Config().d,"Stale record")
            continue
        ids,h = greedy(model,prompt,a.max_new,stop,"cuda")
        save_record(path,ids,h,len(prompt),split,signature)
        print(f"{i+1}/{len(batch)} {split} {key[:10]} completion={len(ids)-len(prompt)}",flush=True)

if __name__=="__main__":
    main()
