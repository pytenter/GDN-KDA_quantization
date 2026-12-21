"""Optional native Ling check, before training. Use only a reviewed local checkpoint.
This runs outside SGLang, in float32, with synthetic states and real frozen weights.
"""
import argparse, importlib, json
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from ling_head import BASE_SHA, Config, NextN, PREFIX, require, read_shared, sha


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--target",required=True,type=Path)
    ap.add_argument("--base",required=True,type=Path)
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--reviewed-local-model-code",action="store_true")
    a=ap.parse_args()
    require(a.reviewed_local_model_code,"Use only a reviewed, pinned model directory")
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    root=a.target.resolve()
    c=Config()
    c.check(json.loads((root/"config.json").read_text()))
    require(sha(a.base)==BASE_SHA,"Unexpected MTP checksum")
    cfg=AutoConfig.from_pretrained(str(root),trust_remote_code=True,local_files_only=True)
    cfg._attn_implementation="eager"
    cls=get_class_from_dynamic_module("modeling_bailing_moe_v3.BailingMoeV3MTPLayer",str(root),local_files_only=True)
    rope_class=importlib.import_module(cls.__module__).BailingMoeV3RotaryEmbedding
    torch.manual_seed(446)
    torch.set_float32_matmul_precision("highest")
    state={k.removeprefix(PREFIX):t for k,t in load_file(str(a.base)).items()}
    ref=cls(cfg,24).float()
    ref.load_state_dict(state,strict=True)
    ref=ref.eval().to(a.device)
    rope=rope_class(cfg).to(a.device)
    cur=NextN(c,state,read_shared(root,"model.word_embeddings.weight"),read_shared(root,"lm_head.weight"),
              "frozen",a.device,torch.float32).eval()
    ids=torch.randint(0,c.v,(32,),device=a.device)
    h=torch.randn(32,c.d,device=a.device)
    worst=0.
    for teacher in [True,False]:
        for b in [8,20]:
            a0=torch.tensor([b],device=a.device)
            normal=cur.rollout(ids,h,a0,4,teacher)[0]
            toks,states=ids[1:b],h[:b-1]
            for j in range(4):
                n=len(toks)
                pos=torch.arange(n,device=a.device)[None]
                mask=torch.full((1,1,n,n),float("-inf"),device=a.device).triu(1)
                y=ref(F.embedding(toks,cur.embedding)[None],states[None],position_ids=pos,
                      attention_mask=mask,position_embeddings=rope(states[None],pos))[0][0,-1:]
                logits=F.linear(y,cur.lm)[0]
                delta=(normal[j]-logits).abs().max().item()
                worst=max(worst,delta)
                print(dict(teacher=teacher,b=b,step=j+1,abs_max=delta,top1=bool(normal[j].argmax()==logits.argmax())))
                torch.testing.assert_close(normal[j],logits,rtol=1e-4,atol=3e-4)
                require(normal[j].argmax()==logits.argmax(),"Top-1 differs, inspect before training")
                states=torch.cat([states,y])
                toks=torch.cat([toks,ids[b+j:b+j+1] if teacher else logits.argmax().view(1)])
    print(json.dumps({"native_fp32_pass":True,"max_abs":worst,"model_code":sha(root/"modeling_bailing_moe_v3.py")}))

if __name__=="__main__":
    main()
