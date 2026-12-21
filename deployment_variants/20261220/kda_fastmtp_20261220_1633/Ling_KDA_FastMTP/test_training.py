"""Small CPU-only unit tests. No Ling weight download or claims about Ling quality."""
import unittest, tempfile, json, contextlib, io
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from ling_head import Config, NextN, PREFIX, paired_loss, sha
from capture import save_record, prompt_rows
from pilot import catalog, plan_for, learn, evaluate, lcp

torch.set_num_threads(1)

def tiny():
    torch.manual_seed(147)
    c=Config(d=16,v=43,h=2,q=8,latent=8,plain=8,rot=4,value=8,ff=6,
             experts=4,groups=2,keep_groups=1,top=2)
    data = {name:(torch.ones(shape) if "norm" in name else torch.randn(shape)*0.11)
            for name,shape in c.shapes().items()}
    return c,data,torch.randn(c.v,c.d),torch.randn(c.v,c.d)*.2


def dense_reference(m,ids,h,b,depth,teacher):
    # Rebuild each chain as full causal attention. No batched prefix mask is shared.
    tokens,hidden = ids[1:b],h[:b-1]
    result=[]
    for j in range(depth):
        pos=torch.arange(len(tokens))
        res=m.fuse(tokens,hidden)
        x=m.norm(res,"input_layernorm")
        q=m.query(x,pos)
        k,v=m.kv(x,pos)
        y=F.scaled_dot_product_attention(q.transpose(0,1),k.transpose(0,1),v.transpose(0,1),
                                         is_causal=True).transpose(0,1)
        state=m.finish(res,x,y)[-1:]
        pred=F.linear(state,m.lm)
        result.append(pred[0])
        token=ids[b+j:b+j+1] if teacher else pred.argmax(-1)
        tokens=torch.cat([tokens,token])
        hidden=torch.cat([hidden,state])
    return torch.stack(result)


class TestTraining(unittest.TestCase):
    def setUp(self):
        self.args=tiny()
        self.model=NextN(*self.args,"full","cpu",torch.float32)
        self.ids=torch.randint(0,self.model.c.v,(28,))
        self.h=torch.randn(27,16)
        self.b=torch.tensor([9,4,17,14])

    def test_matches_independent_left_to_right(self):
        for teacher in (True,False):
            z=self.model.rollout(self.ids,self.h,self.b,4,teacher)
            ref=torch.stack([dense_reference(self.model,self.ids,self.h,int(b),4,teacher) for b in self.b])
            torch.testing.assert_close(z,ref,rtol=2e-5,atol=2e-6)
            # Include a one-row chain with empty prefix.
            t=torch.tensor([2])
            a=self.model.rollout(self.ids,self.h,t,4,teacher)
            torch.testing.assert_close(a[0],dense_reference(self.model,self.ids,self.h,2,4,teacher))

    def test_no_future_leakage(self):
        x,h=self.ids,self.h
        b=int(self.b[0])
        for teacher in (True,False):
            p=self.model.rollout(x,h,self.b,4,teacher)[0]
            hx=h.clone()
            hx[b-1:]=1000*torch.randn_like(hx[b-1:])
            tx=x.clone()
            tx[b:]=(tx[b:]+1)%self.model.c.v
            p_h=self.model.rollout(x,hx,self.b,4,teacher)[0]
            # Regrouping routed experts can change GEMM shapes for OTHER batch rows.
            torch.testing.assert_close(p,p_h,rtol=2e-5,atol=2e-6)
            self.assertTrue(torch.equal(p.argmax(-1),p_h.argmax(-1)))
            p_t=self.model.rollout(tx,h,self.b,4,teacher)[0]
            if teacher:
                torch.testing.assert_close(p[0],p_t[0])
                self.assertFalse(torch.allclose(p[1],p_t[1]))
            else:
                torch.testing.assert_close(p,p_t,rtol=2e-5,atol=2e-6)
                self.assertTrue(torch.equal(p.argmax(-1),p_t.argmax(-1)))
                solo=self.model.rollout(x[:b],h[:b-1],torch.tensor([b]),4,False)
                torch.testing.assert_close(p,solo[0],atol=2e-6,rtol=2e-5)

    def test_future_exact_isolated(self):
        b=int(self.b[0])
        h,x=self.h.clone(),self.ids.clone()
        h[b-1:]=torch.randn_like(h[b-1:])*1000
        x[b:]=(x[b:]+1)%self.model.c.v
        # Real scoring calls use a single prefix. This must be bitwise invariant.
        for teacher in (False,True):
            pred=self.model.rollout(self.ids,self.h,self.b[:1],4,teacher)
            changed=self.model.rollout(self.ids if teacher else x,h,self.b[:1],4,teacher)
            torch.testing.assert_close(pred,changed,rtol=0,atol=0)
        # Bound grouped-GEMM effects by fixing the MLP batch size.
        original=self.model.moe
        self.model.moe=lambda z:torch.cat([original(t) for t in z.split(1)],0)
        for teacher in (False,True):
            p=self.model.rollout(self.ids,self.h,self.b,4,teacher)[0]
            c=self.model.rollout(self.ids if teacher else x,h,self.b,4,teacher)[0]
            torch.testing.assert_close(p,c,rtol=0,atol=0)

    def test_bf16_backward_and_frozen_experts(self):
        m=NextN(*self.args,"shared","cpu",torch.bfloat16)
        loss,_=paired_loss(m,self.ids,self.h,self.b,4,.6,True)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(m.get("eh_proj.weight").grad.norm()),0.)
        for i in range(m.c.experts):
            self.assertIsNone(m.get(f"mlp.experts.{i}.gate_proj.weight").grad)
        self.assertTrue(torch.isfinite(m.get("mlp.shared_experts.gate_proj.weight").grad).all())

    def test_equal_single_step_and_matched_labels(self):
        a,b=[paired_loss(self.model,self.ids,self.h,self.b,1,.6,r)[0] for r in (True,False)]
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        labels=self.ids[self.b[:,None]+torch.arange(4)]
        for recur in (True,False):
            loss,vec=paired_loss(self.model,self.ids,self.h,self.b,4,.6,recur)
            ref=[]
            for i,start in enumerate(self.b.tolist()):
                if recur:
                    q=dense_reference(self.model,self.ids,self.h,start,4,True)
                else:
                    q=torch.cat([dense_reference(self.model,self.ids,self.h,start+j,1,True) for j in range(4)])
                ref.append(F.cross_entropy(q,labels[i],reduction="none"))
            torch.testing.assert_close(vec,torch.stack(ref).mean(0))
            self.assertTrue(torch.isfinite(loss))

    def test_gradients_and_prefix_masks(self):
        h=self.h.clone().requires_grad_()
        z=self.model.rollout(self.ids,h,self.b,4,True)
        z[0,-1].square().mean().backward()
        b=int(self.b[0])
        self.assertGreater(float(h.grad[b-2].abs().sum()),0.)
        self.assertEqual(float(h.grad[b-1:].abs().sum()),0.)
        for k in ("eh_proj.weight","attention.q_b_proj.weight","mlp.gate.weight","mlp.shared_experts.down_proj.weight"):
            g=self.model.get(k).grad
            self.assertTrue(torch.isfinite(g).all() and g.abs().sum()>0)
        for v in (self.model.embedding,self.model.lm,self.model.get("mlp.gate.expert_bias")):
            self.assertFalse(v.requires_grad)
            self.assertIsNone(v.grad)

    def test_lcp_and_alignment_errors(self):
        x=torch.tensor([[1,2,3],[1,2,1],[4,2,3],[1,4,3]])
        self.assertEqual(lcp(x,torch.tensor([[1,2,3]])).tolist(),[3,2,0,1])
        with self.assertRaises(ValueError):
            self.model.rollout(self.ids,self.h,torch.tensor([1]),4,True)
        with self.assertRaises(ValueError):
            paired_loss(self.model,self.ids,self.h,torch.tensor([26]),4,.6,True)

    def test_duplicate_prompts(self):
        class FakeTokenizer:
            def apply_chat_template(self,*a,**kw):
                return "abc"
            def __call__(self,*a,**kw):
                from types import SimpleNamespace
                return SimpleNamespace(input_ids=[1,2,3])
        rows=[dict(split="train",text="hello "),dict(split="dev",text="hello")]
        with self.assertRaises(ValueError):
            list(prompt_rows(rows,set(),FakeTokenizer()))

    def test_train_export_and_reload(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name,split in [("aa","train"),("bb","dev"),("cc","train")]:
                save_record(root/(name+".safetensors"),self.ids,self.h,5,split,"synthetic")
            groups,omit=catalog(root,self.args[0])
            self.assertFalse(omit)
            plan=list(plan_for(groups["train"],4,3,446))
            self.assertEqual(plan,list(plan_for(groups["train"],4,3,446)))
            self.assertNotIn("bb",{k.stem for k,s in plan})
            products=[]
            for recur in (True,False):
                sub=root/str(recur)
                m=NextN(*self.args,"full","cpu",torch.float32)
                before=m.get("eh_proj.weight").detach().clone()
                with contextlib.redirect_stdout(io.StringIO()):
                    report=learn(m,plan,recur,.6,1e-3,sub,accum=2)
                file=sub/"model-mtp.safetensors"
                self.assertEqual(report["sha256"],sha(file))
                self.assertEqual(report["labels"],4*3*4)
                saved=load_file(str(file))
                state={k[len(PREFIX):]:v for k,v in saved.items()}
                other=NextN(self.args[0],state,*self.args[2:],"frozen","cpu",torch.float32)
                self.assertFalse(torch.equal(before,other.get("eh_proj.weight")))
                z=[n.rollout(self.ids,self.h,self.b,4,False) for n in [m,other]]
                torch.testing.assert_close(*z,rtol=0,atol=0)
                self.assertEqual(evaluate(other,groups["dev"],2,sub/"dev.csv")["starts"],2)
                products.append(report["sha256"])
            self.assertNotEqual(*products)

    def test_full_ling_schema(self):
        shapes=Config().shapes()
        self.assertEqual(len(shapes),403)
        self.assertEqual(sum(__import__("math").prod(x) for x in shapes.values()),316604800)


if __name__=="__main__":
    unittest.main(verbosity=2)
