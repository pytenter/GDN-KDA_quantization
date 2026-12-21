"""No external model or network. All measurements here are synthetic test cases."""
import unittest, tempfile, json, random, importlib.util, os, contextlib, io
from types import SimpleNamespace
from unittest.mock import patch
import run_blocks as rb
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import design as d
import rank_native as rt
import sweep

torch.set_num_threads(1)

class Tiny(nn.Module):
    """Check the loss, masks and gradient on a small autoregressive model."""
    def __init__(self):
        super().__init__()
        self.e=nn.Embedding(11,7)
        self.o=nn.Linear(7,11)
    def rollout(self,ids,hidden,starts,depth,teacher):
        assert teacher
        h=hidden[starts-2]
        out=[]
        for i in range(depth):
            h=torch.tanh(h+self.e(ids[starts+i-1]))
            out.append(self.o(h))
        return torch.stack(out,dim=1)

class TestDesign(unittest.TestCase):
    def test_preserve_labels(self):
        rng=random.Random(446)
        for n in range(4,180):
            starts=rng.sample(range(7,7+n-3),min(n-3,16))
            for k in d.DEPTHS:
                a,m=d.tile(7,7+n,starts,k,"doc"+str(n),447)
                recount=Counter()
                for b,ws in zip(a,m):
                    self.assertTrue(7<=b and b+len(ws)<=7+n)
                    self.assertEqual(len(ws),min(n,k))
                    for j,v in enumerate(ws):
                        if v:
                            recount[b+j]+=v
                self.assertEqual(recount,Counter(x+y for x in starts for y in range(4)))
                self.assertEqual((a,m),d.tile(7,7+n,starts,k,"doc"+str(n),447))
    def test_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"plan.jsonl"
            docs=[(Path("a.pt"),2,14),(Path("b.pt"),2,18)]
            p.write_text('["b",[5,6]]\n["a",[3]]\n')
            plan=d.read_plan(p,docs)
            self.assertEqual(d.audit(plan)["unique"],9)
            self.assertEqual(d.audit(plan)["labels"],12)
            p.write_text('["b",[5,6]]\n["a",[2]]\n')
            with self.assertRaises(ValueError):
                d.read_plan(p,docs)
    def test_loss(self):
        torch.manual_seed(9)
        ids,h=torch.randint(11,(32,)),torch.randn(31,7)
        model=Tiny()
        for k in d.DEPTHS:
            for beta in d.BETAS:
                a,m=d.tile(6,32,[6,7,16,22,28],k,"a",446)
                model.zero_grad()
                val=d.loss(model,ids,h,a,m,beta)
                manual,mass=0,0
                for b,ws in zip(a,m):
                    logits=model.rollout(ids,h,torch.tensor([b]),len(ws),True)
                    for j,v in enumerate(ws):
                        weight=v*(beta**j)
                        mass+=weight
                        manual+=weight*F.cross_entropy(logits[:,j],ids[b+j:b+j+1])
                torch.testing.assert_close(val,manual/mass)
                val.backward()
                for p in model.parameters():
                    self.assertTrue(torch.isfinite(p.grad).all() and float(p.grad.norm())>0)
    def test_stage_counts(self):
        made=[]
        def fake(s,seed):
            made.append((s.tag,seed))
            values=dict.fromkeys(["L5","L8","L15","P1","P2","P3","P4","P5"],.5)
            return dict(tag=s.tag,k=s.k,beta=s.beta,lr=s.lr,seed=seed,**values)
        grid,second,board=d.run_design(fake,"all")
        self.assertEqual((len(grid),len(second),len(board),len(made),len(set(made))),(24,28,3,34,34))
        self.assertEqual(len({x["k"] for x in second[24:]}),2)
        self.assertIn(d.REF.tag,[x["tag"] for x in board])
        self.assertTrue(all(x["sd_L5"]==0 for x in board))
    def test_doc_weighted_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"dev.csv"
            p.write_text("doc,first_unknown,L15\na,10,0\nb,11,5\nb,12,15\n")
            r=sweep.metrics(p)
            self.assertEqual(r["L5"],2.5)
            self.assertAlmostEqual(r["pooled_L15"],20/3)
            self.assertEqual(r["L15"],5)
    def test_cpu_update(self):
        class Fake:
            @staticmethod
            def read_doc(path,model):
                return torch.randint(11,(34,)),torch.randn(33,7)
        plan=[(Path(str(i)),4,34,[6,8,17,23,30]) for i in range(4)]
        for k in d.DEPTHS:
            with tempfile.TemporaryDirectory() as folder:
                model=Tiny()
                start=model.o.weight.detach().clone()
                r=sweep.train(Fake,model,plan,d.Setting(k,.6,1e-5),446,Path(folder))
                self.assertEqual((r["updates"],r["targets"]),(2,80))
                self.assertAlmostEqual(sum(r["mean_weight_by_depth"]),1)
                self.assertFalse(torch.equal(start,model.o.weight))
    @unittest.skipUnless(importlib.util.find_spec("test_training") and importlib.util.find_spec("ling_head"),
                         "Optional upstream CPU fixture not on PYTHONPATH")
    def test_upstream_tiny(self):
        from test_training import tiny
        from ling_head import NextN
        model=NextN(*tiny(),"full","cpu",torch.float32)
        ids,h=torch.randint(0,model.c.v,(38,)),torch.randn(37,16)
        for k in d.DEPTHS:
            a,m=d.tile(6,38,[6,7,14,22,34],k,"x",446)
            model.zero_grad()
            value=d.loss(model,ids,h,a,m,.6)
            value.backward()
            self.assertTrue(torch.isfinite(value))
            grads=[v.grad for v in model.parameters() if v.grad is not None]
            self.assertTrue(grads and all(torch.isfinite(v).all() for v in grads))

class TestRanking(unittest.TestCase):
    def setUp(self):
        self.q={}
        for i in range(32):
            b=("8K","32K")[i//16]
            self.q[str(i)]=dict(key=str(i),band=b,cell=b+("-low" if i%2 else "-high"),fold=(i//4)%4,
                                n=101,output_sha=str(i),input_sha="a",end="stop")
        self.models=[dict(tag=tag,k=k,beta=.6,lr=1e-5,seed=446,sha=tag+"x")
                     for tag,k in (("old_R4",4),("R5",5),("R6",6))]
        self.measurements=[]
        for x in rt.schedule(self.q,self.models,"gpu",rt.DEPTHS):
            m=["old_R4","R5","R6"].index(x["tag"])
            seconds=[1.,.8,1.1][m]+abs(x["k"]-[2,4,3][m])*.2
            self.measurements.append(dict(**x,decode_n=100,decode_ns=int(seconds*1e9),n=101,
                                          total_ns=int(seconds*1e9)+100000000,output_sha=x["key"],input_sha="a",end="stop"))
    def load(self,data,depths=rt.DEPTHS):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"data.csv"
            rt.table(p,data)
            return rt.load_times(p,self.q,self.models,"gpu",depths)
    def test_rank(self):
        self.assertEqual(len(self.measurements),1440)
        t=self.load(self.measurements)
        fixed,cv,order,decision=rt.rank(self.q,self.models,rt.DEPTHS,t,B=1000)
        self.assertEqual(len(fixed),30)
        self.assertEqual(len(cv),6)
        self.assertEqual(cv[1]["k_by_heldout_fold"],"4 4 4 4")
        self.assertAlmostEqual(order[0]["joint_pct"],25.)
        self.assertEqual(decision["recommendation"]["tag"],"R5")
        t[:]=t[:1]
        _,_,_,tie=rt.rank(self.q,self.models,rt.DEPTHS,t,B=50)
        self.assertFalse(tie["evidence_over_incumbent"])
        self.assertEqual(tie["recommendation"]["tag"],"old_R4")
    def test_out_of_fold(self):
        t=self.load(self.measurements)
        t[1]=1.
        for i,q in enumerate(self.q.values()):
            if q["fold"]==0:
                t[1,i,0]=.001
            else:
                t[1,i,1]=.9
        _,cv,_,_=rt.rank(self.q,self.models,rt.DEPTHS,t,B=32)
        self.assertEqual(cv[1]["k_by_heldout_fold"],"2 1 1 1")
    def test_reject_wrong_runs(self):
        rows=self.measurements
        for corrupt in [rows[:-1],rows+[rows[0]]]+[[dict(rows[0],**{k:"bad"})]+rows[1:] for k in ("gpu","output_sha","sha","end")]:
            with self.assertRaises(ValueError):
                self.load(corrupt)
    def test_resume_after_core(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            for x in ["adapter.py","reference.csv","to_native.json","old.dat"]:
                (base/x).write_text("fixture")
            args=SimpleNamespace(adapter=base/"adapter.py",reference=base/"reference.csv",models=base/"to_native.json",
                                 incumbent=base/"old.dat",engine_id="test",out=base/"out",stop_after_core=True)
            for i,r in enumerate(self.models):
                wt=args.incumbent if not i else base/(r["tag"]+"_s446")/"model-mtp.safetensors"
                wt.parent.mkdir(parents=True,exist_ok=True)
                wt.write_text(r["tag"])
                r["sha"]=rb.sha(wt)
            log=[]
            def fake_process(cmd,**kwargs):
                if "--jobs" not in cmd:
                    return
                block=rb.read(Path(cmd[cmd.index("--jobs")+1]))
                log.append(block[0]["block"])
                record=[dict(**r,decode_n=100,n=101,total_ns=10500,decode_ns=10000,end="stop",
                             input_sha="a",output_sha=r["key"]) for r in block]
                rt.table(Path(cmd[cmd.index("--out")+1]),record)
            with patch.dict(os.environ,{"CUDA_VISIBLE_DEVICES":"gpu"}),patch.object(rb,"reference",return_value=self.q), \
                 patch.object(rb,"get_models",return_value=(self.models,"gpu")),patch.object(rb.subprocess,"run",side_effect=fake_process), \
                 contextlib.redirect_stdout(io.StringIO()):
                rb.run(args)
                self.assertEqual(len(log),27)
                args.stop_after_core=False
                rb.run(args)
                self.assertEqual(len(log),45)
                self.assertEqual(len(rb.read(args.out/"natural.csv")),1440)
                (args.out/"block_01"/"timing.csv").write_text("corrupted")
                with self.assertRaises(ValueError):
                    rb.run(args)
    def test_partial_has_no_winner(self):
        ks=(2,3,4)
        t=self.load([x for x in self.measurements if x["k"] in ks],ks)
        *_,r=rt.rank(self.q,self.models,ks,t,B=50)
        self.assertIsNone(r["recommendation"])

if __name__=="__main__":
    unittest.main(verbosity=2)
