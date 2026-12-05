"""Use the original SGLang model entry points, batch-one CUDA graph, sampler and scorer."""
import os
import sys
from pathlib import Path
from unittest.mock import patch
import hashlib

SLOT=os.environ["STAGE0_SLOT"]
KIND=os.environ["STAGE0_MODEL"]
PARENT=Path(os.environ["STAGE0_PARENT"])
HERE=Path(__file__).resolve().parent
OUT=Path(os.environ["STAGE0_OUT"])
sys.path[:0]=[str(HERE),str(PARENT)]
import torch
from study import read
import audit


def copy_protocol(p):
    source=p.read_bytes()
    dest=OUT/"endpoint_protocol.json"
    if not dest.exists():
        with dest.open("xb") as stream:
            stream.write(source)
    assert dest.read_bytes()==source
    return read(dest)


def run_gdn():
    sys.path.insert(0,str(PARENT/"gdn_cuda_graph"))
    import gdn_sglang as eager
    import gdn_sglang_graph as entry
    import gdn_graph as graph
    from gdn_window import GdnWindow,DenseReference
    copy_protocol(PARENT/"run/gdn/endpoint_protocol.json")
    class WindowGraph(graph.GraphBank):
        def check(self,steps):
            packed=super().check(steps)
            clocks=torch.stack([self.codecs[i].window.clock for i in self.layers]).cpu().flatten().tolist()
            assert clocks==[steps-1]*len(self.layers)
            return dict(**packed,window=self.codecs[self.layers[0]].window.memory())
    def reference(wrapper,tok,model,fit,method,ids):
        with patch.object(eager,"LayerState",DenseReference):
            return audit.fixed(wrapper,tok,model,fit,method,eager.RequestBank,ids)
    def production(wrapper,tok,model,fit,method,ids):
        return audit.fixed(wrapper,tok,model,fit,method,WindowGraph,ids)
    def qualify(wrapper,tok,model,fit,runtime):
        graph.admitted(runtime,"formal")
        audit.qualify(wrapper,tok,model,fit,runtime,reference,production)
    group="abc".index(SLOT)
    questions=[n for n in range(1,31) if (n-1)%3==group]
    with patch.object(eager,"LayerState",GdnWindow),patch.object(graph,"GraphBank",WindowGraph):
        if sys.argv[-1]=="qualify":
            with patch.object(graph,"qualify",qualify):
                entry.main("qualify")
        else:
            assert sys.argv[-1]=="formal"
            with patch.object(entry,"generate_verified",audit.verified),patch.object(graph,"output_base",lambda action,protocol:OUT):
                entry.main("formal",["I8","H8"],questions,[1,2])


def run_kda():
    root=PARENT.parent
    sys.path[:0]=[str(root/"control"),str(root/"graph")]
    import graph_run
    import host55_graph_start as routing
    import ling_bench
    import generate
    import kda_fast_state
    from kda_window import KdaWindow,DenseReference
    from generate import define_jobs
    protocol=copy_protocol(root/"canonical60/run/kda/endpoint_protocol.json")
    assert len(protocol["cases"])==30 and protocol["context_length"]==180224
    class WindowMixin:
        codec=KdaWindow
        def __init__(self,model,method,fit):
            super().__init__(model,method,fit)
            self.compact={i:self.codec(self.parts[i],self.basis[i]) for i in model.layers}
        def hook(self,name,fn,dispatcher,kw):
            if name=="extend":
                self.compact[self.layer].window.reset()
            result=super().hook(name,fn,dispatcher,kw)
            if name=="extend":
                self.first[self.layer,"prefill"]["window"]=self.compact[self.layer].window.memory()
            return result
        def __exit__(self,typ,value,tb):
            try:
                super().__exit__(typ,value,tb)
            finally:
                if typ is None:
                    assert all(int(c.window.clock.item())==self.reads[i] for i,c in self.compact.items())
    class EagerReference(WindowMixin,kda_fast_state.FusedBank):
        codec=DenseReference
    class WindowGraph(WindowMixin,graph_run.GraphBank):
        pass
    def fixed(cls):
        return lambda w,t,m,f,s,ids:audit.fixed(w,t,m,f,s,cls,ids)
    def before(wrapper,tok,model,fit,runtime):
        model.graph_wrapper=wrapper
        audit.qualify(wrapper,tok,model,fit,runtime,fixed(EagerReference),fixed(WindowGraph))
    basert=routing.backend(graph_run.backend)
    qs=[n for n in range(1,31) if (n-1)%2==("gpu2","gpu3").index(SLOT)]
    rows=list(define_jobs("kda",protocol,"formal",["I8","H8"],qs,[1,2]))
    with graph_run.delayed_graph_startup(),patch.object(ling_bench,"generate_verified",audit.verified),patch.object(generate,"ROOT",root/"canonical60"):
        graph_run.ling("formal",rows,bank_type=WindowGraph,prepare=before,metadata=basert,output_base=OUT)


if __name__=="__main__":
    assert torch.cuda.device_count()==1
    uuid="GPU-"+str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
    assert uuid==os.environ["CUDA_VISIBLE_DEVICES"]==audit.UUID
    with torch.inference_mode():
        (run_gdn if KIND=="gdn" else run_kda)()
