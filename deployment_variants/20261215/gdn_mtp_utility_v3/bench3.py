"""Independent P5, real dev-prefix signals. No profiling inside production timers."""
from prepare import file_hash
import json,time,torch,sys,numpy as np
from predict3 import *
from scan_analysis import csvout
from signals import vector
from fit_early import Linear
def measure():
    ds=data();torch.set_num_threads(1)
    device='cuda';rows=[];seed=446
    ctrl=read(Path('old/fit/k15/controller.json'))
    for model in ['V2']+[a+'-'+b for a,b in CANDIDATES]:
        spec=read(Path(f'fit/{model}/model.json')) if model!='V2' else ctrl
        for m in (1,2,3,5,7,10,14):
            if model=='V2':
                h=spec['models'][str(m)]; head=dict(mu=h['mean'],sd=h['std'],layers=[[h['w'],h['b']]])
            else:head=spec['heads'][str(m)]
            cpu=bind(head,'cpu');gpu=bind(head,device)
            arr=tensor(ds['x'][:96,:m]);ctx=tensor(ds['ctx'][:96]);ids=ds['prefix'][:96]
            signals=vector(arr,'F',array=torch) if model=='V2' else features(arr,ctx,spec['features'],tensor(spec['book']))
            method='logit' if model=='V2' else spec['method']
            assert signals.shape[0]==96
            ref=survival(apply(cpu,signals),method)
            packed=[(w.numpy(),b.numpy()) for w,b in cpu[2]]
            mu,sd=cpu[0].numpy(),cpu[1].numpy()
            a=signals[:1].cuda();out=ref[:1].cuda()
            def launch():out.copy_(survival(apply(gpu,a),method))
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(5):launch()
            torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):launch()
            for i in range(96):
                xx=signals[i:i+1].numpy()
                a.copy_(signals[i:i+1]);torch.cuda.synchronize()
                s,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                s.record();graph.replay();e.record();e.synchronize()
                gpu_us=s.elapsed_time(e)*1000
                assert torch.allclose(out.cpu(),ref[i:i+1],atol=4e-5,rtol=5e-5)
                start=time.perf_counter_ns()
                z=((xx-mu)/sd).clip(-12,12)
                for j,(w,b) in enumerate(packed):z=(z if not j else np.maximum(z,0))@w+b
                z=1/(1+np.exp(-z.clip(-40,40)))
                if method=='hazard':z=np.cumprod(z,axis=1)
                elif method not in ('direct','weighted'):z=np.minimum.accumulate(z,1)
                cpu_us=(time.perf_counter_ns()-start)/1e3
                assert np.allclose(z,ref[i:i+1].numpy(),atol=4e-5)
                start=time.perf_counter_ns();t=survival(apply(cpu,signals[i:i+1]),method);orig_us=(time.perf_counter_ns()-start)/1e3
                start=time.perf_counter_ns();q=survival(apply(cpu,signals),method);batch_us=(time.perf_counter_ns()-start)/96000
                if i>=8:rows.append(dict(model=model,m=m,prefix=ids[i],gpu_graph_us=gpu_us,numpy_us=cpu_us,torch_us=orig_us,batched_cpu_us_per_sample=batch_us))
        print(model,flush=True)
    csvout(Path('analysis/bench.csv'),rows)
    write(Path('ops/bench.done'),dict(trials=len(rows),gpu=torch.cuda.get_device_name(),uuid=os.environ['MOTIVATION_GPU'],source=file_hash(Path(__file__))))
if __name__=='__main__':measure()
