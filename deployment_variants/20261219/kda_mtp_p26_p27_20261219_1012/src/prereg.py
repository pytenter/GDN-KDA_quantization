"""Freeze the old-kernel calibration BEFORE the first candidate launch."""
from runner import read,put,h
from pathlib import Path
import sys,statistics,math
def calibrate(tag):
 d=Path('ops')/tag
 assert (d/'exit.rc').read_text().strip()=='0'
 z=[read(p) for p in sorted(d.glob('*.micro.json'))]
 assert len(z)==8 and all(r['done'] and r['plan']['fold']=='0' for r in z)
 x=[r['rows'][0]['mla'] for r in z]
 for r in z:
  print(r['key'],r['turn'],r['prefix'],r['rows'][0]['n'],{a:round(statistics.median(t['inner'][a] for t in r['rows'] if t['kind']=='event' and t['rep']>0),4) for a in ['mla','model']})
 # Allow one additional independent BF16 rounding contribution per arm.
 # Absolute floor accounts for a last-bit BF16 change at tiny activations.
 limits={n:max(f,2*max(r[n] for r in x)) for n,f in [('rel_l2',0.004),('max_abs',0.0001)]}
 limits['lse_abs']=0.00025
 print('old vs float32',max(r['rel_l2'] for r in x),max(r['max_abs'] for r in x),'limits',limits)
 assert not Path('frozen/protocol.json').exists()
 put('frozen/protocol.json',dict(ref='ead4813f242b34080ccc6c12b7b7e7493914d5c2',revision='fa4e669bee2a4393c56aa8ed05a7c667897f9590',queue_sha=h(Path('frozen/online.csv').read_bytes()),anchors_sha=h(Path('frozen/micro.json').read_bytes()),baseline=tag,prior=[h(p.read_bytes()) for p in sorted(d.glob('*.micro.json'))],old_errors=x,limits=limits,rule='per snapshot require error <= max(tolerance,2x own old reference error) and LSE absolute <= 0.00025; exact forced target scores, acceptance, state and delivered stream',shots=21,repetitions=2,select_on=[0],holdout_dev=[1,2,3],ratio='per-shot extension_ms candidate/old; snapshot median then geometric means by prompt, cell and across four cells. within 1% use paired wall then fewer splits',depths=list(range(1,16)),splits=[0,8,16,32],target_splits=16,ring=32,ar='aligned',backend='triton',graphs=True,history='full',tp=1,batch=1,cap=4096,eos=156895,seed=1,bootstrap_seed=20261218,bootstrap=10000,primary='speed32 B03/O03 decode'))
if __name__=='__main__':calibrate(sys.argv[1])
