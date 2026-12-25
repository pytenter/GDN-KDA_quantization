"""Independent check of the four primary contrasts, using only requests.csv and reported tables."""
from pathlib import Path
import csv, math, sys
from collections import defaultdict
import numpy as np

root = Path(sys.argv[1] if len(sys.argv)>1 else 'SPEED_TAU40_Results')
def load(name):
    with (root/(name+'.csv')).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))
def check(x,y):
    if not math.isclose(float(x), float(y), abs_tol=1e-7, rel_tol=1e-9):
        raise ValueError((x,y))
requests = load('requests')
assert len(requests)==len({r['job_id'] for r in requests})==1024
pool=defaultdict(dict)
for x in requests:
    key=(x['model'],x['dataset'],x['gpu'],x['stratum'],x['unit'])
    assert x['arm'] not in pool[key] and x['fresh']==x['ids_equal']=='1'
    pool[key][x['arm']]=x
assert len(pool)==128
for k,block in pool.items():
    assert len(block)==8
    assert len({(x['input_tokens'],x['output_tokens'],x['stop'],x['decode_tokens']) for x in block.values()})==1
rng=np.random.Generator(np.random.PCG64(446))
rates={(x['model'],x['dataset'],x['arm'],x['metric']):x for x in load('rates')}
effects={(x['model'],x['dataset'],x['reference'],x['metric']):x for x in load('effects')}
for band in ['8K','32K']:
    cards=('0','1')
    weights={(g,'Q'+str(j)):rng.multinomial(4,[.25]*4,50000) for g in cards for j in range(1,5)}
    for model in ('9B','4B'):
        times={}
        for g in cards:
            sums=np.zeros((50000,2))
            for j in range(1,5):
                stratum='Q'+str(j)
                units=sorted(k for k in pool if k[:-1]==(model,band,g,stratum))
                assert len(units)==4
                for i,k in enumerate(units):
                    assert pool[k]['Fixed']['method']==('fixed4' if (model,band)==('9B','32K') else 'fixed5')
                    for z,a in enumerate(('Fixed','TAU40')):
                        sums[:,z]+=weights[g,stratum][:,i]*float(pool[k][a]['decode_seconds'])
            times[g]=sums
        gains=100*(np.sqrt((times['0'][:,0]*times['1'][:,0])/(times['0'][:,1]*times['1'][:,1]))-1)
        interval=np.percentile(gains,[.625,99.375])
        row=effects[model,band,'Fixed','decode']
        check(interval[0],row['low98_75'])
        check(interval[1],row['high98_75'])
        for metric,n,t in [('decode','decode_tokens','decode_seconds'),('e2e','output_tokens','seconds')]:
            def speed(a,gpu=None):
                q=[x for x in requests if (x['model'],x['dataset'],x['arm'])==(model,band,a) and (gpu is None or x['gpu']==gpu)]
                assert len(q)==(32 if gpu is None else 16)
                return sum(int(x[n]) for x in q)/math.fsum(float(x[t]) for x in q)
            for arm in block:
                check(speed(arm), rates[model,band,arm,metric]['tps'])
                for ref in ['AR','Fixed']:
                    ratio=math.prod(speed(arm,g)/speed(ref,g) for g in cards)**.5
                    check(ratio, rates[model,band,arm,metric]['paired_x'+ref])
                if arm!='TAU40':
                    ratio=math.prod(speed('TAU40',g)/speed(arm,g) for g in cards)**.5
                    check(100*(ratio-1),effects[model,band,arm,metric]['gain_pct'])
        print(model,band,'TAU40/Fixed gain {:.3f}% [{:.3f}%, {:.3f}%]'.format(float(row['gain_pct']),*interval))
print('PASS 1024 measured rows, 128 blocks, 64 rates, 56 stratified contrasts and all four simultaneous intervals')
