"""Second implementation of point estimates using raw token/time sums and geometric means."""
from collections import defaultdict
from statistics import geometric_mean
from math import isclose
from plan import need,MODELS,TASKS,ARMS,SD,REF
def independently(rows,stats):
    rates={(x['model'],x['dataset'],x['arm']):x for x in stats['rates']}
    gains={(x['model'],x.get('dataset',x.get('scope')),x['arm'],x['metric']):x['gain_vs_040_pct'] for key in ['aggregate','effects'] for x in stats[key]}
    def eq(a,b):
        need(isclose(a,b,rel_tol=1e-10,abs_tol=1e-8),f'point estimate disagreement {a} vs {b}')
    for metric,clock,counts in [('decode','decode_seconds','decode_tokens'),('e2e','seconds','output_tokens')]:
        buckets=defaultdict(lambda:[0,0.])
        for x in rows:
            b=buckets[x['model'],x['dataset'],x['arm'],x['gpu']]
            b[0]+=int(x[counts])
            b[1]+=float(x[clock])
        def ratio(m,d,a,b):
            c,t=buckets[m,d,a,'0']
            v,u=buckets[m,d,b,'0']
            q,e=buckets[m,d,a,'1']
            f,h=buckets[m,d,b,'1']
            return ((c/t)/(v/u)*(q/e)/(f/h))**.5
        for m in MODELS:
            for d in TASKS:
                for a in ARMS:
                    n,t=buckets[m,d,a,'0']
                    k,u=buckets[m,d,a,'1']
                    eq((n+k)/(t+u),rates[m,d,a][metric+'_tps'])
                    eq(ratio(m,d,a,'AR'),rates[m,d,a][metric+'_xAR'])
        for a in SD:
            joint=defaultdict(list)
            for m in MODELS:
                vals={d:ratio(m,d,a,REF) for d in TASKS}
                vals['short3']=geometric_mean([vals[d] for d in ('MT','GSM','HE')])
                vals['speed_dev']=(vals['8K']*vals['32K'])**.5
                vals['four']=geometric_mean([vals[d] for d in ('MT','GSM','HE','speed_dev')])
                for key,y in vals.items():
                    eq(100*(y-1),gains[m,key,a,metric])
                    joint[key].append(y)
            for scope in ('short3','speed_dev','four'):
                eq(100*(geometric_mean(joint[scope])-1),gains['both',scope,a,metric])
    for b in stats['best_observed']:
        x=max(gains[b['model'],b['scope'],a,b['metric']] for a in SD)
        eq(x,b['best_gain_vs_040_pct'])
        eq(x/(1+x/100),b['loss_040_vs_best_pct'])
