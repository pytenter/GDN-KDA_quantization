"""Independent check of the paired estimands against both audited device tables."""
import csv,hashlib,json,sys,math
from pathlib import Path
from collections import Counter, defaultdict
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def rd(p):return json.loads(p.read_bytes())
def same(x,y):
    if not math.isclose(float(x),float(y),rel_tol=1e-9,abs_tol=1e-8):raise ValueError((x,y))
def verify(root):
    if not __debug__:raise RuntimeError('Assertions required')
    root=root.resolve()
    dst=root/'share'
    assert rd(root/'ANALYZED.json')==dict(summary=digest(dst/'SHA256SUMS'),audit=digest(root/'QUEUE_AUDITED.json'))
    tag=digest(root/'identity.json')
    site=rd(root/'site.json')
    assert rd(root/'identity.json')['site']==digest(root/'site.json')
    assert rd(root/'QUEUE_AUDITED.json')==dict(n=2148,tag=tag,stages={'00_qual':24,'01_pilot':708,'02_holdout':1416})
    for line in (dst/'SHA256SUMS').read_text().splitlines():
        v,f=line.split('  ')
        assert Path(f).name==f and digest(dst/f)==v
    panel=Path(__file__).resolve().parent/'panel/manifest.csv'
    assert digest(panel)==site['plan']==rd(dst/'protocol.json')['manifest']
    tasks=read(panel);used=set()
    for phase,n in [('00_qual',24),('01_pilot',708),('02_holdout',1416)]:
        folder=root/phase
        audit=rd(folder/'audited.json')
        assert audit['n']==n and audit['run_tag']==tag
        pairs=defaultdict(dict)
        for g,m in enumerate(('9B','4B')):
            path=folder/f'gpu{g}.done.csv'
            assert digest(path)==audit['receipts'][path.name]
            rows=read(path)
            assert len(rows)==n//2
            for x in rows:
                assert (x['gpu'],x['model'],x['phase'],x['uuid'])==(str(g),m,phase,site['devices'][g])
                assert x['run_tag']==tag and x['audit_ok']==x['ids_equal']=='1'
                assert x['job_id'] not in used;used.add(x['job_id'])
                assert digest(root/x['raw'])==x['receipt_sha256']
                q=pairs[(m,x['dataset'],x['unit'])]
                assert x['arm'] not in q
                q[x['arm']]=x
        for q in pairs.values():
            assert set(q)=={'ar','svip-tuned','single104'}
            a,b,c=q['ar'],q['svip-tuned'],q['single104']
            assert {b['slot'],c['slot']}=={'1','2'} and b['ref_ar']==c['ref_ar']==a['job_id']
            assert all(a[k]==b[k]==c[k] for k in ['output_sha256','input_sha256','decode_tokens','output_tokens','stop'])
            assert c['tau']=='0.40'
        if phase=='00_qual':continue
        assert set(pairs)=={(m,x['suite'],x['id']) for x in tasks if phase.endswith(x['split']) for m in ('9B','4B')}
        table=read(dst/(phase+'_effects.csv'))
        assert len(table)==16
        data={(r['model'],r['dataset'],r['metric']):r for r in table}
        mech=read(dst/(phase+'_mechanism.csv'))
        assert len(mech)==6
        for m in ('9B','4B'):
            for metric,t,s in [('decode','decode_tokens','decode_seconds'),('e2e','output_tokens','seconds')]:
                macro=[1.,1.,1.]
                for d in ['RB','LF','AH','GM']:
                    if d=='GM':
                        speeds=[v**(1/3) for v in macro]
                    else:
                        subset=[w for (mm,dd,u),w in pairs.items() if (mm,dd)==(m,d)]
                        speeds=[]
                        for a in ['ar','svip-tuned','single104']:
                            rate=sum(int(v[a][t]) for v in subset)/sum(float(v[a][s]) for v in subset)
                            speeds.append(rate)
                        macro=[x*y for x,y in zip(macro,speeds)]
                        if metric=='decode':
                            w=next(x for x in mech if (x['model'],x['dataset'])==(m,d))
                            vs=[z for z in subset if int(z['ar'][t])]
                            assert len(vs)==int(w['valid'])
                            assert sum(float(z['svip-tuned'][s])>float(z['single104'][s]) for z in vs)==int(w['wins'])
                            k1=sum(int(z['svip-tuned']['depth_hist'].split()[0]) for z in subset)
                            same(w['svip_k1_pct'],100*k1/sum(int(z['svip-tuned']['rounds']) for z in subset))
                            same((100+float(w['delivered_gain_pct']))/(100+float(w['round_time_gain_pct'])),speeds[2]/speeds[1])
                    e=data[m,d,metric]
                    for name,y in zip(('ar_tps','svip_tps','dl_tps'),speeds):same(e[name],y)
                    same(e['gain_pct'],100*(speeds[2]/speeds[1]-1))
                    same(e['delta_tps'],speeds[2]-speeds[1])
                    assert float(e['lo95'])<=float(e['hi95']) and int(e['draws'])>=49500
    print('PASS | 24 probes + 2124 measured receipts | 708 matched triplets | 32 independent rate contrasts')
if __name__=='__main__':verify(Path(sys.argv[1]))
