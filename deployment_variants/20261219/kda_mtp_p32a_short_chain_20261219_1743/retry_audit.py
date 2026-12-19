"""Read only qualification scores from failed and corrected smoke captures.
Do not keep prompt text, hidden vectors or arrays of token IDs.
"""
from learn import *
def audit(d,failed,ok):
    a={v['prefix_sha']:v for v in stream(d/'trajectory.jsonl.gz')}
    bank=read(d/'short.json');out=[]
    def trials(p):
        r={}
        for f in p.glob('smoke-*.json'):
            z=read(f)
            for v in z['branches']:
                if v['kind']=='qualification' and v['policy'].startswith('E') and v['policy']!='EF0':
                    r[z['prefix_sha'],v['policy']]=v
        return r
    r1=trials(failed);r2=trials(ok)
    assert r1.keys()==r2.keys() and len(r1)==24
    for (u,key) in sorted(r1):
        row=a[u];b=bank[str(row['fold'])];model=b['models'][key[1:]+'_2']
        fields=model['features']
        x=np.array([row[k] for k in fields])
        assert fields[4]=='pmean2'
        q=model_prob(x,model);x[4]*=2
        wrong=model_prob(x,model)
        v=r1[u,key]['value'];w=r2[u,key]['value'];cut=b['cost'][row['band']]['q3']
        assert abs(q-w)<5e-5 and abs(wrong-v)<5e-5
        out.append(dict(key=row['key'],pos=row['pos'],prefix_sha=u,policy=key,threshold=cut,old_v=v,sum_replay=wrong,corrected_v=w,mean_replay=q,error_corrected=abs(w-q),error_sum=abs(v-wrong),choice_changed=int((v>cut)!=(w>cut))))
    write(d/'retry_audit.csv',out)
    print(len(out),sum(r['choice_changed'] for r in out),max(r['error_corrected'] for r in out),max(r['error_sum'] for r in out))
if __name__=='__main__':audit(*map(Path,sys.argv[1:4]))
