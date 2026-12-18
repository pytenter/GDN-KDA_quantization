                if at_div:
                    import taps
                    methods_short=['lean11','svip-plus']
                    records=[];replicas=[];measurements=[]
                    def call(m,tag,cand=None):
                        r=branch(m,force=cand)
                        r['label']=tag
                        records.append(r)
                        a=taps.get(r['n'])
                        ll=control.pop('audit_logits')
                        replicas.append((a,ll))
                        return r
                    x=call('lean11','candidate');y=call('svip-plus','svip')
                    origin=methods_short.index(src)
                    p=records[origin];w=p['k'];base=p['candidates']
                    def compare(i,j,label):
                        r,s=records[i],records[j]
                        a,l=replicas[i];b,q=replicas[j]
                        m=next((pos for pos,(u,v) in enumerate(zip(r['candidates'],s['candidates'])) if u!=v),min(len(l),len(q)))
                        m=min(m,r['n'],s['n'])
                        a={key:v[:m] for key,v in a.items()};b={key:v[:m] for key,v in b.items()}
                        st=taps.describe(a,b)
                        st.update(label=label,common=m,logit_max_abs=float((l[:m]-q[:m]).abs().max()),same_top=r['top'][:m]==s['top'][:m],same={k:r[k]==s[k] for k in fields})
                        measurements.append(st)
                    fields='output valid_logits checkpoint page_hash next_seed target_kv draft_kv n ring'.split()
                    compare(0,1,'policy')
                    repeat=call(src,'forced-replay',base)
                    compare(origin,2,'replay')
                    bad=base[:]
                    if p['n']<len(base):
                        i=p['n']
                        for j in range(i,len(base)):
                            bad[j]=(base[j]+97)%100000
                            if bad[j]==p['top'][j-1]:bad[j]+=11
                        call(src,'rejected-tail',bad)
                        compare(origin,len(records)-1,'rejected-tail')
                    # Re-verify identical shared rows at a different width. Keep all common inputs fixed.
                    z=w+1 if w<15 else w-1
                    alt=(base+[234])[:z+1]
                    call('fixed'+str(z),'different-width',alt)
                    compare(origin,len(records)-1,'different-width')
                    doc['rows']=records;doc['layers']=list(replicas[0][0]);doc['measurements']=measurements
                    del replicas
