                if at_div:
                    import strict
                    measures=[];records=[];data=[]
                    def call(method,tag,chain=None):
                        strict.clear()
                        r=branch(method,force=chain);r['label']=tag
                        r['ties']=control.pop('tie_probe')
                        raw=control.pop('audit_logits')
                        views=strict.get(r['verify_width'])
                        r['tap_count']=len(views)
                        r['raw_first']=digest(raw[:1])
                        records.append(r);data.append((views,raw))
                        return r
                    def compare(i,j,tag):
                        a,x=data[i];b,y=data[j];p=records[i];z=records[j]
                        m=next((i for i,(l,r) in enumerate(zip(p['cand'],z['cand'])) if l!=r),min(len(x),len(y)))
                        assert m>0
                        desc=strict.describe(a,b,m)
                        same={key:p[key]==z[key] for key in 'output n target_kv draft_kv checkpoint page_hash ring valid_logits'.split()} if p['n']==z['n'] and p['n']<=m else {}
                        log=strict.stats(x[:m],y[:m])
                        measures.append(dict(**desc,label=tag,i=i,j=j,common=m,logits=log,same=same,top_equal=p['top'][:m]==z['top'][:m]))
                        if tag in ('repeat','suffix'):
                            assert same and all(same.values()) and not desc['first'] and not log['ne'],(tag,same,desc['first'])
                    p=call(src,'native');base=p['cand'];m=p['n']
                    call(src,'repeat',base);compare(0,1,'repeat')
                    if m<len(base):
                        bad=base[:m]+[(v+97)%100000 for v in base[m:]]
                        if bad[m]==p['top'][m-1]:bad[m]+=1
                        call(src,'suffix',bad);compare(0,-1,'suffix')
                    if snap.initial_ring[0] and not snap.initial_ring[2]:
                        control['merge_test']=True
                        call(src,'early-merge',base)
                        control['merge_test']=False
                        compare(0,len(records)-1,'early-merge')
                    if len(tok) in (1,2):
                        widthlist=list(range(2,17)) if len(tok)==1 else [3,4,8,9]
                        chain=[tok[-1]]+([429,1179,11] if len(tok)==1 and key.endswith('-02') else ([303,364,11] if len(tok)==2 else base[1:]))
                        if len(tok)==1:
                            chain=call('fixed15','reference-chain')['cand']
                        chain=(chain+[213]*16)[:16]
                        anchor_idx=len(records);idx={}
                        for w in widthlist:
                            idx[w]=len(records);call('fixed'+str(w-1),'width',chain[:w])
                            if w>widthlist[0]:compare(anchor_idx,idx[w],'sweep')
                            if w in (3,4,8,9):
                                if w!=3:compare(idx[{4:3,8:4,9:8}[w]],idx[w],'boundary')
                                if w in (3,4) and key.endswith('-02') or w==8 and key.endswith('-06'):
                                    torch.save(data[idx[w]],fn.with_suffix('.w'+str(w)+'.pt'))
                        doc['layers']=list(data[0][0])
                    doc['rows']=records;doc['measurements']=measures
                    del data
