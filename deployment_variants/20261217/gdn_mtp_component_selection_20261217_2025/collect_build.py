from plan_selection import *
def patch(f,x,y):
 s=f.read_text();assert s.count(x)==1,x;f.write_text(s.replace(x,y))
def base(d):
 d.mkdir(exist_ok=False)
 shutil.copytree(W/'src',d/'src',ignore=shutil.ignore_patterns('*.pyc','__pycache__'))
 for f in ['PROTOCOL.md','methods.json','plan.sha256.json']:shutil.copyfile(A/f,d/f)
 shutil.copyfile(W/'run.sh',d/'run.sh')
 patch(d/'run.sh','suite=online','suite=online\nif [[ "$ABL_MODE" = ar ]]; then suite=ar; fi')
 patch(d/'run.sh','export QUAL_CAP=64','export QUAL_CAP=64')
def collect(d):
 base(d)
 for f in ['tasks.json','new-test.json','input-tokens.json']:shutil.copyfile(B/'training'/f,d/f)
 cfg=read(W/'config.json')
 for g in bands:cfg['methods'][g]=['force15']
 save(d/'config.json',cfg)
 src=d/'src'
 patch(src/'dispatch3.py',"if kind.startswith('fixed'):continue","if kind.startswith('fixed') or kind=='force15':continue")
 f=src/'online3.py'
 patch(f,"if phase=='hi':return ms","if phase in ('hi','collect'):return ms")
 patch(f,"if phase=='smoke':cap=96","if phase=='smoke':cap=96\n        if phase=='collect':cap=192")
 patch(f,"    records=defaultdict(list)","    records=defaultdict(list)\n    lm=[]")
 patch(f,'        out=native_mtp(self,ids,pos,fb,*a,**kw)','        if not lm:lm.append(self.lm_head.weight)\n        out=native_mtp(self,ids,pos,fb,*a,**kw)')
 patch(src/'v3_segments.py','        self.carry=torch.empty_like(template.spec_info.hidden_states)','        self.carry=torch.empty_like(template.spec_info.hidden_states)\n        self.trpos=self.tokens.new_empty((depth-1,2))')
 patch(src/'v3_segments.py','            fb.out_cache_loc=locations[i]','            fb.out_cache_loc=locations[i]\n            self.trpos[i,0].copy_(fb.positions[0]);self.trpos[i,1].copy_(fb.input_ids[0])')
 patch(f,'                piece(v,v+1,True)','''                piece(v,v+1,True)
                active.setdefault('features',[]).append(segments.carry[0].clone())''')
 patch(f,'        if control.get(\'state\'):','''        if active.get("features"):
            hs=torch.stack(active.pop("features"))
            assert hs.shape==(14,4096) and hs.dtype==torch.bfloat16 and torch.isfinite(hs).all(),(hs.shape,hs.dtype)
            draft=info.draft_token.tolist(); pos=info.positions.tolist()
            pred=result.logits_output.next_token_logits.argmax(-1).tolist()
            points=segments.trpos.tolist()
            assert segments.tokens[0].tolist()==draft[1:] and len(pos)==len(pred)==16
            assert points==[[pos[i],draft[i+1]] for i in range(14)],(points,pos,draft)
            assert pos==list(range(pos[0],pos[0]+16))
            pp=segments.logits.float().softmax(-1).amax(-1).tolist()
            if not records[active["rid"]]:
                cross=[int(torch.nn.functional.linear(u[None],lm[0]).argmax())for u in hs[:3]]
                assert cross==draft[2:5],(cross,draft)
                active['reprojected']=cross
            with open(root/(active["rid"]+".bf16"),"ab") as fp:
                active['offset']=fp.tell()
                fp.write(hs.contiguous().view(torch.uint8).cpu().numpy().tobytes())
            active.update(points=points,candidates=draft,positions=pos,top=pred,p1=pp)
        if control.get('state'):''')
 patch(f,'            used=record["k"]','''            used=record["k"]
            n=int(out.accept_lens[0])
            L=next((j for j,(p,q) in enumerate(zip(record["candidates"][1:],record["top"])) if p!=q),15)
            assert n==L+1,(n,L,record["candidates"],record["top"])
            record.update(L=L,exposed=min(L+1,14))''')
 for f in src.glob('*.py'):compile(f.read_bytes(),str(f),'exec')
 seal(d)
if __name__=='__main__':collect(B/sys.argv[1])
