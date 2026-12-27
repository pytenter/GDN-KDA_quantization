"""Generate a small, checked P0-D overlay. Original engine and runtime remain read-only."""
from pathlib import Path
from hashlib import sha256
import difflib,sys,os,ast,json
sources={
 'snap_aligned':'daad917a7bafd452438f60ce114dc6ad2818dc451d7d662c289fb2211bc649e4',
 'coherent':'343e545d67bb66bbcd9d456fe342014c81eb7d0f2a4b59c502f9f6e764275566',
 'align_attention':'d7aa27d7ccc0c82b3ae88fbc6a7db31a45b44656d866d765fea6b6e089839142',
 'numeric':'80840ff29885cd40b012aff2e6324e3434747d6ba4485faad5758ba0a0f82817',
 'attention':'368419b1c8f4849a9a9ccca44c749383c1ad49f7d8ad5928388e0b0e40c7b9d8',
 'draft_grouped':'f1082d5b93ada0e5365c83d03a61d591ff0d4bdfb21d8ed7a5048dbfe0e81b0b'}
def replace(a,b,n=1):
 global s
 assert s.count(a)==n,(a,s.count(a))
 s=s.replace(a,b)
def change(module,original):
 global s
 s=original
 if module in ('snap_aligned','coherent'):
    replace('O,length,','O,Valid,length,')
    replace(' for i in range(0,length):',' nlive=length if Valid is None else tl.minimum(length,tl.load(Valid+seq))\n  for i in range(0,nlive):' if module=='coherent' else ' nlive=length if Valid is None else tl.minimum(length,tl.load(Valid+seq))\n for i in range(0,nlive):')
    indent='  ' if module=='coherent' else ' '
    a=s.index('nlive=length')
    s=s[:a]+s[a:].replace('\n'+indent+'for i in range(0,nlive):','\n'+indent+'if Valid is not None:\n'+indent+' for j in range(nlive,length):\n'+indent+'  tl.store(O+((row0+j)*32+hv)*128+sv,tl.full((BV,),0.,tl.float32))\n'+indent+'for i in range(0,nlive):')
    s="active_widths=None\n"+s
    if module=='coherent':
        replace("kw['out'],L,","kw['out'],None if ar else active_widths,L,")
    else: replace("kw['dt_bias'],out,L,","kw['dt_bias'],out,active_widths,L,")
    replace('slot=tl.load(Slot)', '''seq=tl.program_id(2)
 row0=seq*length
 slot=tl.load(Slot+seq)''')
    for arg in 'K V Q A B'.split():
        replace(f'{arg}+i*{arg}S',f'{arg}+(row0+i)*{arg}S')
    replace('O+(i*32','O+((row0+i)*32')
 if module=='snap_aligned':
    replace('Unit of work is B=1.','Each z-program owns a request, with separate checkpoint and scatter indices.')
    replace('tl.load(ISlot)','tl.load(ISlot+seq)')
    replace('src.numel()==dst.numel()==1','src.numel()==dst.numel() and src.is_contiguous() and dst.is_contiguous()')
    replace("L=v0.numel()//4096","N=src.numel(); L,rem=divmod(v0.numel(),4096*N)\n    assert not rem and 1<=N<=13")
    replace('.view(L,n)', '.view(N*L,n)')
    replace('[(32,16)]','[(32,16,N)]')
 elif module=='coherent':
    replace('pos=tl.load(WP)','pos=tl.load(WP+seq)')
    replace('tl.load(Flush)','tl.load(Flush+seq)')
    replace("L=q.shape[0]","N=kw['ssm_state_indices'].numel(); L,rem=divmod(q.numel(),2048*N)\n assert 1<=N<=13 and not rem and kw['ssm_state_indices'].is_contiguous()")
    replace("and kw['ssm_state_indices'].numel()==1","and q.shape[0]==N*L")
    replace("==L*2048 and v.numel()==L*4096","==N*L*2048 and v.numel()==N*L*4096")
    replace('[(32,128//BV)]','[(32,128//BV,N)]')
    replace('x.shape==(1,8192)',"x.shape==(kw['ssm_state_indices'].numel(),8192)")
    replace('one-row SGLang','ordinary SGLang')
 elif module=='align_attention':
    replace('group=tl.program_id(0)','seq=tl.program_id(0)//4\n group=tl.program_id(0)%4')
    replace('tl.load(Ptr)','tl.load(Ptr+seq)')
    replace('tl.load(Ptr+1)','tl.load(Ptr+seq+1)')
    replace('Q+r[:,None]*SQ','Q+(seq*w+r[:,None])*SQ')
    replace('(z[:,None]-prefix)*S','(seq*w+z[:,None]-prefix)*S',2)
    replace('off=(r*16+h)','off=((seq*w+r)*16+h)')
    replace('w=len(q)','B=ptr.numel()-1\n w,r=divmod(len(q),B)\n assert 1<=B<=13 and not r and 1<=w<=16')
    replace('if scratch is None:', 'if scratch is None or scratch[0].size(0)<len(q):')
    replace('torch.empty((16,16,32,','torch.empty((len(q),16,32,',2)
    replace('scan[(4,triton','scan[(4*B,triton')
    replace('reduce[(16*w,)]','reduce[(16*w*B,)]')
 elif module=='numeric':
    replace('i=tl.arange(0,16);','i=tl.program_id(1)*16+tl.arange(0,16);')
    replace('1<=len(x)<=16','1<=len(x)<=13*16')
    replace('triton.cdiv(n,64),)', 'triton.cdiv(n,64),triton.cdiv(len(x),16))')
 elif module=='attention':
    replace('1 <= batch <= 2','1 <= batch <= 13')
    replace('((2, len(LAYERS)', '((13, len(LAYERS)',2)
    replace('SPLITS = 16','SPLITS = 32')
    # The aligned strided implementation actually does the work. Avoid retaining unused MLA scratch.
    a=s.index('        heads, tokens, warps =')
    b=s.index('        def grouped',a)
    s=s[:a]+s[b:]
 elif module=='draft_grouped':
    replace('qo.numel() == kv.numel() == 2','2 <= qo.numel() == kv.numel() <= 14')
    replace('== width and dim','== width * (qo.numel()-1) and dim')
    replace('splitter = FP32Split(1,','splitter = FP32Split(self.req_to_token_pool.size,')
    replace('captured[width]', 'captured[width,qo.numel()-1]')
 ast.parse(s)
 return s
def main(source,dest):
 dest.mkdir(exist_ok=True,parents=True)
 diff=''; ids={}
 for m,h in sources.items():
    name=m+'.py';orig=(source/name).read_bytes()
    assert sha256(orig).hexdigest()==h,name
    updated=change(m,orig.decode())
    dest_file=dest/name
    if dest_file.exists():assert updated==dest_file.read_text()
    else:dest_file.write_text(updated)
    ids[m]=[h,sha256(updated.encode()).hexdigest()]
    diff+=''.join(difflib.unified_diff(orig.decode().splitlines(True),updated.splitlines(True),'a/'+name,'b/'+name))
 (dest/'changes.diff').write_text(diff)
 (dest/'sources.json').write_text(json.dumps(ids,indent=2))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))

