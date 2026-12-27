"""CPU only. Read exactly the question column from the archived GSM8K test file."""
import os,json,random,sys,hashlib,struct
from pathlib import Path
from pyarrow.parquet import read_table
from transformers import AutoTokenizer
def digest(x):
    return hashlib.sha256(x).hexdigest()
def write(f,x):
    data=json.dumps(x,sort_keys=True,separators=(',',':')).encode()
    if f.exists(): assert f.read_bytes()==data
    else: f.write_bytes(data)
def main(paths):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in ('','-1')
    root=Path(__file__).resolve().parents[1]/'data'
    src=root/'gsm8k-test.parquet'
    sig=digest(src.read_bytes())
    assert sig=='ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59'
    old=json.loads((root/'old_ids.json').read_bytes())
    assert len(old)==256
    text=read_table(src,columns=['question'],use_threads=False).column(0).to_pylist()
    assert len(text)==1319
    choices=list(range(272,1319))
    random.Random(446).shuffle(choices)
    seen=set(' '.join(x.split()) for x in text[:272])
    fresh=[]
    for i in choices:
        t=' '.join(text[i].split())
        if t not in seen:
            fresh.append(i);seen.add(t)
    groups=dict(test=list(range(256)),warm=list(range(256,272)),dev=fresh[:104],qual=fresh[104:136])
    for m,p in zip(('9B','4B'),paths,strict=True):
        tok=AutoTokenizer.from_pretrained(p,local_files_only=True)
        data={}; panel={}; allhash=set()
        for name,indices in groups.items():
            data[name]=[];panel[name]=[]
            for i in indices:
                value=tok.apply_chat_template([dict(role='user',content=text[i])],add_generation_prompt=True,enable_thinking=False,tokenize=False)
                ids=tok(value,add_special_tokens=False).input_ids
                h=digest(struct.pack('<%dI'%len(ids),*ids))
                item=dict(id=f'gsm8k_{i:04d}',prompt_tokens=len(ids),input_sha256_uint32le=h)
                if name=='test':assert item==old[i],(m,i)
                if name in ('dev','qual'): assert h not in allhash
                allhash.add(h); panel[name].append(item); data[name].append(dict(item,input_ids=ids))
        write(root/f'{m}.private.json',data)
        write(root/f'{m}.panel.json',dict(panel=panel,seed=446,revision='740312add88f781978c0658806c59bc2815b9866',parquet=sig))
        print(m,'test=256 exact,dev=104 separate,qual=32,warm=16',[(n,max(x['prompt_tokens'] for x in a),max(sum(x['prompt_tokens'] for x in a[i:i+13]) for i in range(len(a)))) for n,a in panel.items()])
if __name__=='__main__':main(sys.argv[1:])
