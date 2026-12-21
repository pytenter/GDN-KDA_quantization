import collections
from jobs4 import *
from tokenizers import Tokenizer
from itertools import product
tok=Tokenizer.from_file(os.environ['M']+'/tokenizer.json')
f=rd('input-tokens.json')
res={}
for k,v in Q.items():
 raw=tok.decode(f[k]['input_ids'],skip_special_tokens=False)
 txt=raw[len('<|im_start|>user\n'):-len('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')]
 assert hashlib.sha256(txt.encode()).hexdigest()==v['content_sha']
 trial=['','\n','\n\n',' ','  ','\n\n\n',' \n','\n ','\n\n ',' \n\n','\r\n','\r\n\r\n','\t']
 res[k]=next(([a,b] for a,b in product(trial,repeat=2) if hashlib.sha256((a+txt+b).encode()).hexdigest()==v['source_text_sha']),None)
dump('trim.json',res)
print(collections.Counter(str(v) for v in res.values()))
