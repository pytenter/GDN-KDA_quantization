"""Update the audited example table and verify every local link."""
from initial import *
import re
r=Q/'AUDIT.md';s=r.read_text().split('## 5　对吞吐的影响')[0].split('| 提示 |')[0]
s+='| 提示 | 原 C9-11 | 原 S+1 | 调整后 C9-11 | 调整后 S+1 | 原分叉 → 新分叉 |\n|---|---:|---:|---:|---:|---:|\n'
rows=list(csv.DictReader((Q/'rep3_cases.csv').open()))
assert len(rows)==4
for v in rows:
 def entry(side):
  return v[side+'_len']+'（'+format(float(v[side+'_repeat']),'.3f')+'%）'
 data=[entry(k)for k in ('old_c9','old_s1','new_c9','new_s1')]
 s+='| '+' | '.join([v['key'],*data,v['original_first']+' → '+(v['new_first']if int(v['new_first'])else '全程相同')])+' |\n'
r2=sum(int(v['new_equal']=='True') for v in rows)
s+='\n'+('四道题最终仍然全部分叉。三道分叉推迟，一道提前。两道 32K 题的高重复现象明显缓解，8K 的 he-speed8-00 仍重复到上限。' if r2==0 else f'4 题里 {r2} 题全程一致。')+'4096 表示触顶，其余均正常结束。短程对齐不保证整段一致。\n'
s+=(Q/'closing.txt').read_text()
for path in re.findall(r'\]\(([^)]+)\)',s):
 assert (Q/path).is_file(),path
r.write_text(s)
for root in [Q,Path(__file__).parent]:
 for f in root.glob('*.py'):compile(f.read_text(),str(f),'exec')
files=[f for f in Q.rglob('*')if f.is_file() and f.name not in ('.DS_Store','audit_sha256.txt') and '__pycache__' not in f.parts and 'cache' not in f.parts]
files.extend(f.resolve() for f in Path(__file__).parent.iterdir() if f.is_file() and f.name!='.DS_Store')
(Q/'audit_sha256.txt').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+os.path.relpath(f,Q)+'\n' for f in sorted(set(files))))
print('hashes',len(files))
