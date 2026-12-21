"""Append-only robustness checks using the already sealed labels. No text in the release."""
import json,csv,hashlib,os,math,itertools,statistics
from pathlib import Path
from collections import Counter
def read(f):return json.load(open(f))
def rows(f):return list(csv.DictReader(open(f)))
def save(p,d):
 with open(p,'w',newline='') as f:
  w=csv.DictWriter(f,list(d[0]),lineterminator='\n');w.writeheader();w.writerows(d)
def contains(pat,source):
 return any(source[i:i+len(pat)]==pat for i in range(len(source)-len(pat)+1) if source[i]==pat[0])
def derive():
 xs=read('private/inputs.json')
 r=[]
 for z in rows('fixed/panel.csv'):
  key=z['key'];a=int(z['anchor'])
  data=read('raw/AR/'+key+'.json');y=data['ids'];lead=y[a:a+15]
  assert len(lead)==15
  source=xs[key];prev=y[:a]
  nr=len(y)-3
  repeat=1-len(set(zip(y,y[1:],y[2:],y[3:])))/nr
  r.append(dict(key=key,anchor=a,prefix_sha=z['prefix_sha'],end=data['finish']['type'],output_repeat4=repeat,in_output=int(contains(lead,prev)),in_prompt=int(contains(lead,source))))
 save('release/diagnostic_labels.csv',r)
def report(folder):
 r=rows(folder/'diagnostic_labels.csv')
 allrows=rows(folder/'chains.csv')
 mat={(x['prefix_sha'],x['q']):int(x['L15']) for x in allrows}
 cats=[
 ('all',lambda x:True),('natural_eos',lambda x:x['end']=='stop'),
 ('length_cap',lambda x:x['end']=='length'),
 ('already_in_output',lambda x:x['in_output']=='1'),
 ('new_to_output',lambda x:x['in_output']=='0'),
 ('in_prompt',lambda x:x['in_prompt']=='1'),
 ('new_to_prompt_and_output',lambda x:x['in_output']==x['in_prompt']=='0'),
 ('natural_eos_and_new',lambda x:x['in_output']==x['in_prompt']=='0' and x['end']=='stop')]
 out=[]
 for band in ['8K','32K']:
  group=[x for x in r if ('speed'+band[:-1]+'-') in x['key']]
  assert len(group)==(127 if band=='8K' else 119)
  for cat,f in cats:
   keep=[x for x in group if f(x)]
   record=dict(length=band,subset=cat,n=len(keep),prompts=len(set(x['key'] for x in keep)))
   for q in 'ABCD':
    vals=[mat[x['prefix_sha'],q] for x in keep]
    record[q]=statistics.mean(vals) if vals else 'NA'
    record[q+'_all15']=vals.count(15)
   out.append(record)
 save(folder/'diagnostic_slices.csv',out)
if __name__=='__main__':
 import sys
 if sys.argv[1]=='private':derive()
 else:report(Path(sys.argv[1]))
