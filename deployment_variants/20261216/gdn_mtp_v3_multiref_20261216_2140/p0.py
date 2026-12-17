from common import *
assert read(Z/'recheck.json')['final_checked'] and sha((R/'config.json').read_bytes())==read(Z/'manifest.json')['config_hash']
for f,v in read(R/'sources.json').items():assert sha((R/'src'/f).read_bytes())==v
oldtab=list(csv.DictReader((Z/'fork.csv').open()))
assert len(oldtab)==6630 and len({x['prefix']for x in oldtab})==221
assert read(R/'calibration.json')['clocks']==128340 and len(read(R/'calibration.json')['train_ids'])==128
cases={x['key']:x for x in read(R/'panel/new-test.json')['prompts']};assert len(cases)==32
assert len(natural(R/'out','stress',cases))==80 and len(natural(R/'out','ar',cases))==32
rows=natural(R/'out','natural',cases);assert len(rows)==960
picks=decompose(rows,'P0',['v3','double','stats','svip-tuned','stride'])
reg={}
for x in rows:
 if x['m'] not in refs or x['rep']!=0:continue
 k=x['key'];rec=dict(h=x['h'],length=x['length'],stop=x['finish'])
 if k in picks and x['m'] in ('lean','v3'):
  pos=picks[k];fn=next((R/'out'/f"natural-{x['device']}-0"/'rounds').glob('*:'+k+':'+x['m']+':0.json'))
  row=next((z for z in read(fn) if z['before']<pos<=z['after']),None)
  if row:rec.update(div=pos,before=row['before'],offset=pos-1-row['before'],token=x['ids'][pos-1],k=row['k'],ref=x['ids'][row['before']:pos])
 reg[k+':'+x['m']]=rec
store(X/'old.json',reg);store(Y/'P0_divergence.json',picks)
print('registered',picks)
