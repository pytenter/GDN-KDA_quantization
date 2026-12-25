"""Report progress from private receipts. Never starts an engine."""
from pathlib import Path
from plan import rd,jobs,band
import sys,os
root=Path(sys.argv[1] if len(sys.argv)>1 else os.environ['RUN'])
for f in ['status.json','ops/progress.json','DONE.json']:
    if (root/f).is_file():print(f,rd(root/f))
for g in '01':
    n=0;bad=0
    for j in jobs():
        if j['gpu']!=g:continue
        k=j['unit'];d=root/'deploy'/j['model']/'out'/('run'+j['stage']+g)
        p=d/'requests'/('early:'+band(k)+':'+k+':'+j['method']+':0.json')
        if p.is_file():
            n+=1
            if rd(p)['assignment']!=j:bad+=1
    print('GPU',g,n,'/ 512 receipts, mismatched assignments',bad)
print('Divergence reports',len(list((root/'deploy').glob('*/out/*/*.divergence.json'))))
if not (root/'DONE.json').is_file():print('Pending final verification. Check the driver log and ops/ for failures.')
