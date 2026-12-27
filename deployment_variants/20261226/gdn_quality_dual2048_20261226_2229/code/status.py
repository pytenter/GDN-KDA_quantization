"""Read-only filesystem status, no GPU probes."""
from pathlib import Path
import sys,time,json
root=Path(sys.argv[1])
if not root.is_dir():raise SystemExit('RUN missing')
total=0
for g,m in enumerate(('9B','4B')):
    lane=root/'lanes'/m
    subtotal=0
    for a,n in [('A0',1483),('A1',1483),('Spec',2966)]:
        out=lane/'deploy'/m/'out'/('quality'+m+a)
        fs=list((out/'requests').glob('*.json'))
        subtotal+=len(fs)
        print(f'GPU {g} {m}',a,len(fs),'/',n,'verified' if (lane/'checks'/('quality'+m+a+'.json')).exists() else 'pending')
        if list(out.glob('*.divergence.json')):print('ALERT: divergence; preserve private run')
    total+=subtotal
    print(m,subtotal,'/5932', 'complete' if (lane/'GENERATION_OK.json').exists() else 'incomplete')
    log=root/'logs'/(m+'.log')
    if log.exists():
        lines=log.read_text(errors='replace').splitlines()
        for line in reversed(lines):
            if line.startswith(('WAIT','CHECK','START','PASS','PROBES_OK','GENERATION_OK','GPU ')):
                print('Last event:',line[:160]);break
print('Formal generation',total,'/ 11864')
for key in ('GENERATION_OK.json','GSM8K_summary.csv','QUALITY_DONE.json'):
    print(key,(root/key).exists())
print('Isolated test cache (including canonical checks):',len(list((root/'private/he_scores').glob('*.json'))))
