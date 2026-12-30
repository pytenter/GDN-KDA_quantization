from design import *
import sys,time
q=Path(sys.argv[1])
print(q)
if (q/'DONE.json').is_file():print(rd(q/'DONE.json'))
elif (q/'FAILED.json').is_file() and (q/'FAILED.json').stat().st_mtime>=(q/'START.json').stat().st_mtime: print('FAILED',rd(q/'FAILED.json'))
else:print('Not yet verified. See driver.log and logs/.')
if (q/'jobs.csv').exists():
    counts=collections.Counter()
    for j in rows(q/'jobs.csv'):
        g=j['gpu'];stag=j['stage'];lab=tag(stag,j['shard'],j['method']=='ar')
        p=q/'deploy'/j['model']/'out'/lab/'requests'/rid(j['key'],j['method'],j['rep'])
        counts[g,stag,'done']+=int(p.is_file());counts[g,stag,'total']+=1
    for g,s in sorted({(g,s) for g,s,_ in counts}):print(g,s,counts[g,s,'done'],'/',counts[g,s,'total'])
