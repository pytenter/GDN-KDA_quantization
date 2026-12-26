from design import *
import sys
d=Path(sys.argv[1])
if (d/'DONE.json').exists():print(rd(d/'DONE.json'))
elif (d/'events.jsonl').exists():print((d/'events.jsonl').read_text().strip().splitlines()[-1])
if (d/'protocol.json').is_file():
 site=rd(d/'protocol.json')['site']
 for st in scope(site):
    f=d/'checks'/(st+'.csv')
    if not f.exists():print(st,'pending');continue
    buckets=collections.defaultdict(list)
    for r in rows(f):buckets[int(r['gpu'])].append(r)
    for i,items in buckets.items():
        tags={(x['model'],x['tag']) for x in items}
        n=sum(len(list((d/'deploy'/m/'out'/tag/'requests').glob('*.json')))for m,tag in tags)
        ok=sum((d/'checks'/(tag+'.json')).is_file() for m,tag in tags)
        print(st,'GPU',i,n,'/',len(items),'verified blocks',ok,'/',len(tags))
