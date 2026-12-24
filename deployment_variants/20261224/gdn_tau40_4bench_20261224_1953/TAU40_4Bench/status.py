"""Read-only status of materialized jobs. No inference or imports from the GPU environment."""
import sys
from plan import *
def inspect_run(root):
    print('Batch',root.name)
    if not (root/'identity.json').is_file():
        raise SystemExit('Batch not initialized. Inspect preparation output.')
    if not (root/'status.json').is_file():
        print('No status yet. Check driver log and master process.')
    else:
        print((root/'status.json').read_text().strip())
    grand=0
    for scope in SCOPES:
        d=folder(root,scope)
        if not (d/'jobs.csv').is_file():
            print(scope,'not staged');continue
        jobs=csvread(d/'jobs.csv')
        expected=[j for j in csvread(PACK/'jobs.csv') if j['scope']==scope]
        need(jobs==expected,'schedule mismatch')
        counts=Counter()
        for r in jobs:
            i=r['gpu']
            key=r['unit']+('-t'+r['turn'] if scope=='short' else '')
            band='speed32' if r['dataset']=='32K' else 'speed8'
            tag='run'+r['stage']+i
            filename='early:'+band+':'+key+':'+r['method']+':0.json'
            if (d/'deploy'/r['model']/'out'/tag/'requests'/filename).is_file():
                counts[i]+=1
        grand+=sum(counts.values())
        q=(d/'checks/qualification.json').exists()
        done=(d/'COMPLETED.json').exists()
        err=len(list((d/'deploy').glob('*/out/*/*.divergence.json')))
        print(f'{scope}: qualified={q}, verified={done}, divergences={err}')
        for i in '01':print(f"  GPU{i} receipts {counts[i]} / {len(jobs)//2}")
    print(f"Total formal receipts on disk: {grand} / 4160. Counts alone do not prove validity.")
    if (root/'DONE.json').is_file():
        done=rd(root/'DONE.json')
        need(grand==done['requests']==4160 and done['report']==digest(root/'tables/REPORT.md') and done['verified'],'inconsistent completion')
        print('DONE marker and report digest verified:',root/'tables/REPORT.md')
    else:print('No final DONE marker yet.')
if __name__=='__main__':
    inspect_run(Path(sys.argv[1] if len(sys.argv)>1 else os.environ['RUN']).resolve())
