import json,csv
from collections import Counter,defaultdict
from datetime import datetime
def loadcheck(root):
    path=root/'logs/telemetry.jsonl'
    end=(root/'02_holdout/audited.json').stat().st_mtime
    n=bad=warn=0
    mem=defaultdict(list);temps=defaultdict(list);clocks=defaultdict(list)
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                x=json.loads(line)
                if datetime.fromisoformat(x['utc']).timestamp()>end:continue
                n+=1
                if 'warning' in x:warn+=1
                counts=Counter(r.split(',')[0].strip() for r in x.get('compute-apps',[]) if r.strip())
                if any(v>1 for v in counts.values()):bad+=1
                for r in x.get('gpu',[]):
                    fields=next(csv.reader([r],skipinitialspace=True))
                    mem[fields[0]].append(int(fields[2]));temps[fields[0]].append(int(fields[4]))
                    if int(fields[3])>40:clocks[fields[0]].append(int(fields[5]))
            except (KeyError,ValueError,IndexError):warn+=1
    return dict(samples=n,multi_process_samples=bad,failures=warn,
                peak_mib={k:max(v) for k,v in mem.items() if v},max_temp={k:max(v) for k,v in temps.items() if v},
                active_sm_mhz={k:[min(v),max(v)] for k,v in clocks.items() if v})
