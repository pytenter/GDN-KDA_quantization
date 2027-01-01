"""Partial paired rates for monitoring only. Does not edit or certify any receipt."""
import json
from collections import defaultdict
from pathlib import Path
from suite import CARDS, SIZES, schedule, DL, SV

def show(root,ph):
    import worker as w
    if not (root/'identity.json').is_file():return
    for g,m in CARDS.items():
        records=defaultdict(dict)
        for j in schedule(ph,g):
            f=root/'deploy'/m/'out'/w.label(j)/'requests'/w.filename(j)
            if not f.is_file():continue
            try:r=json.loads(f.read_bytes())
            except (OSError,ValueError):continue
            if r.get('assignment')!=j:continue
            records[j['dataset'],j['unit']][j['arm']]=r
        for d in SIZES:
            matches=[];bad=0
            for (task,u),v in records.items():
                if d!=task or set(v)!={'ar',DL,SV}:continue
                if not all(v[DL][k]==v[SV][k]==v['ar'][k] for k in ('ids','finish','input_sha256','decode_tokens')):
                    bad+=1;continue
                matches.append(v)
            if not matches and not bad:continue
            n=sum(v[DL]['decode_tokens'] for v in matches)
            if n:
                sv,dl=[n/sum(v[a]['decode_seconds'] for v in matches) for a in (SV,DL)]
                print(f'  provisional {m} {d} paired={len(matches)} different={bad} SVIP={sv:.3f} DL={dl:.3f} gain={100*(dl/sv-1):+.2f}%')
            else:print('  no decodable pair',m,d,'different',bad)
