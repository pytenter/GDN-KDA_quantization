"""Recheck the previous panel and message hashes before any tokenization."""
import json,hashlib
import suite as s
def pack(rows):
    table={r['id']:r for r in s.check()}
    s.need(len(rows)==len(table) and set(table)=={x['id'] for x in rows},'wrong benchmark set')
    lines=[]
    for row in sorted(rows,key=s.order):
        r=table[row['id']]
        s.need(all(str(row[k])==v for k,v in r.items()),'metadata mismatch '+row['id'])
        b=json.dumps(row['messages'],ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
        s.need(hashlib.sha256(b).hexdigest()==r['sha256'],'frozen messages changed '+r['id'])
        lines.append(json.dumps(dict(r,messages=row['messages']),ensure_ascii=False,sort_keys=True))
    return ('\n'.join(lines)+'\n').encode()
def verify(p):
    data=p.read_bytes()
    rows=[json.loads(l) for l in data.split(b'\n') if l.strip()]
    s.need(pack(rows)==data,'private message file drift')
    return rows
