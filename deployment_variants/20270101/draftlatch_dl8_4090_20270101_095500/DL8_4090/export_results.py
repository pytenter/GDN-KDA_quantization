"""Allow-list only. Create the local release after verification."""
from pathlib import Path
import hashlib,json,os,sys,zipfile,tempfile
import suite as s
def pack(root):
    dst=root/'share'
    out=root/'DL8_4090_Results.zip'
    expected=set('rates.csv effects.csv dev_grid.csv timings.csv protocol.json telemetry.json REPORT.zh.md rb_cluster.csv ordering.csv'.split())
    items=[(l[66:],l[:64]) for l in (dst/'SHA256SUMS').read_text().splitlines()]
    s.need(len(items)==len(expected) and set(a for a,b in items)==expected,'unexpected file')
    s.need(all(s.sha(dst/f)==h for f,h in items),'file drift')
    s.need(json.loads((root/'ANALYZED.json').read_text())['share']==s.sha(dst/'SHA256SUMS'),'analysis seal')
    files={'share/'+k:dst/k for k in expected|{'SHA256SUMS'}}
    for name in ('verify.py','panel/manifest.csv','panel/sources.json'):files[name]=s.HERE/name
    files['runner.SHA256SUMS']=s.HERE/'SHA256SUMS'
    with tempfile.TemporaryDirectory(dir=root) as td:
        p=Path(td)/out.name
        with zipfile.ZipFile(p,'w') as z:
            for name,f in sorted(files.items()):
                s.need(f.is_file() and not f.is_symlink(),name)
                info=zipfile.ZipInfo(name,(2027,1,1,0,0,0))
                info.compress_type=zipfile.ZIP_DEFLATED
                z.writestr(info,f.read_bytes())
        with zipfile.ZipFile(p) as z:
            s.need(z.testzip() is None and set(z.namelist())==set(files),'invalid zip')
        s.write(out,p.read_bytes())
    s.write(root/(out.name+'.sha256'),(s.sha(out)+'  '+out.name+'\n').encode())
    print('Local release',out)
if __name__=='__main__':pack(Path(sys.argv[1]).resolve())
