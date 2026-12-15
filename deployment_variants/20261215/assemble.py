"""Reconstruct one flat source directory from the in-repo source map. Never launch a job."""
from pathlib import Path
import argparse, hashlib, json, shutil

BASE=Path(__file__).resolve().parent
REPO=BASE.parents[1]
NAMES={'v3':'gdn_mtp_utility_v3','v4':'gdn_mtp_target_feedback_v4'}

def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def sources(version):
    data=json.loads((BASE/NAMES[version]/'sources.json').read_text())
    for name,info in data.items():
        f=(REPO/info['path']).resolve()
        if not f.is_relative_to(REPO) or name!=f.name or digest(f)!=info['public_sha256']:
            raise ValueError('Invalid source: '+name)
        yield name,f

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('version',choices=NAMES)
    p.add_argument('out',type=Path,help='New source directory, typically RUN/src')
    opt=p.parse_args()
    files=list(sources(opt.version))
    opt.out.mkdir(parents=True,exist_ok=False)
    for n,f in files:
        shutil.copy2(f,opt.out/n)
    print(opt.version,len(files),'source files',opt.out)

if __name__=='__main__':
    main()
