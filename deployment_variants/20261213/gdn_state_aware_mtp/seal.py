"""Record code and raw artifact identity after the completed experiment."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import subprocess

from plan import write
from prepare import file_hash, read
from report import phase_check


def git(repo,*args):
    return subprocess.check_output(["git",*args],cwd=repo,text=True).strip()


def seal(root,src,repo):
    original,dense=(phase_check(root,x) for x in ("original","dense"))
    online=root/"online-job"
    work=read(root/"analysis-online/online.json")
    seen=Counter({(r["method"],r["group"]):r["n"] for r in work["results"]})
    figures=sorted(p for p in (root/"figures").glob("fig[1-6]_*") if p.suffix in (".pdf",".png"))
    assert sum(p.suffix==".pdf" for p in figures)==sum(p.suffix==".png" for p in figures)==6
    for p in figures:
        with p.open("rb") as stream:
            start=stream.read(8)
        signature=b"%PDF" if p.suffix==".pdf" else bytes.fromhex("89504e470d0a1a0a")
        assert start.startswith(signature),p
    for phase in ("original","discover","dense"):
        assert (root/f"ops/{phase}.exit").read_text().strip()=="0"
    artifacts={}
    for name in ("results","ops","analysis-original","analysis-dense","analysis-focused-state",
                 "analysis-online","online-job","figures","evidence","attempts","logs"):
        for f in sorted((root/name).rglob("*")):
            if not f.is_file() or f.is_symlink():
                continue
            if f.relative_to(root).parts[:2]==("online-job","cache"):
                continue
            artifacts[str(f.relative_to(root))]=dict(bytes=f.stat().st_size,sha256=file_hash(f))
    for f in (*root.glob("plan-*.json"),root/"report.md",root/"state-rule-evidence.json"):
        artifacts[f.name]=dict(bytes=f.stat().st_size,sha256=file_hash(f))
    candidates={(m,g) for m in ("fixed5","hibana","svip") for g in ("speed8","speed32")}
    counts={f"{m}/{g}":seen[m,g] for m,g in sorted(candidates)}
    modes=("fixed5","hibana","svip")
    expected=["switch-check",*[f"diag-{m}" for m in modes],
              *[f"{m}-r{i}" for m in modes for i in range(3)]]
    closed={name:int((online/f"ops/{name}.exit").read_text())
            for name in expected if (online/f"ops/{name}.exit").exists()}
    complete=sum(counts.values())==288 and all(n==48 for n in counts.values())
    if complete:
        assert len(closed)==len(expected) and set(closed.values())=={0}
        assert (online/"ops/driver.exit").read_text().strip()=="0"
        assert (online/"ops/online.end").is_file() and (root/"ops/online-analysis.end").is_file()
        assert all(read(online/f"results/{name}/complete.json")["passed"] for name in expected)
    result=dict(original=original,dense=dense,continuous=counts,
        formal_online_complete=complete,failed_online=work["missing"],online_exit_codes=closed,
        git_head=git(repo,"rev-parse","HEAD"),
        git_status=git(repo,"status","--short","--",str(src.relative_to(repo))),
        source={f.name:dict(bytes=f.stat().st_size,sha256=file_hash(f))
                for f in sorted(src.iterdir()) if f.is_file()},
        online_source_seal=file_hash(online/"ops/online-source.sha256"),
        collection_source_seal=file_hash(root/"ops/collect-source.sha256"),
        artifacts=artifacts)
    write(root/"ARTIFACT_MANIFEST.json",result)
    print("SEALED",dense["prefixes"],dense["rounds"],sum(counts.values()),complete,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("src",type=Path)
    p.add_argument("repo",type=Path)
    a=p.parse_args()
    seal(a.root.resolve(),a.src.resolve(),a.repo.resolve())
