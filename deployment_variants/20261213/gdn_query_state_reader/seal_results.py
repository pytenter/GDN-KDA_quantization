"""Seal independently checkable inputs, scores, raw GPU receipts, and reports."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from plan import write
from prepare import file_hash, read


STAGES=("qual","archived","development","test")


def complete(root,previous):
    frozen=read(root/"fit/decision-freeze.json")
    profile=read(root/"gpu-cost.json")
    assert frozen["profile_sha256"]==file_hash(root/"gpu-cost.json")
    assert profile["fit_manifest"]==frozen["fit_manifest_sha256"]==file_hash(root/"fit/frozen/manifest.json")
    assert frozen["independent_plan_sha256"]==file_hash(root/"added-test.json")
    assert frozen["oof_sha256"]==file_hash(root/"fit/oof.npz")
    assert (root/"ops/cost.exit").read_text().strip()=="0"
    assert (root/"ops/cost-trace.exit").read_text().strip()=="0"
    source_checks={}
    for epoch in ("reader","expansion","profile","cost-model"):
        path=root/"ops"/f"{epoch}-source.sha256"
        entries=dict(line.split(maxsplit=1) for line in path.read_text().splitlines())
        for sha,name in entries.items():
            if epoch=="reader" and name=="source/launch_reader.sh":
                name="attempts/source-epochs/launch_reader-archived.sh"
            assert file_hash(root/name)==sha,(epoch,name)
        source_checks[epoch]=len(entries)
    inventory={}
    prior={p.stem:p for p in (previous/"results/dense/receipts").glob("*.json")}
    prior_paths={}
    cases=set()
    for stage in STAGES:
        d=root/"results"/stage
        stamp=read(d/"complete.json")
        assert stamp["passed"] and (root/"ops"/f"{stage}.exit").read_text().strip()=="0"
        receipts={p.stem:read(p) for p in (d/"receipts").glob("*.json")}
        roster={p["key"]:p for p in read(d/"plan.json")["prompts"]}
        assert set(receipts)==set(roster)
        assert stamp["prompts"]==len(roster)
        assert len({p["input_sha256"] for p in roster.values()})==len(roster)
        if stage!="qual":
            ids={p["prompt_id"] for p in roster.values()}
            assert not cases&ids
            cases.update(ids)
        assert sum(p["prefixes"] for p in receipts.values())==stamp["prefixes"]
        assert sum(p.get("round_timings",0) for p in receipts.values())==stamp["new_round_timings"]
        for key,result in receipts.items():
            assert result["passed"] and result["input_sha256"]==roster[key]["input_sha256"]
            if result["prefixes"]:
                path=d/"features"/f"{key}.npz"
                assert file_hash(path)==result["feature_sha256"]
                assert file_hash(d/"history"/f"{key}.json")==result["history_sha256"]
            if "branches_sha256" in result:
                assert file_hash(d/"branches"/f"{key}.json")==result["branches_sha256"]
            if stage=="archived":
                original=read(prior[key])
                assert original["output_sha256"]==result["output_sha256"]
                for type_,digest,ext in (("prefixes","prefix_sha256","json"),("features","feature_sha256","npz")):
                    path=previous/"results/dense"/type_/f"{key}.{ext}"
                    assert file_hash(path)==original[digest]
                    prior_paths[str(path.relative_to(previous))]=original[digest]
                prior_paths[str(prior[key].relative_to(previous))]=file_hash(prior[key])
        inventory[stage]=dict(stamp,roles={str((g,r)):n for (g,r),n
                              in Counter((q["group"],q["role"]) for q in roster.values()).items()})
    assert inventory["archived"]["prefixes"]==2516 and inventory["archived"]["prompts"]==40
    assert inventory["development"]["prompts"]==96 and inventory["test"]["prompts"]==32
    assert len(cases)==168
    chrono_path=root/"ops/test-launch.json"
    clock=read(chrono_path)
    assert clock["decision_sha256"]==file_hash(root/"fit/decision-freeze.json")
    assert clock["added_test_sha256"]==frozen["independent_plan_sha256"]
    data=read(root/"independent/audit.json")
    with (root/"analysis/predictions.jsonl").open() as f:
        assert sum(1 for _ in f)==data["valid"]
    assert len(list((root/"figures").glob("*.png")))==len(list((root/"figures").glob("*.pdf")))==6
    assert (root/"summary.md").stat().st_size>1500
    manifest_dir=root/"deliverable"
    manifest_dir.mkdir(exist_ok=True)
    files={}
    keep=("analysis","attempts","deliverable","figures","fit","independent","logs","model-meta","ops","results","source")
    for start in (root/p for p in keep):
        for file in sorted(start.rglob("*")):
            if (not file.is_file() or any(x.startswith((".","__pycache__")) for x in file.relative_to(root).parts)
                or file.name in ("sha256.json","checks.json")):
                continue
            files[str(file.relative_to(root))]=dict(bytes=file.stat().st_size,sha256=file_hash(file))
    for file in sorted(root.iterdir()):
        if file.is_file() and not file.name.startswith("."):
            files[file.name]=dict(bytes=file.stat().st_size,sha256=file_hash(file))
    write(manifest_dir/"sha256.json",dict(files=files,prior=prior_paths))
    write(manifest_dir/"checks.json",dict(passed=True,inventory=inventory,total_prompts=len(cases),
          prior_gpu_timings=37740,usable_prefixes=data["valid"],raw_prefixes=data["all"],
          physical_flags=["fp32_recurrence","bf16_kv","replay16","full_history","splitkv32_verify_and_draft_extend"],
          sealed_files=len(files),sealed_sha256=file_hash(manifest_dir/"sha256.json"),
          gpu_profile_equivalence=sum(r["action_equal"] for r in profile["validation"]),
          gpu_profile_checks=len(profile["validation"]),source_checks=source_checks,online_gate=frozen["online_gate"]))
    print("READER_VERIFIED",len(cases),data["all"],data["valid"],len(files),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("previous",type=Path)
    args=p.parse_args()
    complete(args.root,args.previous)
