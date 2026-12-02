"""Build the gold-free Canonical60 protocol on Ling and preflight each unchanged deployment."""
import os
from pathlib import Path
import shutil
import sys
from canon_panel import (CANON_HASH, CENTRAL, CONTROL, CPU_FILES, EXPERIMENT, GDN_HASH, HERE, LEGACY,
                         OLD_HASH, RENTAL, SLOTS, formal, ints_sha, is_legacy, original_assignment,
                         pairs, panel, parent, question, read, sha, workspace, write)


def build():
    from transformers import AutoTokenizer
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    old_path = LEGACY / "run/kda/endpoint_protocol.json"
    gdn_path = EXPERIMENT / "run/gdn_sglang/endpoint_protocol.json"
    assert (sha(old_path), sha(gdn_path)) == (OLD_HASH, GDN_HASH)
    old, gdn = read(old_path), read(gdn_path)
    assert old["historical_seeds"] == [1] and gdn["historical_seeds"] == [1, 2]
    assert old["context_length"] == 176 * 1024 and old["reserve_tokens"] == 512
    old_keys = {question(n) for n in range(11, 31)}
    assert set(old["cases"]) == old_keys
    [(raw_path, source_sha)] = gdn["source_sha256"].items()
    source = Path(raw_path)
    assert sha(source) == source_sha == CANON_HASH
    data = read(source)
    assert data["gold_present"] is False and len(data["items"]) == 30
    tok = AutoTokenizer.from_pretrained("/srv/recurrent-assets/models/Ling-3.0-tiny", local_files_only=True, trust_remote_code=True)
    cases = {}
    for n, item in enumerate(data["items"], 1):
        key = question(n)
        assert item["sample_id"] == item["problem_id"] == key and gdn["cases"][key]["ordinal"] == n
        assert len(item["messages"]) == 1 and item["messages"][0]["role"] == "user"
        prompt = tok.apply_chat_template(item["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        ids = tok.encode(prompt, add_special_tokens=False)
        case = dict(id=key, ordinal=n, ids=ids, prompt_sha=ints_sha(ids), prompt=prompt,
                    cap=old["context_length"] - len(ids) - old["reserve_tokens"])
        if key in old_keys:
            assert case == old["cases"][key], key
        cases[key] = case
    assert set(cases) == set(gdn["cases"])
    protocol = dict(old, cases=cases, cohort="kda_176k_canonical60", formal_seeds=[1, 2],
                    original_176k_protocol_sha256=OLD_HASH, question_source_sha256=source_sha,
                    reference_gdn_protocol_sha256=GDN_HASH,
                    source_sha256={**old["source_sha256"], str(source): source_sha})
    protocol_path = CENTRAL / "run/kda/endpoint_protocol.json"
    write(protocol_path, protocol, frozen=True)
    original = read(original_assignment("origin"))
    assert original["protocol_sha256"] == OLD_HASH and original["seeds"] == [1]
    methods = original["methods"]
    assert methods == old["formal_methods"] and len(set(methods)) == 9
    extra = {"origin": [3, 8], "slot0": [1, 4, 6, 9], "slot1": [2, 5, 7, 10]}
    questions = {s: sorted(original["questions"][s] + extra[s]) for s in SLOTS}
    assert sorted(q for qs in questions.values() for q in qs) == list(range(1, 31))
    devices = {}
    for slot in SLOTS:
        qual = (LEGACY / "run/kda_cuda_graph/qualification" if slot == "origin" else
                CONTROL / "incoming/graph_qualification" / slot)
        cert = read(qual / "qualified.json")
        assert cert["methods"] == methods and cert["protocol_sha256"] == OLD_HASH
        assert cert["runtime_sha256"] == sha(qual / "runtime.json")
        assert set(read(qual / "smoke.json")) == set(methods)
        devices[slot] = dict(uuid=cert["uuid"], backend_id=cert["backend_id"], runtime_sha256=cert["runtime_sha256"],
                             qualification_sha256=sha(qual / "qualified.json"), smoke_sha256=sha(qual / "smoke.json"))
    plan = dict(seeds=[1, 2], methods=methods, questions=questions, devices=devices,
                protocol_sha256=sha(protocol_path), original_protocol_sha256=OLD_HASH,
                original_assignment_sha256=sha(original_assignment("origin")),
                legacy={"questions": list(range(11, 31)), "seeds": [1], "requests": 180},
                additional_requests=360, total_requests=540)
    added = {(q, s, m) for slot in SLOTS for q, s in pairs(plan, slot) for m in methods}
    reused = {(q, 1, m) for q in range(11, 31) for m in methods}
    assert len(added) == 360 and added.isdisjoint(reused)
    assert added | reused == {(q, s, m) for q in range(1, 31) for s in (1, 2) for m in methods}
    write(CENTRAL / "assignment.json", plan, frozen=True)
    print(f"30 matched questions, 20 byte-identical original cases, 180 original + {len(added)} new; {sha(protocol_path)}")


def install(slot):
    root, prior = workspace(slot), parent(slot)
    if slot != "origin":
        shared = RENTAL / "transport/control/canonical60"
        for name, dest in (("assignment.json", root / "assignment.json"),
                           ("endpoint_protocol.json", root / "run/kda/endpoint_protocol.json")):
            write(dest, read(shared / name), frozen=True)
            assert sha(shared / name) == sha(dest)
    plan, protocol = panel(slot)
    assert read(prior / "run/kda/endpoint_protocol.json")["frozen_masks"] == protocol["frozen_masks"]
    assert sha(prior / "run/kda/fit/masks_frozen.json") == protocol["frozen_masks"]
    qual = prior / "run/kda_cuda_graph/qualification"
    device = plan["devices"][slot]
    assert sha(qual / "qualified.json") == device["qualification_sha256"]
    assert sha(qual / "smoke.json") == device["smoke_sha256"]
    assert sha(qual / "runtime.json") == device["runtime_sha256"]
    for name in CPU_FILES:
        dst = root / name
        if not dst.exists():
            shutil.copy2(prior / name, dst)
        assert sha(dst) == sha(prior / name)
    output = formal(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    if slot == "origin":
        output.mkdir(exist_ok=True)
    else:
        exported = RENTAL / "transport/out/canonical60" / slot / "formal"
        exported.mkdir(parents=True, exist_ok=True)
        if not output.is_symlink():
            output.symlink_to(exported, target_is_directory=True)
        assert output.resolve(strict=True) == exported.resolve(strict=True)
    assert output.resolve() != formal(prior).resolve()
    assert all(not is_legacy(n, s) for n, s in pairs(plan, slot))
    write(root / "installed.json", dict(slot=slot, gpu=device["uuid"], plan=sha(root / "assignment.json"),
          cpu_sources={file: sha(root / file) for file in CPU_FILES},
          queued=len(pairs(plan, slot))*len(plan["methods"])), frozen=True)
    print(slot, device["uuid"], "queued", len(pairs(plan, slot))*len(plan["methods"]))


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
    elif len(sys.argv) == 3 and sys.argv[1] == "install":
        install(sys.argv[2])
    else:
        raise SystemExit("prepare.py build | install {origin,slot0,slot1}")

