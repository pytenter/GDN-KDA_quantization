"""Require exact logical KV, first proposal, and first accepted tokens."""

from hashlib import sha256
from pathlib import Path
import json
import sys


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def selected(run):
    path = Path((run / "attempts/DIRECT_F.current").read_text().strip())
    assert (path / "exit.code").read_text().strip() == "0", path
    return path


def compare_manifests(a,b,ids,audit):
    for m,mode in ((a,"original"),(b,"kvonly")):
        assert m["kvo_mode"] == mode and m["kvo_audit"] is audit
        assert m["generation_cap"] == (32 if audit else 1024)
        assert m["arm"] == "DIRECT_F" and m["sample_ids"] == ids
        assert m["gpu"] == "NVIDIA GeForce RTX 4090"
    for key in ("gpu_uuid","driver","argv","sglang","torch","triton","draft_sha256","source_sha256",
                "target_checkpoint_index_sha256","target_model_tokenizer_sha256","all_inputs_verified"):
        assert a[key] == b[key], key


def prove(root):
    old,new = (selected(root / label) for label in ("audit-original","audit-kvonly"))
    fixed = read(root / "fixed_prompts.json")
    ids = fixed["ids"]
    compare_manifests(read(old/"manifest.json"), read(new/"manifest.json"),ids,True)
    assert read(old/"route.json") == read(new/"route.json")
    cases = []
    for ident in ids:
        opts = [p / ident / "kvonly-audit.json" for p in (old,new)]
        receipts = [read(p) for p in opts]
        left,right = receipts
        reference = fixed["input_tokens"][ident]
        for rec,optimized,p in zip(receipts,(False,True),(old,new)):
            chunks = rec["chunks"]
            assert len(chunks) == 5 and rec["verified_cpu"], ident
            assert [c["start"] for c in chunks] == [n * 8192 for n in range(5)]
            assert sum(c["positions"] for c in chunks) == reference["pad"],ident
            for chunk in chunks:
                assert chunk["kv_only"] == (optimized and not chunk["final"]),ident
                assert chunk["kv_dtype"] == "bfloat16"
                expected = [1] if chunk["final"] else ([] if optimized else [chunk["positions"]])
                assert chunk["native_attention_query_rows"] == expected
            response = read(p / ident / "result.json")
            assert response["input_sha256_uint32le"] == reference["sha256"]
            assert response["prompt_tokens"] == reference["pad"]
            first = rec["verify"]
            assert first["target_verify_graph"] and 0 <= first["accepted_drafts"] <= 3
            assert response["output_ids"][1:2 + first["accepted_drafts"]] == first["committed_ids"]
        for a,b in zip(left["chunks"],right["chunks"]):
            for key in ("start","positions","latent_sha256","rope_sha256","final"):
                assert a[key] == b[key], (ident,key,a["start"])
        assert left["initial_rift"] == right["initial_rift"], (ident,"RIFT")
        assert left["verify"] == right["verify"], (ident,"first verify")
        assert read(old/ident/"result.json")["output_ids"] == read(new/ident/"result.json")["output_ids"]
        cases.append(dict(prompt_id=ident,prompt_positions=reference["pad"],early_bypassed_positions=32768,
                          first_verify=right["verify"],audit_hashes=[digest(path) for path in opts]))
    receipt = dict(pass_exact=True,n=len(cases),cases=cases,
                   original_manifest_sha256=digest(old/"manifest.json"),kvonly_manifest_sha256=digest(new/"manifest.json"))
    (root/"qualification.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("PASS",len(cases),"exact KV, RIFT, first proposals and commits",flush=True)


if __name__ == "__main__":
    prove(Path(sys.argv[1]))
