"""Keep the installed SGLang tree intact and select its circular GDN verify path."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from shutil import copytree


def main():
    parser = ArgumentParser()
    parser.add_argument("original", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    copytree(args.original, args.destination, symlinks=True)
    pool = "sglang/srt/mem_cache/memory_pool.py"
    files = {
        pool: [
            ("self.replayssm_spec_fold = bool(enable_linear_replayssm_spec)",
             "self.replayssm_spec_fold = bool(enable_linear_replayssm_spec and cache_params.is_kda)"),
        ],
        "sglang/srt/mem_cache/kv_cache_configurator.py": [
            ("if kimi_linear_config(self.model_config) is not None:\n"
             "                record_len = get_exec().mamba.linear_replayssm_cache_len\n"
             "            elif max_draft_tokens is not None:\n"
             "                record_len = max_draft_tokens\n"
             "            else:\n"
             "                record_len = get_exec().mamba.linear_replayssm_cache_len",
             "record_len = get_exec().mamba.linear_replayssm_cache_len"),
        ],
        "sglang/srt/configs/mamba_utils.py": [
            ("        if self.is_kda:\n            per_layer += (\n"
             "                hv * record_len * v_dim * conv_b  # d\n"
             "                + h_k * record_len * k_dim * conv_b  # k\n"
             "            )",
             "        per_layer += (\n"
             "            hv * record_len * v_dim * conv_b  # d\n"
             "            + h_k * record_len * k_dim * conv_b  # k\n"
             "        )"),
        ],
    }
    manifest = {}
    for name, changes in files.items():
        path = args.destination / name
        old_source = path.read_text()
        updated = old_source
        for before, after in changes:
            assert updated.count(before) == 1, (name, before)
            updated = updated.replace(before, after)
        compile(updated, str(path), "exec")
        path.write_text(updated)
        manifest[name] = dict(base_sha256=sha256(old_source.encode()).hexdigest(),
                              experiment_sha256=sha256(updated.encode()).hexdigest())
    (args.destination.parent / "runtime-overlay.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
