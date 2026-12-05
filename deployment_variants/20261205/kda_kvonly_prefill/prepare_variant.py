"""Patch a private copy of the two archived runner files."""

from hashlib import sha256
from pathlib import Path
import sys


def replace_exact(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f"Expected one occurrence of {old!r}")
    return text.replace(old,new)


def pinned(source, name, expected):
    path = source / name
    data = path.read_bytes()
    assert sha256(data).hexdigest() == expected, path
    return path,data.decode()


source = Path(sys.argv[1])
path,body = pinned(source,"long_prefill.py","c5a6cf6a8b27d146e9f9b49a2d43fd31da3d6dad303bdd9da8c4362393cbf18e")
body = replace_exact(body, "    import torch\n    import sparse\n",
                     "    import torch\n    import sparse\n"
                     "    from kvonly import persist_kv_only\n"
                     '    kv_only = os.environ.get("KVO_MODE") == "kvonly"\n')
body = replace_exact(body, "            self.long_prompt = False\n            self.traced.clear()",
                     "            self.long_prompt = False\n            self.kvonly_chunks = 0\n            self.traced.clear()")
body = replace_exact(body, "            if total < expected:\n                return fn(backend, *args, **kwargs)\n",
                     "            if total < expected:\n"
                     "                if kv_only:\n"
                     "                    return persist_kv_only(self, backend, args, layer, fb, pre, count)\n"
                     "                return fn(backend, *args, **kwargs)\n")
path.write_text(body)

path,body = pinned(source,"run_direct.py","6a0b252fa0848980b8d3dc33865942d5fd707130e37c792254b1ad825efd4678")
body = replace_exact(body, 'OUT = Path(os.environ["STAGE0_SPEC_EVIDENCE"])\n',
                     'OUT = Path(os.environ["STAGE0_SPEC_EVIDENCE"])\n'
                     'KVO_AUDIT = os.environ.get("KVO_AUDIT") == "1"\n'
                     'KVO_MODE = os.environ.get("KVO_MODE", "original")\n'
                     'assert KVO_MODE in ("original", "kvonly")\n')
body = replace_exact(body, "            install_f()\n",
                     "            install_f()\n"
                     "            if KVO_AUDIT:\n"
                     "                from kvonly import install_audit\n"
                     '                install_audit(OUT, KVO_MODE == "kvonly")\n')
body = replace_exact(body, '        timing="stream wall-clock from first arrival to completion, first chunk excluded from token numerator")',
                     '        kvo_mode=KVO_MODE, kvo_audit=KVO_AUDIT, generation_cap=32 if KVO_AUDIT else CAP,\n'
                     '        timing="stream wall-clock from first arrival to completion, first chunk excluded from token numerator")')
body = replace_exact(body, 'generate(engine,ids,256 if PHASE=="qual" else CAP)',
                     'generate(engine,ids,32 if KVO_AUDIT else (256 if PHASE=="qual" else CAP))')
path.write_text(body)
