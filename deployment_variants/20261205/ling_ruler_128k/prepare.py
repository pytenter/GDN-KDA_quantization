"""Generate pinned NVIDIA RULER multivalue cases with Ling's actual chat template."""
from argparse import ArgumentParser
from array import array
from bisect import bisect_left, bisect_right
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import random
import runpy
import sys

from transformers import AutoTokenizer


PROMPT_LIMIT = 131072 - 128
DATA_SEED = 42


def digest(data):
    return sha256(data).hexdigest()


def main():
    parser = ArgumentParser()
    parser.add_argument("upstream", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, default=100)
    a = parser.parse_args()
    upstream = a.upstream.resolve()
    tokenizer_dir = a.tokenizer.resolve()
    output = a.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    generator = upstream / "scripts/data/synthetic/niah.py"
    sys.path.insert(0, str(generator.parent))
    from constants import TASKS
    config = TASKS["niah"]
    prefix_template = config["answer_prefix"]
    marker = prefix_template[:10]
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True, use_fast=True)
    assert tokenizer.is_fast and tokenizer.eos_token_id == 156895
    sys.argv = [str(generator), "--save_dir", str(output), "--save_name", "niah_multivalue",
                "--tokenizer_path", str(tokenizer_dir), "--tokenizer_type", "hf",
                "--max_seq_length", "131072", "--tokens_to_generate", "128", "--num_samples", str(a.count),
                "--template", config["template"] + prefix_template, "--random_seed", str(DATA_SEED),
                "--type_haystack", "essay", "--type_needle_k", "words", "--type_needle_v", "numbers",
                "--num_needle_k", "1", "--num_needle_v", "4", "--num_needle_q", "1"]
    official = runpy.run_path(str(generator))["generate_input_output"]
    g = official.__globals__
    g["sent_tokenize"] = lru_cache(maxsize=32)(g["sent_tokenize"])
    assert len(g["haystack"]) >= 95000, len(g["haystack"])

    def construct(words, rng, offsets=False):
        random.setstate(rng)
        text, refs = official(words)
        i = text.rindex(marker)
        user, prefix = text[:i], text[i:]
        chat = tokenizer.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        assert chat.endswith("<role>ASSISTANT</role>\n<think></think>")
        final = chat + prefix
        encoding = tokenizer(final, add_special_tokens=False, truncation=False,
                             return_offsets_mapping=offsets, verbose=False)
        return final, encoding, refs, prefix

    preferred = 97500
    manifest = []
    for i in range(a.count):
        rng = random.getstate()
        # Length search consumes no random choices beyond the one official example.
        # The tolerance avoids adding a pad token or truncating any generated prompt.
        best = None
        n = preferred
        tested = set()
        for _ in range(28):
            final, enc, refs, prefix = construct(n, rng)
            length = len(enc.input_ids)
            tested.add(n)
            if length <= PROMPT_LIMIT and (best is None or length > best[0]):
                best = (length, n)
            delta = PROMPT_LIMIT - length
            if 0 <= delta <= 2:
                break
            if best is not None and abs(delta) <= 12:
                step = 1 if delta > 0 else -1
                n = n + step
            else:
                step = round(delta * n / length)
                n = n + (step or (1 if delta > 0 else -1))
            if n in tested:
                alternatives = [x for x in range(min(tested)-3, max(tested)+4)
                                if x not in tested and abs(x - n) <= 7]
                if not alternatives:
                    break
                n = min(alternatives, key=lambda x: abs(x - n))
        assert best is not None and PROMPT_LIMIT - best[0] <= 16, (i, best)
        length, preferred = best
        final, enc, refs, prefix = construct(preferred, rng, offsets=True)
        assert len(enc.input_ids) == length and len(set(refs)) == 4 and sys.byteorder == "little"
        key = prefix.removeprefix(" The special magic numbers for ").removesuffix(" mentioned in the provided text are")
        pairs = enc.offset_mapping
        starts, ends = zip(*pairs)
        assert all(x <= y for x, y in zip(starts, starts[1:]))
        evidence = {}
        for v in refs:
            sentence = g["needle"].format(type_needle_v="numbers",key=key,value=v)
            char_start = final.index(sentence)
            assert final.count(sentence) == 1
            char_end = char_start + len(sentence)
            lo, hi = bisect_right(ends, char_start), bisect_left(starts, char_end)
            assert lo < hi and starts[lo] <= char_start and ends[hi-1] == char_end
            evidence[v] = dict(tokens=[lo, hi], chars=[char_start, char_end], sentence=sentence)
        ident = f"ruler-{i:03}"
        raw = array("I", enc.input_ids).tobytes()
        assert len(raw) == 4 * length
        case = dict(id=ident, index=i, length=length, tokens_to_generate=128, key=key,
                    answer_prefix=prefix, outputs=refs, evidence=evidence,
                    prompt_sha256_uint32le=digest(raw), haystack_words=preferred)
        (output/f"{ident}.u32").write_bytes(raw)
        # The exact prompt can be recovered losslessly as token IDs; the original
        # text is reproducible from the pinned corpus, generator and seed.
        manifest.append(case)
        print(ident, length, flush=True)
    state = dict(task="niah_multivalue", data_seed=DATA_SEED, length_limit=131072, cases=manifest,
                 upstream_commit="db43f92ff634bbce1c33d1fb15858aec4bba509a",
                 corpus_sha256=digest((generator.parent/"json/PaulGrahamEssays.json").read_bytes()),
                 tokenizer_sha256={p.name:digest(p.read_bytes()) for p in tokenizer_dir.iterdir() if p.is_file()})
    (output/"manifest.json").write_text(json.dumps(state,ensure_ascii=False,indent=2)+"\n")


if __name__ == "__main__":
    main()
