"""Freeze the archived Ling RULER inputs and re-encode the same tests for Qwen."""

from argparse import ArgumentParser
from array import array
from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import transformers
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
GDN = "Qwen3.5-9B"
KDA = "Ling-3.0-tiny"
PROMPT_LIMIT = 131072 - 128
SOURCE_MANIFEST_SHA = "a8faa07a37f593c0709dbef57b22fcd2ab7dc6fd9a8d91a66650882c22b7178a"
METRIC_SHA = "6740467c17b8dc06b6b30f4f97e54ce8de81db0dd879f1538d0b6b5727f4bd5f"
QWEN_FILES = {
    "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
    "config.json": "d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
}
SENTINEL = "RULER_CONTENT_BOUNDARY_39827"
QUESTION_PREFIX = (
    "Some special magic numbers are hidden within the following text. Make sure to memorize it. "
    "I will quiz you about the numbers afterwards.\n"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def text_hash(text):
    return digest(text.encode("utf-8"))


def read_ids(path, case):
    raw = path.read_bytes()
    require(len(raw) == 4 * case["length"] and digest(raw) == case["prompt_sha256_uint32le"],
            f"token data mismatch for {case['id']}")
    ids = array("I")
    ids.frombytes(raw)
    if sys.byteorder != "little":
        ids.byteswap()
    return raw, ids


def render(tokenizer, user, answer_prefix=""):
    template = tokenizer.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
    return template + answer_prefix


def shell(tokenizer):
    return tuple(render(tokenizer, SENTINEL).split(SENTINEL))


def load_tokenizer(path, expected):
    for filename, fingerprint in expected.items():
        require(digest((path / filename).read_bytes()) == fingerprint, f"tokenizer mismatch at {path / filename}")
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True, local_files_only=True)
    require(tokenizer.is_fast, f"missing fast tokenizer in {path}")
    return tokenizer


def source_text(case, ids, ling, source_shell):
    original = ling.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    answer_prefix = case["answer_prefix"]
    left, right = source_shell
    suffix = right + answer_prefix
    require(original.startswith(left) and original.endswith(suffix), f"Ling template mismatch for {case['id']}")
    user = original[len(left) : -len(suffix)]
    require(render(ling, user, answer_prefix) == original, f"Ling chat rendering differs for {case['id']}")
    original_encoding = ling.backend_tokenizer.encode(original, add_special_tokens=False)
    require(original_encoding.ids == list(ids), f"Ling detokenization is not lossless for {case['id']}")
    for item in case["evidence"].values():
        start, end = item["chars"]
        lo, hi = item["tokens"]
        require(original[start:end] == item["sentence"] and original.count(item["sentence"]) == 1,
                f"Ling evidence marker mismatch for {case['id']}")
        require(original_encoding.offsets[lo][0] <= start and original_encoding.offsets[hi-1][1] == end,
                f"Ling evidence coordinates mismatch for {case['id']}")
    return user


def trim_filler(user, case, qwen, target_shell):
    suffix = f"\nWhat are all the special magic numbers for {case['key']} mentioned in the provided text?"
    require(user.startswith(QUESTION_PREFIX) and user.endswith(suffix), f"unexpected RULER question {case['id']}")
    left, right = target_shell
    head = len(QUESTION_PREFIX)
    end = len(user) - len(suffix)
    spans = []
    for item in case["evidence"].values():
        sentence = item["sentence"]
        start = user.index(sentence)
        require(head <= start < start + len(sentence) <= end, f"evidence outside haystack in {case['id']}")
        spans.append((start, start + len(sentence)))
    gaps = [(head, end)]
    if spans:
        ordered = sorted(spans)
        gaps = list(zip([head] + [b for _, b in ordered], [a for a, _ in ordered] + [end]))
    lo, hi = max(gaps, key=lambda gap: gap[1] - gap[0])

    original = left + user + right + case["answer_prefix"]
    untrimmed = qwen.backend_tokenizer.encode(original, add_special_tokens=False)
    excess = len(untrimmed.ids) - PROMPT_LIMIT
    if excess <= 0:
        return user, original, untrimmed, None, len(untrimmed.ids)

    starts = [start - len(left) for start, _ in untrimmed.offsets]
    first = bisect_left(starts, lo + 1)
    last = bisect_left(starts, hi)
    center = (first + last - excess) // 2
    require(first <= center and center + excess < last, f"not enough filler to trim in {case['id']}")
    # Select two genuine token boundaries inside one filler-only gap. The cut can
    # change BPE at the join, so re-encode the complete chat and adjust the cut.
    for shift in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5):
        begin = center + shift
        if begin < first or begin >= last or not user[starts[begin]].isspace():
            continue
        stop = begin + excess
        tested = set()
        for _ in range(8):
            if stop <= begin or stop >= last or stop in tested:
                break
            tested.add(stop)
            start_char, end_char = starts[begin], starts[stop]
            shortened = user[:start_char] + user[end_char:]
            formatted = left + shortened + right + case["answer_prefix"]
            encoded = qwen.backend_tokenizer.encode(formatted, add_special_tokens=False)
            delta = len(encoded.ids) - PROMPT_LIMIT
            if delta == 0:
                cut = dict(chars=[start_char, end_char], sha256=text_hash(user[start_char:end_char]),
                           tokens_removed_net=excess, containing_filler_gap=[lo, hi])
                return shortened, formatted, encoded, cut, len(untrimmed.ids)
            stop += delta
    raise ValueError(f"could not trim a filler-only span to exactly {PROMPT_LIMIT} tokens for {case['id']}")


def map_evidence(case, chat, offsets):
    starts, ends = zip(*offsets)
    require(all(a <= b for a, b in zip(starts, starts[1:])), f"nonmonotonic offsets for {case['id']}")
    evidence = {}
    for value, item in case["evidence"].items():
        sentence = item["sentence"]
        require(chat.count(sentence) == 1, f"not exactly one complete evidence marker for {case['id']}/{value}")
        start = chat.index(sentence)
        end = start + len(sentence)
        lo, hi = bisect_right(ends, start), bisect_left(starts, end)
        require(lo < hi and starts[lo] <= start and ends[hi-1] >= end,
                f"unable to map evidence to target tokens for {case['id']}/{value}")
        evidence[value] = dict(tokens=[lo, hi], chars=[start, end], sentence=sentence)
    return evidence


def adapt(case, source, target, ling, qwen, source_shell, target_shell):
    name = f"{case['id']}.u32"
    _, source_ids = read_ids(source / name, case)
    user = source_text(case, source_ids, ling, source_shell)
    shortened, formatted, encoded, cut, before = trim_filler(user, case, qwen, target_shell)
    require(formatted == render(qwen, shortened, case["answer_prefix"]), f"Qwen template mismatch for {case['id']}")
    require(formatted.startswith("<|im_start|>user\n") and
            ("<|im_start|>assistant\n<think>\n\n</think>\n\n" + case["answer_prefix"]) ==
            formatted[formatted.rindex("<|im_start|>assistant"):], f"Qwen thinking/template mismatch for {case['id']}")
    evidence = map_evidence(case, formatted, encoded.offsets)
    require(set(evidence) == set(case["outputs"]) and len(evidence) == 4, f"changed evidence in {case['id']}")
    require(len(encoded.ids) <= PROMPT_LIMIT, f"prompt budget exceeded for {case['id']}")
    words = array("I", encoded.ids)
    if sys.byteorder != "little":
        words.byteswap()
    raw = words.tobytes()
    (target / name).write_bytes(raw)
    return dict(case, length=len(encoded.ids), prompt_sha256_uint32le=digest(raw), evidence=evidence,
                source_ling_length=case["length"], source_ling_prompt_sha256_uint32le=case["prompt_sha256_uint32le"],
                source_ling_user_sha256=text_hash(user), qwen_user_sha256=text_hash(shortened),
                qwen_untrimmed_tokens=before, removed_filler=cut)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source-data", type=Path, required=True, help="Archived Ling data directory")
    parser.add_argument("--ling-tokenizer", type=Path, required=True)
    parser.add_argument("--qwen-tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "inputs")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    original_path = args.source_data / "manifest.json"
    require(digest(original_path.read_bytes()) == SOURCE_MANIFEST_SHA, "unexpected archived Ling manifest")
    original = json.loads(original_path.read_bytes())
    require(original["upstream_commit"] == "db43f92ff634bbce1c33d1fb15858aec4bba509a" and
            original["task"] == "niah_multivalue" and original["data_seed"] == 42 and
            original["length_limit"] == 131072 and len(original["cases"]) == 100, "unexpected archived task")
    for index, case in enumerate(original["cases"]):
        require(case["index"] == index and case["id"] == f"ruler-{index:03}" and case["length"] <= PROMPT_LIMIT and
                case["tokens_to_generate"] == 128 and len(case["outputs"]) == len(set(case["outputs"])) == 4 and
                set(case["outputs"]) == set(case["evidence"]), f"invalid archived case {index}")

    ling = load_tokenizer(args.ling_tokenizer, original["tokenizer_sha256"])
    qwen = load_tokenizer(args.qwen_tokenizer, QWEN_FILES)
    require(ling.eos_token_id == 156895 and qwen.eos_token_id == 248046 and
            qwen.convert_tokens_to_ids("<|endoftext|>") == 248044, "unexpected model EOS tokens")
    source_shell, target_shell = shell(ling), shell(qwen)
    require(len(source_shell) == len(target_shell) == 2, "ambiguous chat template boundary")
    provenance = dict(source_manifest_sha256=SOURCE_MANIFEST_SHA, upstream_metric_sha256=METRIC_SHA,
                      prepare_inputs_sha256=digest(Path(__file__).read_bytes()), transformers=transformers.__version__)
    args.output.mkdir(parents=True, exist_ok=True)
    for model in ("kda", "gdn"):
        destination = args.output / model
        require(not destination.exists(), f"output already exists at {destination}")
        with TemporaryDirectory(dir=args.output, prefix=f".{model}.") as temporary:
            stage = Path(temporary) / model
            stage.mkdir()
            if model == "kda":
                for case in original["cases"]:
                    name = f"{case['id']}.u32"
                    raw, _ = read_ids(args.source_data / name, case)
                    (stage / name).write_bytes(raw)
                manifest = dict(original, model=KDA, stop_token_ids=[156895],
                                provenance=dict(provenance, adaptation="original Ling token IDs byte-for-byte"))
            else:
                def convert(case):
                    return adapt(case, args.source_data, stage, ling, qwen, source_shell, target_shell)

                with ThreadPoolExecutor(max_workers=args.workers) as executor:
                    cases = []
                    for case in executor.map(convert, original["cases"]):
                        cases.append(case)
                        if len(cases) % 10 == 0:
                            print(f"gdn {len(cases)}/100 prompts verified", flush=True)
                manifest = dict(original, cases=cases, model=GDN, stop_token_ids=[248044, 248046],
                                tokenizer_sha256=QWEN_FILES,
                                provenance=dict(provenance, adaptation="lossless Ling decode, own no-thinking Qwen chat template, filler-only trim before inference"))
            (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")
            stage.rename(destination)
        lengths = [case["length"] for case in manifest["cases"]]
        print(f"{model} {len(lengths)} prompts, lengths {min(lengths)}–{max(lengths)}, {destination}", flush=True)


if __name__ == "__main__":
    main()
