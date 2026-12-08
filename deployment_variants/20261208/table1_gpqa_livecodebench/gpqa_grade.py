"""Read only GPQA's final response and normalize explicit answer formats."""
from functools import lru_cache
from pathlib import Path
import re

from protocol import digest, final_text, read, save, target_path


VERSION = "gpqa-final-letter-v2"
LETTER = r"(?:\\boxed\{\s*([A-D])\s*\}|\(?([A-D])\)?)"
CHOICE = re.compile(rf"^(?:\$\s*)?{LETTER}(?:\s*\$)?[.!]?$", re.IGNORECASE)
EXPLICIT = re.compile(
    rf"\b(?:(?:the\s+)?(?:final\s+|correct\s+|best\s+)?(?:answer|option|choice))"
    rf"\s*(?:is\b|would be\b|[:=])\s*(?:option\s+)?\$?\s*{LETTER}"
    rf"(?=\s*(?:[.!:),]|$|\$|\s[-–—]))",
    re.IGNORECASE,
)
OPTION_LINE = re.compile(r"^\(?([A-D])[.)]\s+\S", re.IGNORECASE)


def answer_letter(final):
    clean = (final.replace("\x08oxed{", r"\boxed{").replace("**", "").replace("\x60", "")
             .replace(r"\[", "").replace(r"\]", "").replace(r"\(", "").replace(r"\)", ""))
    lines = [line.strip() for line in clean.splitlines() if line.strip()]
    if not lines:
        return None
    direct = CHOICE.fullmatch(lines[-1])
    if direct:
        return (direct.group(1) or direct.group(2)).upper()
    last_section = re.split(r"\n\s*\n", clean.strip())[-1].splitlines()
    if len(last_section) == 1:
        option = OPTION_LINE.match(last_section[0].strip())
        if option:
            return option.group(1).upper()
    for line in reversed(lines[-3:]):
        matches = list(EXPLICIT.finditer(line))
        if matches:
            letters = {str(m.group(1) or m.group(2)).upper() for m in matches}
            return next(iter(letters)) if len(letters) == 1 else None
    return None


@lru_cache(maxsize=1)
def gold_map(root):
    return read(root / "data" / "gpqa-gold.json")


@lru_cache(maxsize=1)
def deployed_tokenizer(model, base):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(target_path(model, base) / "tokenizer.json"))


def score_gpqa(root, result_path, row, result_sha):
    score_path = result_path.with_name("score.final.json")
    if score_path.is_file():
        score = read(score_path)
        if score.get("result_sha256") == result_sha and score.get("scorer") == VERSION:
            return score
        raise ValueError(f"Final score failed validation at {score_path}")
    tokenizer = deployed_tokenizer(row["model"], root.parents[1])
    tokens = row["output_ids"][:-1] if row["stop"] == "eos" else row["output_ids"]
    answer = answer_letter(final_text(tokenizer.decode(tokens, skip_special_tokens=False)))
    gold = gold_map(root)[row["case"]]
    original = result_path.with_name("score.json")
    score = dict(scorer=VERSION, scorer_sha256=digest(Path(__file__)), result_sha256=result_sha,
                 gold=gold, answer=answer, correct=answer == gold,
                 status="scored" if answer else "invalid_model_answer",
                 provisional_score_sha256=digest(original) if original.is_file() else None)
    save(score_path, score, exclusive=True)
    return score
