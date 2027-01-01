"""Freeze and export paired, single-turn benchmark inputs. Python 3.9+, standard library."""
import argparse
import collections
import csv
import hashlib
import io
import json
from pathlib import Path
import time
import urllib.request

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / 'sources.json').read_text(encoding="utf-8"))
SEED = "446"
QUOTA = {"RB": 4, "LF": 1, "AH": 40}

def digest(x):
    return hashlib.sha256(x.encode("utf-8")).hexdigest()

def get_rows(source, cache):
    path = cache / (source["key"] + ".jsonl")
    if not path.exists():
        url = "https://raw.githubusercontent.com/{repository_full_name}/{ref}/{path}".format(**source)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=45) as r:
                    data = r.read()
                records = [json.loads(s) for s in data.decode('utf-8-sig').split('\n') if s.strip()]
                if not records:
                    raise ValueError("empty source")
                path.write_bytes(data)
                break
            except (OSError, ValueError) as err:
                if attempt == 2:
                    raise RuntimeError(f"Check network or populate {path} from {url}") from err
                time.sleep(2**attempt)
    for line, s in enumerate(path.read_text(encoding='utf-8-sig').split('\n'), 1):
        if s.strip():
            yield line, json.loads(s)

def candidates(cache):
    for src in SOURCES:
        tag = src["tag"]
        for i, obj in get_rows(src, cache):
            if tag == "AH" and obj["category"] != "creative_writing":
                continue
            if tag == "RB":
                label = obj["role"]
                question = obj["question"]
                messages = [{"role":"system","content":f"Respond in character as {label}."}]
            else:
                label = "creative_writing" if tag == "AH" else Path(src["path"]).stem.split("_",1)[1]
                question = obj["prompt"]
                messages = []
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"Blank prompt at {src['path']}:{i}")
            messages.append({"role":"user", "content": question})
            key = f"{tag}-{src['key']}-{i:04d}"
            signature = digest(json.dumps(messages, sort_keys=True, separators=(',',':'), ensure_ascii=False))
            yield {"id":key, "suite":tag, "stratum":label,"source":src["key"],
                   "line":i, "uid":obj.get("uid",""), "sha256":signature, "messages":messages}

def select(cache):
    groups = collections.defaultdict(list)
    for row in candidates(cache):
        groups[row["suite"], row["stratum"]].append(row)
    if collections.Counter(k[0] for k in groups) != {"RB":10,"AH":1,"LF":38}:
        raise ValueError("unexpected group counts")
    picked = []
    seen = set()
    for (tag, label), rows in sorted(groups.items()):
        quota = QUOTA[tag]
        n = 0
        for item in sorted(rows, key=lambda x:digest(SEED+"|sample|"+x["id"])):
            if item["sha256"] in seen:
                continue
            seen.add(item["sha256"])
            item["split"] = "pilot" if n < quota else "holdout"
            picked.append(item)
            n += 1
            if n == quota*3:
                break
        if n != quota*3:
            raise ValueError("too few unique inputs: "+label)
    return sorted(picked, key=lambda x:digest(SEED+"|order|"+x["id"]))

def manifest(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["id","suite","stratum","split","source","line","uid","sha256"],
                            extrasaction="ignore",lineterminator="\n")
    writer.writeheader()
    writer.writerows(sorted(rows,key=lambda x: (x["split"]!="pilot", x["suite"],x["stratum"], x["id"])))
    return buf.getvalue()

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=HERE/"cache")
    ap.add_argument("--out", type=Path, default=HERE/"inputs")
    ap.add_argument("--split", choices=("pilot","holdout","both"), default="pilot")
    args = ap.parse_args()
    args.cache.mkdir(parents=True,exist_ok=True)
    rows = select(args.cache)
    if manifest(rows) != (HERE/"manifest.csv").read_text(encoding="utf-8"):
        raise ValueError("Frozen IDs or prompt hashes changed. Check the cache and sources.json.")
    args.out.mkdir(parents=True,exist_ok=True)
    for split in (["pilot","holdout"] if args.split == "both" else [args.split]):
        dest = args.out / (split+".jsonl")
        subset = [x for x in rows if x["split"]==split]
        output = "".join(json.dumps(x, ensure_ascii=False)+"\n" for x in subset)
        if dest.exists() and dest.read_text(encoding="utf-8") != output:
            raise FileExistsError(f"{dest} differs. Choose a fresh --out.")
        dest.write_text(output,encoding="utf-8")
        print(dest, len(subset),dict(collections.Counter(x["suite"] for x in subset)))

if __name__=="__main__":
    main()
