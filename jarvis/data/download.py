"""Step 1: download raw data to data/raw/*.jsonl and write MANIFEST.json with license notes.

    pip install datasets
    python -m data.download --fineweb_docs 1000000 --tinystories

Confirm each license on the dataset card before any commercial use.
"""
import argparse
import itertools
import json
import os

from datasets import load_dataset
from huggingface_hub import hf_hub_download


def dump(rows, path):
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    print(f"{os.path.basename(path)}: {n:,} rows")
    return n


def iter_tinystories(path, limit):
    """Yield stories from TinyStories-train.txt. Stories are separated by <|endoftext|>."""
    buf, n = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if "<|endoftext|>" in line:
                before, _, after = line.partition("<|endoftext|>")
                buf.append(before)
                story = "".join(buf).strip()
                buf = [after]
                if story:
                    yield story
                    n += 1
                    if n >= limit:
                        return
            else:
                buf.append(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--fineweb_docs", type=int, default=1_000_000)
    ap.add_argument("--tinystories", action="store_true")
    ap.add_argument("--tinystories_docs", type=int, default=500_000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    manifest = {}

    # Human-written multi-turn chats (used in the SFT stage)
    oasst = load_dataset("OpenAssistant/oasst1")  # DatasetDict with train and validation splits
    keep = ("message_id", "parent_id", "role", "lang", "rank", "deleted", "review_result", "text")
    manifest["oasst1"] = {
        "repo": "OpenAssistant/oasst1", "license": "Apache-2.0 (checked on dataset card)",
        "rows": dump(({**{k: r[k] for k in keep}, "source": "oasst1"}
                      for r in itertools.chain(oasst["train"], oasst["validation"])),
                     os.path.join(a.out, "oasst1.jsonl")),
    }

    # Educational English web text (pretraining)
    fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    manifest["fineweb_edu"] = {
        "repo": "HuggingFaceFW/fineweb-edu", "license": "ODC-BY (checked on dataset card)",
        "rows": dump(({"source": "fineweb_edu", "text": r["text"]}
                      for r in itertools.islice(fw, a.fineweb_docs)),
                     os.path.join(a.out, "fineweb_edu.jsonl")),
    }

    # Simple, clean English stories: very effective for teaching grammar to small models
    if a.tinystories:
        # The datasets loader splits this file on newlines, which breaks the stories.
        # Read the raw .txt file and split on <|endoftext|> instead.
        ts_path = hf_hub_download("roneneldan/TinyStories", "TinyStories-train.txt", repo_type="dataset")
        manifest["tinystories"] = {
            "repo": "roneneldan/TinyStories", "license": "CDLA-Sharing-1.0 (checked on dataset card)",
            "rows": dump(({"source": "tinystories", "text": s}
                          for s in iter_tinystories(ts_path, a.tinystories_docs)),
                         os.path.join(a.out, "tinystories.jsonl")),
        }

    with open(os.path.join(a.out, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("manifest written")


if __name__ == "__main__":
    main()
