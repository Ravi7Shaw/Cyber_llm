"""Step 2: clean raw data.
  - pretrain docs: NFC normalise, strip control characters, quality heuristics,
    English-prose check, exact dedup on normalised text
  - OASST1: rebuild the message trees into multi-turn English chats using the best-ranked replies

    python -m data.clean
Outputs: data/clean/pretrain_docs.jsonl and data/clean/oasst_sft.jsonl
"""
import argparse
import hashlib
import json
import os
import re
import unicodedata

CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
COMMON_EN = set("""the be to of and a in that have i it for not on with he as you do at this but his by from
they we say her she or an will my one all would there their what so up out if about who get which go me when
make can like time no just him know take people into year your good some could them see other than then now
look only come its over think also back after use two how our work first well way even new want because any
these give day most us is are was were been has had did does am""".split())


def normalize(text):
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = CTRL.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def english_ratio(text):
    words = re.findall(r"[a-z']+", text.lower())
    return sum(w in COMMON_EN for w in words) / len(words) if words else 0.0


def quality_ok(text, min_chars=300, max_chars=50_000):
    n = len(text)
    if not (min_chars <= n <= max_chars):
        return False
    if sum(c.isalpha() for c in text) / n < 0.6:           # mostly symbols or numbers
        return False
    lines = [l for l in text.split("\n") if l.strip()]
    if lines and len(set(lines)) / len(lines) < 0.7:       # repeated boilerplate
        return False
    words = text.split()
    if words and sum(map(len, words)) / len(words) > 12:   # base64, URL or junk dumps
        return False
    return english_ratio(text) >= 0.15                     # not English prose


def fingerprint(text):
    return hashlib.sha1(re.sub(r"\W+", " ", text.lower()).strip().encode()).hexdigest()


def clean_docs(srcs, dst):
    seen, kept, dropped = set(), 0, 0
    with open(dst, "w", encoding="utf-8") as out:
        for src in srcs:
            with open(src, encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    text = normalize(rec["text"])
                    fp = fingerprint(text)
                    if not quality_ok(text) or fp in seen:
                        dropped += 1
                        continue
                    seen.add(fp)
                    kept += 1
                    out.write(json.dumps({"source": rec.get("source"), "text": text}, ensure_ascii=False) + "\n")
    print(f"pretrain docs: kept {kept:,}, dropped {dropped:,}")


def oasst_conversations(src, dst, max_chars=4000):
    msgs = {}
    with open(src, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["lang"] == "en" and not r["deleted"] and r["review_result"] and r["text"]:
                msgs[r["message_id"]] = r

    rows, seen = [], set()
    for r in msgs.values():
        # take each best-ranked assistant reply, then walk up to the root prompt
        if r["role"] != "assistant" or r["rank"] not in (0, None):
            continue
        chain = [r]
        while chain[-1]["parent_id"] in msgs:
            chain.append(msgs[chain[-1]["parent_id"]])
        if chain[-1]["parent_id"] is not None:            # broken tree: an ancestor is missing
            continue
        chain.reverse()
        roles = [c["role"] for c in chain]
        if roles[0] != "prompter" or any(a == b for a, b in zip(roles, roles[1:])):
            continue
        messages = [{"role": "user" if c["role"] == "prompter" else "assistant",
                     "content": c["text"].strip()} for c in chain]
        if sum(len(m["content"]) for m in messages) > max_chars:
            continue
        key = fingerprint(messages[-1]["content"])
        if key in seen:
            continue
        seen.add(key)
        rows.append({"source": "oasst1", "messages": messages})

    with open(dst, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"oasst conversations: {len(rows):,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/clean")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    doc_srcs = [os.path.join(a.raw, f) for f in ("fineweb_edu.jsonl", "tinystories.jsonl")
                if os.path.exists(os.path.join(a.raw, f))]
    clean_docs(doc_srcs, os.path.join(a.out, "pretrain_docs.jsonl"))
    oasst_conversations(os.path.join(a.raw, "oasst1.jsonl"), os.path.join(a.out, "oasst_sft.jsonl"))
