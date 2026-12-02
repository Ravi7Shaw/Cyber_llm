"""Offline fixtures: writes small files in the SAME schema as the real HuggingFace datasets.
Used to test the whole pipeline when HuggingFace is unreachable. It is NOT training data.

    python -m tests.make_fixture --out data/raw
"""
import argparse
import json
import os
import random

WORDS = ("the water river city people think system model learn read write light stone garden "
         "music history question answer simple large small green quickly carefully because while "
         "children school science energy cells language computer program data number").split()
STOP = "the of and to a in is that it for on with as are was be this by at or an".split()


def sentence(rng):
    n = rng.randint(8, 16)
    words = [rng.choice(STOP + WORDS) for _ in range(n)]
    return " ".join(words).capitalize() + "."


def prose(rng, sentences):
    return " ".join(sentence(rng) for _ in range(sentences))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--docs", type=int, default=400)
    a = ap.parse_args()
    rng = random.Random(0)
    os.makedirs(a.out, exist_ok=True)

    # FineWeb-Edu style documents
    with open(os.path.join(a.out, "fineweb_edu.jsonl"), "w", encoding="utf-8") as f:
        for _ in range(a.docs):
            f.write(json.dumps({"source": "fineweb_edu", "text": prose(rng, 12)}) + "\n")

    # TinyStories style
    with open(os.path.join(a.out, "tinystories.jsonl"), "w", encoding="utf-8") as f:
        for _ in range(a.docs // 4):
            f.write(json.dumps({"source": "tinystories", "text": prose(rng, 10)}) + "\n")

    # OASST1 style message trees with the real column names
    rows, n = [], 0

    def msg(parent, role, text, lang="en", rank=None, deleted=False, review=True):
        nonlocal n
        n += 1
        mid = f"m{n}"
        rows.append({"source": "oasst1", "message_id": mid, "parent_id": parent, "role": role,
                     "lang": lang, "rank": rank, "deleted": deleted, "review_result": review, "text": text})
        return mid

    for t in range(60):
        root = msg(None, "prompter", f"Question {t}: " + prose(rng, 2))
        a1 = msg(root, "assistant", "Answer: " + prose(rng, 3), rank=0)
        msg(root, "assistant", "Worse answer: " + prose(rng, 2), rank=1)
        msg(a1, "prompter", "Follow up: " + prose(rng, 1))
        a2 = msg(rows[-1]["message_id"], "assistant", "Second answer: " + prose(rng, 2), rank=0)
        if t % 10 == 0:  # some messages that must be filtered out
            msg(root, "assistant", "Deleted reply", rank=0, deleted=True)
            msg(root, "assistant", "Other language reply", lang="de", rank=0)

    with open(os.path.join(a.out, "oasst1.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"fixtures written to {a.out}: fineweb {a.docs}, tinystories {a.docs // 4}, oasst rows {len(rows)}")


if __name__ == "__main__":
    main()
