"""Step 3: train the byte-level BPE tokenizer (32,768 tokens) and pack cleaned docs into uint16 .bin files.

    python -m data.pack
Outputs: data/tokenizer.json, data/packed/train.bin, data/packed/val.bin
Every 200th document goes to val.bin (about 0.5%).
"""
import argparse
import json
import os

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from jarvis.chat import SPECIAL_TOKENS


def train_tokenizer(files, out_path, vocab_size):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train(files, trainer)
    tok.save(out_path)
    print(f"tokenizer saved: {out_path} (vocab {tok.get_vocab_size()})")


def pack(docs_path, tok, out_dir):
    eos = tok.token_to_id("<|eos|>")
    files = {
        "train": open(os.path.join(out_dir, "train.bin"), "wb"),
        "val": open(os.path.join(out_dir, "val.bin"), "wb"),
    }
    counts = {"train": 0, "val": 0}
    with open(docs_path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            split = "val" if i % 200 == 0 else "train"
            ids = tok.encode(json.loads(line)["text"]).ids + [eos]
            files[split].write(np.asarray(ids, dtype=np.uint16).tobytes())
            counts[split] += len(ids)
    for fh in files.values():
        fh.close()
    print(f"tokens packed: train {counts['train']:,}, val {counts['val']:,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default="data/clean/pretrain_docs.jsonl")
    ap.add_argument("--out", default="data/packed")
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--vocab", type=int, default=32768)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    corpus = os.path.join(a.out, "corpus.txt")
    with open(a.docs, encoding="utf-8") as src, open(corpus, "w", encoding="utf-8") as dst:
        for line in src:
            dst.write(json.loads(line)["text"] + "\n\n")
    train_tokenizer([corpus], a.tokenizer, a.vocab)

    tok = Tokenizer.from_file(a.tokenizer)
    pack(a.docs, tok, a.out)
