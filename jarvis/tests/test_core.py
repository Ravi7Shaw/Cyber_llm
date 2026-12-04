"""Core self-tests. Run with:  python -m tests.test_core
Runs on CPU in a few minutes and needs no downloads.
"""
import math
import os
import random
import sys
import tempfile

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

from jarvis.chat import SPECIAL_TOKENS, build_example, encode_prompt, with_system
from jarvis.model import Jarvis, JarvisConfig
from runtime.tools import dispatch, parse_call

PASSED = []


def check(name, cond, detail=""):
    if not cond:
        raise AssertionError(f"{name} FAILED {detail}")
    PASSED.append(name)
    print(f"  ok  {name}")


def tiny_cfg(**kw):
    base = dict(vocab_size=256, n_layers=2, dim=64, n_heads=4, n_kv_heads=2,
                ffn_dim=128, max_seq_len=64)
    base.update(kw)
    return JarvisConfig(**base)


def tiny_tokenizer(vocab=600):
    """Small byte-level BPE trained on synthetic text, with our special tokens."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    words = "start stop take screenshot recording record the what does say is my screen window please".split()
    text = "\n".join(" ".join(random.Random(i).choice(words) for _ in range(12)) for i in range(400))
    path = os.path.join(tempfile.mkdtemp(), "c.txt")
    open(path, "w").write(text)
    tok.train([path], trainers.BpeTrainer(vocab_size=vocab, special_tokens=SPECIAL_TOKENS,
                                          initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return tok


def test_b0_param_count():
    m = Jarvis(JarvisConfig())
    n = sum(p.numel() for p in m.parameters())
    check("B0 parameter count is 100,682,496", n == 100_682_496, f"got {n:,}")


def test_tied_embeddings_and_shapes():
    m = Jarvis(tiny_cfg())
    check("embeddings are tied", m.lm_head.weight is m.tok_emb.weight)
    idx = torch.randint(0, 256, (2, 16))
    logits, loss = m(idx, idx)
    check("logits shape", tuple(logits.shape) == (2, 16, 256), str(tuple(logits.shape)))
    check("initial loss is finite and in a sane range around ln(V)",
          math.isfinite(loss.item()) and math.log(256) - 2.0 < loss.item() < math.log(256) + 1.0,
          f"loss={loss.item():.3f}")


def test_causal_masking():
    torch.manual_seed(0)
    m = Jarvis(tiny_cfg()).eval()
    a = torch.randint(0, 256, (1, 20))
    b = a.clone()
    b[0, 12] = (b[0, 12] + 7) % 256           # change a FUTURE token (position 12)
    with torch.no_grad():
        la, _ = m(a)
        lb, _ = m(b)
    same_past = torch.allclose(la[0, :12], lb[0, :12], atol=1e-5)
    check("causal: changing future token leaves past logits unchanged", same_past)


def test_backward_reaches_all_weights():
    m = Jarvis(tiny_cfg())
    idx = torch.randint(0, 256, (2, 16))
    _, loss = m(idx, idx)
    loss.backward()
    missing = [n for n, p in m.named_parameters() if p.grad is None]
    check("gradients reach every trainable weight", not missing, str(missing[:3]))


def test_learns_to_memorise():
    """If the training loop and model are wired correctly, a tiny model memorises one sequence."""
    torch.manual_seed(0)
    m = Jarvis(tiny_cfg())
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    seq = torch.randint(0, 256, (1, 33))
    x, y = seq[:, :-1], seq[:, 1:]
    first = None
    for _ in range(300):
        _, loss = m(x, y)
        if first is None:
            first = loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    check("model learns (loss drops by more than 80%)", loss.item() < 0.2 * first,
          f"first={first:.2f} last={loss.item():.3f}")


def test_generate_greedy():
    torch.manual_seed(0)
    m = Jarvis(tiny_cfg()).eval()
    out = m.generate(torch.randint(0, 256, (1, 5)), max_new_tokens=10, temperature=0.0)
    check("greedy generate returns prompt + 10 tokens", out.shape == (1, 15), str(tuple(out.shape)))
    out2 = m.generate(out[:, :5], max_new_tokens=10, temperature=0.0)
    check("greedy generate is deterministic", torch.equal(out, out2))


def test_chat_label_masking():
    tok = tiny_tokenizer()
    msgs = with_system([
        {"role": "user", "content": "take a screenshot"},
        {"role": "assistant", "content": "<|call|>{\"name\": \"take_screenshot\", \"arguments\": {}}"},
        {"role": "tool", "content": "{\"status\": \"ok\"}"},
        {"role": "assistant", "content": "Done."},
    ])
    ids, labels = build_example(tok, msgs)
    trained = [i for i, l in enumerate(labels) if l != -100]
    trained_text = tok.decode([ids[i] for i in trained], skip_special_tokens=False)
    check("system and user text are NOT trained on", "take a screenshot" not in trained_text
          and "You are Alfred" not in trained_text)
    check("tool-call and final reply ARE trained on",
          "<|call|>" in trained_text and "Done." in trained_text, trained_text[:80])
    check("tool result is NOT trained on", "status" not in trained_text)
    check("labels align with ids", len(ids) == len(labels))
    prompt = encode_prompt(tok, with_system([{"role": "user", "content": "hi"}]))
    check("generation prompt ends with the assistant header",
          prompt[-1] == tok.token_to_id("<|assistant|>"))


def test_tool_dispatch():
    check("plain answer is not a call", parse_call("I can't read recordings yet.") is None)
    call = parse_call('<|call|>{"name": "start_recording", "arguments": {}}')
    check("call parses", call["name"] == "start_recording")
    check("unknown tool is rejected", dispatch({"name": "rm_rf", "arguments": {}})["status"] == "error")
    check("bad target is rejected",
          dispatch({"name": "take_screenshot", "arguments": {"target": "../etc"}})["status"] == "error")
    check("malformed JSON is rejected", dispatch(parse_call("<|call|>{oops")) ["status"] == "error")


def test_sft_loader_drops_long_examples_not_truncates():
    """Regression: truncating long examples removed the assistant reply entirely."""
    import json as _json
    from train import SFTData
    tok = tiny_tokenizer()
    path = os.path.join(tempfile.mkdtemp(), "sft.jsonl")
    with open(path, "w") as f:
        f.write(_json.dumps({"messages": [{"role": "user", "content": "hi"},
                                          {"role": "assistant", "content": "ok"}]}) + "\n")
        f.write(_json.dumps({"messages": [{"role": "user", "content": "word " * 2000},
                                          {"role": "assistant", "content": "done"}]}) + "\n")
    d = SFTData(path, tok, seq_len=1024)  # the system prompt alone is several hundred tokens with the test tokenizer
    check("SFT keeps only the example that fits", len(d.items) == 1, f"kept {len(d.items)}")
    ids, labels = d.items[0]
    check("kept example still has assistant tokens to learn from", any(l != -100 for l in labels))
    x, y = d.batch(2, torch.device("cpu"))
    check("SFT batch has the right shape", tuple(x.shape) == (2, 1024) and tuple(y.shape) == (2, 1024))


def test_tinystories_splitter():
    """Regression: the datasets loader splits TinyStories on newlines; we split on <|endoftext|>."""
    from data.download import iter_tinystories
    path = os.path.join(tempfile.mkdtemp(), "ts.txt")
    open(path, "w", encoding="utf-8").write(
        "Once upon a time.\nA cat sat.<|endoftext|>\nSecond story\nline two.<|endoftext|>\n\nThird.<|endoftext|>")
    stories = list(iter_tinystories(path, 10))
    check("TinyStories: 3 stories, multi-line story kept whole",
          len(stories) == 3 and stories[1] == "Second story\nline two.", str(stories))


if __name__ == "__main__":
    random.seed(0)
    torch.manual_seed(0)
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    failed = []
    for t in tests:
        print(t.__name__)
        try:
            t()
        except (Exception, SystemExit) as e:  # report every failure, not just the first
            failed.append(f"{t.__name__}: {e}")
            print(f"  FAIL {e}")
    print(f"\n{len(PASSED)} checks passed, {len(failed)} test(s) failed")
    if failed:
        print("\n".join(failed))
        sys.exit(1)
