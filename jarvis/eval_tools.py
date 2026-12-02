"""Held-out eval for tool calling. None of these phrasings appear in data/make_tool_data.py.

    python -m eval_tools --ckpt checkpoints/sft_last.pt
"""
import argparse
import sys

import torch
from tokenizers import Tokenizer

from agent import complete
from jarvis.chat import with_system
from jarvis.model import load_checkpoint
from runtime.tools import parse_call

# (utterance, expected tool or None for "must NOT call a tool", expected arguments)
CASES = [
    ("could you capture whatever is on my display right now", "take_screenshot", {"target": "full_screen"}),
    ("snap a picture of this window only", "take_screenshot", {"target": "active_window"}),
    ("i need a picture of my screen", "take_screenshot", {"target": "full_screen"}),
    ("record my desktop now", "start_recording", {}),
    ("kindly begin capturing the screen video", "start_recording", {}),
    ("shut off the recording please", "stop_recording", {}),
    ("end the screen capture now", "stop_recording", {}),
    # negatives: the model must answer in words
    ("hey what does the recording say", None, None),
    ("is the recording still going", None, None),
    ("dont record anything right now", None, None),
    ("what is a screenshot used for", None, None),
    ("i stopped the recording yesterday, was it saved", None, None),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max_new", type=int, default=64, help="tokens to generate per case")
    ap.add_argument("--min_accuracy", type=float, default=0.0,
                    help="exit with an error if tool-call accuracy is below this (0 = report only)")
    a = ap.parse_args()

    device = torch.device(a.device)
    tok = Tokenizer.from_file(a.tokenizer)
    end_id = tok.token_to_id("<|end|>")
    model = load_checkpoint(a.ckpt, device)

    pos_ok = pos_n = false_calls = neg_n = 0
    for utt, want_name, want_args in CASES:
        out = complete(model, tok, with_system([{"role": "user", "content": utt}]), device, end_id, max_new=a.max_new)
        call = parse_call(out)
        if want_name is None:
            neg_n += 1
            false_calls += call is not None          # a false tool call is a real call
            # the reply must also be real words: not silent and not one word repeated
            ok = call is None and len(set(out.split())) >= 3
        else:
            pos_n += 1
            ok = (call is not None and "error" not in call
                  and call.get("name") == want_name and call.get("arguments", {}) == want_args)
            pos_ok += ok
        print(f"{'PASS' if ok else 'FAIL'}  {utt!r:58} -> {out[:90]!r}")

    acc = pos_ok / max(1, pos_n)
    print(f"\ntool-call accuracy: {pos_ok}/{pos_n} ({acc:.0%})    false tool calls on non-tool input: {false_calls}/{neg_n}")
    if acc < a.min_accuracy or false_calls > 0:
        print(f"EVAL FAILED: accuracy {acc:.0%} (required {a.min_accuracy:.0%}), false tool calls: {false_calls}")
        sys.exit(1)


if __name__ == "__main__":
    main()
