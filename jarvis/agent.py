"""Chat with Jarvis in the terminal. The model decides whether to call a tool;
runtime/tools.py runs it (currently fake: it only prints).

    python agent.py --ckpt checkpoints/sft_last.pt
"""
import argparse
import json

import torch
from tokenizers import Tokenizer

from jarvis.chat import encode_prompt, with_system
from jarvis.model import load_checkpoint
from runtime.tools import dispatch, parse_call


@torch.no_grad()
def complete(model, tok, messages, device, end_id, max_new=160):
    ids = encode_prompt(tok, messages)
    out = model.generate(torch.tensor([ids], device=device), max_new_tokens=max_new, eos_id=end_id)
    gen = out[0, len(ids):].tolist()
    if end_id in gen:
        gen = gen[:gen.index(end_id)]
    return tok.decode(gen, skip_special_tokens=False).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max_new", type=int, default=160)
    a = ap.parse_args()

    device = torch.device(a.device)
    tok = Tokenizer.from_file(a.tokenizer)
    end_id = tok.token_to_id("<|end|>")
    model = load_checkpoint(a.ckpt, device)

    history = []
    print("Jarvis ready. Type 'quit' to exit.")
    while True:
        user = input("you> ").strip()
        if user.lower() in ("quit", "exit"):
            break
        if not user:
            continue

        turns = [{"role": "user", "content": user}]
        reply = complete(model, tok, with_system(history + turns), device, end_id, max_new=a.max_new)
        call = parse_call(reply)
        if call is not None:
            result = dispatch(call)
            print(f"  [tool] {json.dumps(call)} -> {result}")
            turns += [{"role": "assistant", "content": reply},
                      {"role": "tool", "content": json.dumps(result)}]
            reply = complete(model, tok, with_system(history + turns), device, end_id, max_new=a.max_new)

        turns.append({"role": "assistant", "content": reply})
        history += turns
        print(f"jarvis> {reply}")


if __name__ == "__main__":
    main()
