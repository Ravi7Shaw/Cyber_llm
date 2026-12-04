"""Chat with Jarvis in the terminal. The model decides whether to call a tool;
runtime/tools.py runs it (currently fake: it only prints).

    python agent.py --ckpt checkpoints/sft_last.pt

respond() is shared with the voice chat (speech/voice_chat.py), so both behave the same.
"""
import argparse
import json

import torch
from tokenizers import Tokenizer

from jarvis.chat import encode_prompt, with_system
from jarvis.model import load_checkpoint
from runtime.tools import dispatch, parse_call

MAX_HISTORY_MESSAGES = 12  # older turns are dropped; the system prompt is always kept


def fit_messages(tok, messages, budget):
    """Drop the oldest non-system messages until the prompt fits in `budget` tokens.
    The system prompt (which lists the tools) is never dropped."""
    system, rest = messages[0], messages[1:]
    while True:
        ids = encode_prompt(tok, [system] + rest)
        if len(ids) <= budget or len(rest) <= 1:
            return [system] + rest, ids
        rest = rest[1:]


@torch.no_grad()
def complete(model, tok, messages, device, end_id, max_new=160):
    budget = model.cfg.max_seq_len - max_new
    messages, ids = fit_messages(tok, messages, budget)
    if len(ids) > budget:
        return "That message is too long for me to read. Please shorten it."
    out = model.generate(torch.tensor([ids], device=device), max_new_tokens=max_new, eos_id=end_id)
    gen = out[0, len(ids):].tolist()
    if end_id in gen:
        gen = gen[:gen.index(end_id)]
    return tok.decode(gen, skip_special_tokens=False).strip()


def respond(model, tok, history, user_text, device, end_id, max_new=160):
    """One conversation turn: the model's reply, a tool call if it asks for one, then the final reply.
    Returns (reply, tool_log, new_turns). It prints and speaks nothing."""
    turns = [{"role": "user", "content": user_text}]
    tool_log = None
    reply = complete(model, tok, with_system(history + turns), device, end_id, max_new)
    call = parse_call(reply)
    if call is not None:
        result = dispatch(call)
        tool_log = (call, result)
        turns += [{"role": "assistant", "content": reply},
                  {"role": "tool", "content": json.dumps(result)}]
        reply = complete(model, tok, with_system(history + turns), device, end_id, max_new)
    turns.append({"role": "assistant", "content": reply})
    return reply, tool_log, turns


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
        reply, tool_log, turns = respond(model, tok, history, user, device, end_id, a.max_new)
        if tool_log is not None:
            call, result = tool_log
            print(f"  [tool] {json.dumps(call)} -> {result}")
        print(f"jarvis> {reply}")
        history = (history + turns)[-MAX_HISTORY_MESSAGES:]


if __name__ == "__main__":
    main()
