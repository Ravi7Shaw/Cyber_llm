"""Chat format and tool schema. Training, evaluation and the agent all import this file,
so the prompt format cannot drift between them.

Turn format:  <|role|> content <|end|>
Tool call:    assistant content starts with <|call|>{"name": ..., "arguments": {...}}
Tool result:  role "tool" with a JSON object as content
"""
import json

SPECIAL_TOKENS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|system|>", "<|user|>",
                  "<|assistant|>", "<|tool|>", "<|call|>", "<|end|>"]

TOOL_SPECS = [
    {"name": "take_screenshot", "arguments": {"target": "full_screen | active_window"},
     "description": "Take a screenshot of the whole screen or only the active window."},
    {"name": "start_recording", "arguments": {}, "description": "Start recording the screen."},
    {"name": "stop_recording", "arguments": {}, "description": "Stop the current screen recording."},
    {"name": "dig_lookup", "arguments": {"name": "hostname", "record_type": "A | AAAA | MX | NS | TXT | CNAME"},
     "description": "Look up DNS records for a hostname."},
    {"name": "nmap_scan", "arguments": {"target": "IPv4 address or range up to /24", "profile": "quick | services"},
     "description": "Scan a target the user is authorised to scan, with a preset profile."},
]

SYSTEM_PROMPT = (
    "You are Alfred, a polite assistant on the user's computer. "
    'If the user asks you to run one of the tools below, reply ONLY with <|call|>{"name": ..., "arguments": {...}}. '
    "If the user asks a question, makes a statement, or says not to do something, answer in plain English "
    "and do not call a tool.\nTools: " + json.dumps(TOOL_SPECS)
)


def encode_turn(tok, role, content, train):
    head = tok.encode(f"<|{role}|>").ids
    body = tok.encode(content + "<|end|>").ids
    labels = [-100] * len(head) + (body if train else [-100] * len(body))
    return head + body, labels


def build_example(tok, messages, max_len=None):
    """Returns (ids, labels). labels[i] == ids[i] only for tokens we want to learn from."""
    ids, labels = [tok.token_to_id("<|bos|>")], [-100]
    for m in messages:
        # by default only assistant turns are trained on
        t_ids, t_labels = encode_turn(tok, m["role"], m["content"], m.get("train", m["role"] == "assistant"))
        ids += t_ids
        labels += t_labels
    if max_len:
        ids, labels = ids[:max_len], labels[:max_len]
    return ids, labels


def encode_prompt(tok, messages):
    """Prompt for generation: everything so far, then an open assistant header."""
    ids, _ = build_example(tok, messages)
    return ids + tok.encode("<|assistant|>").ids


def with_system(messages):
    if messages and messages[0]["role"] == "system":
        return messages
    return [{"role": "system", "content": SYSTEM_PROMPT}] + messages
