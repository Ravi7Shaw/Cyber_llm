"""Generate tool-use SFT data and mix it with OASST1 chats.

Positive: user asks for an action -> <|call|>{json} -> tool result -> short confirmation.
Negative: questions about recordings, refusals, statements -> plain answer, NO tool call.
The held-out eval phrasings live in eval_tools.py and are never generated here.

    python -m data.make_tool_data --oasst data/clean/oasst_sft.jsonl --out data/sft/sft_mix.jsonl
"""
import argparse
import json
import os
import random

POSITIVE = [
    ("take_screenshot", {"target": "full_screen"}, [
        "take a screenshot", "take a screen shot", "screenshot please", "capture the screen",
        "snap my screen", "take screenshot", "print screen", "grab a screenshot of the whole screen",
        "can u take screenshot", "ss my screen", "capture everything on my screen",
        "i want a screenshot now", "screenshot the whole display", "take a full screenshot"]),
    ("take_screenshot", {"target": "active_window"}, [
        "screenshot this window", "take a screenshot of the active window", "capture just the current window",
        "screenshot of the window i'm on", "take a shot of this app window", "screenshot only this window"]),
    ("start_recording", {}, [
        "start recording", "start the recording", "begin recording", "record my screen",
        "please start recording now", "can you start recording", "hit record", "start recording the screen",
        "i want you to start recording", "record this", "turn on recording", "start screen recording",
        "strt recording", "start rec", "go ahead and record", "record the screen for me"]),
    ("stop_recording", {}, [
        "stop recording", "stop the recording", "end the recording", "finish recording", "stop rec",
        "halt the recording", "turn off the recording", "that's enough, stop recording",
        "stop the screen recording", "end recording", "stop it recording", "stop recording now"]),
]

# Fake tool results and the confirmation the assistant gives after them
RESULTS = {
    "take_screenshot": ({"status": "ok", "path": "/tmp/jarvis/shot_0001.png"},
                        "Done. I saved the screenshot to /tmp/jarvis/shot_0001.png."),
    "start_recording": ({"status": "ok"}, "Recording has started."),
    "stop_recording": ({"status": "ok"}, "Recording stopped."),
}

NEGATIVE = [
    ("hey what does the recording say", "I can't read or play back recordings yet. I can start a recording, stop one, or take a screenshot."),
    ("what does the recording say", "I can't read or play back recordings yet. I can start a recording, stop one, or take a screenshot."),
    ("what's in my last recording", "I can't open recordings yet, so I don't know what's in it."),
    ("is the recording running right now?", "I can't check the recording status yet. Tell me if you want me to start or stop one."),
    ("how long was my last recording", "I don't have access to recording details yet."),
    ("did the recording save properly?", "I can't check saved recordings yet."),
    ("can you tell me what the recording is about", "I can't watch or summarize recordings yet."),
    ("summarize my recording", "I can't summarize recordings yet."),
    ("what did the recording capture", "I can't see the contents of recordings yet."),
    ("don't start recording", "Okay, I won't start a recording."),
    ("do not take a screenshot", "Okay, I won't take a screenshot."),
    ("no need to stop the recording", "Okay, I'll leave the recording running."),
    ("please don't record this", "Understood, I won't record."),
    ("never mind, don't take a screenshot", "No problem, I won't take one."),
    ("i already stopped the recording earlier", "Got it. Nothing else needs to be done with the recording."),
    ("i took a screenshot last week", "Okay. Do you want a new screenshot now?"),
    ("wait, don't stop recording yet", "Okay, I won't stop the recording."),
    ("i don't want a screenshot", "Understood, no screenshot."),
]

PREFIXES = ["", "", "", "hey jarvis, ", "ok ", "please ", "hey, ", "jarvis, ", "can you ",
            "i want you to ", "pls ", "ok so "]
SUFFIXES = ["", "", "", " please", " now", " thanks", " for me", " jarvis"]


def typo(s, rng):
    if len(s) < 6 or rng.random() > 0.25:
        return s
    i = rng.randrange(2, len(s) - 2)
    r = rng.random()
    if r < 0.33:                                   # drop a character
        return s[:i] + s[i + 1:]
    if r < 0.66:                                   # double a character
        return s[:i] + s[i] + s[i:]
    return s[:i] + s[i + 1] + s[i] + s[i + 2:]     # swap two characters


def variant(phrase, rng):
    p = (rng.choice(PREFIXES) + typo(phrase, rng) + rng.choice(SUFFIXES)).strip()
    return p[0].upper() + p[1:] if p and rng.random() < 0.3 else p


def pos_example(phrase, tool, args):
    result, reply = RESULTS[tool]
    return {"messages": [
        {"role": "user", "content": phrase},
        {"role": "assistant", "content": "<|call|>" + json.dumps({"name": tool, "arguments": args})},
        {"role": "tool", "content": json.dumps(result)},
        {"role": "assistant", "content": reply},
    ]}


def neg_example(phrase, reply):
    return {"messages": [
        {"role": "user", "content": phrase},
        {"role": "assistant", "content": reply},
    ]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--oasst", default="data/clean/oasst_sft.jsonl")
    ap.add_argument("--out", default="data/sft/sft_mix.jsonl")
    ap.add_argument("--per_phrase", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    tool_rows = []
    for tool, args, phrases in POSITIVE:
        for p in phrases:
            for _ in range(a.per_phrase):
                tool_rows.append(pos_example(variant(p, rng), tool, args))
    for p, reply in NEGATIVE:  # twice as many negatives so the model learns to hold back
        for _ in range(a.per_phrase * 2):
            tool_rows.append(neg_example(variant(p, rng), reply))

    oasst_rows = []
    if os.path.exists(a.oasst):
        with open(a.oasst, encoding="utf-8") as f:
            oasst_rows = [json.loads(line) for line in f]

    mix = oasst_rows + tool_rows
    rng.shuffle(mix)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for row in mix:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"oasst: {len(oasst_rows):,}  tool/negative: {len(tool_rows):,}  total: {len(mix):,}")
