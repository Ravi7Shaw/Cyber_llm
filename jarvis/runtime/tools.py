"""Tool implementations. THESE ARE FAKE: they only print.
Replace the bodies with real screen-capture and recording code later.
The dispatcher validates every call the model makes, so bad output cannot run arbitrary code.
"""
import json
import os
import time

CALL_PREFIX = "<|call|>"
_state = {"recording": False}


def take_screenshot(target="full_screen"):
    if target not in ("full_screen", "active_window"):
        return {"status": "error", "reason": f"bad target {target!r}"}
    os.makedirs("/tmp/jarvis", exist_ok=True)
    path = f"/tmp/jarvis/shot_{int(time.time())}.png"
    print(f"[FAKE] take_screenshot(target={target!r}) -> {path}")
    return {"status": "ok", "path": path}


def start_recording():
    if _state["recording"]:
        return {"status": "error", "reason": "already recording"}
    _state["recording"] = True
    print("[FAKE] start_recording()")
    return {"status": "ok"}


def stop_recording():
    if not _state["recording"]:
        return {"status": "error", "reason": "not recording"}
    _state["recording"] = False
    print("[FAKE] stop_recording()")
    return {"status": "ok"}


TOOLS = {
    "take_screenshot": take_screenshot,
    "start_recording": start_recording,
    "stop_recording": stop_recording,
}


def parse_call(text):
    """None means a plain answer. A dict is a parsed call, or {'error': ...} if the call is malformed."""
    if not text.startswith(CALL_PREFIX):
        return None
    try:
        call = json.loads(text[len(CALL_PREFIX):].strip())
    except json.JSONDecodeError:
        return {"error": "malformed_json"}
    return call if isinstance(call, dict) else {"error": "not_an_object"}


def dispatch(call):
    if call is None:
        return None
    if "error" in call:
        return {"status": "error", "reason": call["error"]}
    name, args = call.get("name"), call.get("arguments", {})
    if name not in TOOLS or not isinstance(args, dict):
        return {"status": "error", "reason": f"unknown tool or bad arguments: {name}"}
    try:
        return TOOLS[name](**args)
    except TypeError as e:
        return {"status": "error", "reason": str(e)}
