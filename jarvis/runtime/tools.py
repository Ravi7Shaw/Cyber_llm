"""Tools the model can call. The model only writes a JSON call. This file checks every call
before anything runs, and no command is ever run through a shell.

Recording tools are still fake (they only print). dig_lookup and nmap_scan run the real tools,
but only with preset options, only for hostnames or allowed networks, and never with -S or other
evasion options.
"""
import ipaddress
import json
import os
import re
import subprocess
import tempfile
import time

CALL_PREFIX = "<|call|>"
HERE = os.path.dirname(os.path.abspath(__file__))
ALLOWLIST_PATH = os.path.join(HERE, "..", "config", "scan_allowlist.txt")

DIG_TYPES = ("A", "AAAA", "MX", "NS", "TXT", "CNAME")
NMAP_PROFILES = {"quick": ["-F", "-Pn"], "services": ["-sV", "--top-ports", "100", "-Pn"]}
MAX_SCAN_PREFIX = 24          # the largest range scanned at once is a /24
OUTPUT_LINES = 40             # tool output is shortened before the model sees it
HOSTNAME_RE = re.compile(r"^(?=.{1,253}$)(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,63}$")

_state = {"recording": False}


# ---------- recording tools (fake) ----------

def take_screenshot(target="full_screen"):
    if target not in ("full_screen", "active_window"):
        return {"status": "error", "reason": f"bad target {target!r}"}
    path = os.path.join(tempfile.gettempdir(), f"shot_{int(time.time())}.png")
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


# ---------- network guard ----------

def load_allowlist(path=ALLOWLIST_PATH):
    """Networks the user has said they are authorised to scan. Empty means nothing may be scanned."""
    nets = []
    if not os.path.exists(path):
        return nets
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                nets.append(ipaddress.ip_network(line, strict=False))
    return nets


def check_scan_target(target, allowlist):
    """Return the network to scan, or raise ValueError saying why it is refused."""
    try:
        net = ipaddress.ip_network(str(target), strict=False)
    except ValueError:
        raise ValueError("target must be an IPv4 address or a CIDR range, such as 192.168.1.10 or 192.168.1.0/24")
    if net.version != 4:
        raise ValueError("only IPv4 targets are supported")
    if net.num_addresses > 2 ** (32 - MAX_SCAN_PREFIX):
        raise ValueError(f"ranges larger than /{MAX_SCAN_PREFIX} are not allowed")
    if not allowlist:
        raise ValueError("no scan targets are authorised yet (config/scan_allowlist.txt is empty)")
    if not any(net.subnet_of(a) for a in allowlist):
        raise ValueError(f"{target} is not in the authorised list")
    return net


def _clip(text):
    lines = [l for l in text.splitlines() if l.strip()]
    return "\n".join(lines[:OUTPUT_LINES])


def _run(cmd, timeout):
    """Run a command as a list of arguments. No shell, a timeout, and capped output."""
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except FileNotFoundError:
        raise RuntimeError(f"{cmd[0]} is not installed on this machine")
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{cmd[0]} took longer than {timeout} seconds and was stopped")
    return _clip(proc.stdout + proc.stderr)


# ---------- dig and nmap ----------

def _dig(name, record_type, runner=None):
    name = str(name).strip().rstrip(".")
    if not HOSTNAME_RE.match(name):
        raise ValueError("that is not a valid hostname")
    record_type = str(record_type).upper()
    if record_type not in DIG_TYPES:
        raise ValueError(f"record type must be one of {', '.join(DIG_TYPES)}")
    out = (runner or _run)(["dig", "+short", "+time=3", "+tries=1", name, record_type], 10)
    return {"status": "ok", "name": name, "type": record_type, "output": out}


def dig_lookup(name, record_type="A"):
    return _dig(name, record_type)


def _nmap_scan(target, profile, allowlist, runner=None):
    profile = str(profile)
    if profile not in NMAP_PROFILES:
        raise ValueError(f"profile must be one of {', '.join(NMAP_PROFILES)}")
    net = check_scan_target(target, allowlist)
    cmd = ["nmap", *NMAP_PROFILES[profile], str(net)]   # fixed options only; no -S or other evasion flags
    out = (runner or _run)(cmd, 600)
    return {"status": "ok", "target": str(net), "profile": profile, "output": out}


def nmap_scan(target, profile="quick"):
    # The allowlist is read here, never from the model's arguments, so the model cannot widen it.
    return _nmap_scan(target, profile, load_allowlist())


TOOLS = {
    "take_screenshot": take_screenshot,
    "start_recording": start_recording,
    "stop_recording": stop_recording,
    "dig_lookup": dig_lookup,
    "nmap_scan": nmap_scan,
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
        return TOOLS[name](**args)   # extra arguments (for example "allowlist") raise TypeError and are refused
    except (TypeError, ValueError, RuntimeError) as e:
        return {"status": "error", "reason": str(e)}
