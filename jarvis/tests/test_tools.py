"""Tests for the tool guard: authorised-network list, hostname checks, no shell, no hidden arguments.
Run with:  python -m tests.test_tools
"""
import ipaddress
import sys

from runtime import tools as T
from tests.test_core import PASSED, check


def raises(fn, contains, *args, **kw):
    try:
        fn(*args, **kw)
    except (ValueError, RuntimeError) as e:
        return contains in str(e), str(e)
    return False, "no error was raised"


def fake_runner(log, output="ok"):
    def run(cmd, timeout):
        log.append((cmd, timeout))
        return output
    return run


ALLOW = [ipaddress.ip_network("192.168.1.0/24"), ipaddress.ip_network("172.16.0.0/16")]


def test_authorised_network_list():
    ok, d = raises(T.check_scan_target, "authorised", "192.168.1.0/24", [])
    check("with an empty list, every scan is refused", ok, d)
    check("an address inside an authorised network is accepted",
          str(T.check_scan_target("192.168.1.10", ALLOW)) == "192.168.1.10/32")
    check("the authorised network itself is accepted",
          str(T.check_scan_target("192.168.1.0/24", ALLOW)) == "192.168.1.0/24")
    ok, d = raises(T.check_scan_target, "larger than /24", "172.16.4.0/22", ALLOW)
    check("ranges bigger than /24 are refused", ok, d)
    ok, d = raises(T.check_scan_target, "not in the authorised list", "10.0.0.5", ALLOW)
    check("a target outside the list is refused", ok, d)
    ok, d = raises(T.check_scan_target, "IPv4", "example.com; rm -rf /", ALLOW)
    check("shell text in a target is refused", ok, d)


def test_dig_is_checked_and_runs_without_shell():
    log = []
    ok, d = raises(T._dig, "not a valid hostname", "-oX", "A", runner=fake_runner(log))
    check("a name starting with a dash is refused", ok, d)
    ok, d = raises(T._dig, "record type", "example.com", "PTR", runner=fake_runner(log))
    check("record types outside the list are refused", ok, d)
    T._dig("example.com", "MX", runner=fake_runner(log))
    cmd, _ = log[-1]
    check("dig runs as an argument list with the hostname and type",
          isinstance(cmd, list) and cmd[0] == "dig" and cmd[-2:] == ["example.com", "MX"], str(cmd))


def test_nmap_never_gets_evasion_flags():
    log = []
    T._nmap_scan("192.168.1.0/24", "quick", ALLOW, runner=fake_runner(log))
    cmd, _ = log[-1]
    check("nmap runs as an argument list", isinstance(cmd, list) and cmd[0] == "nmap", str(cmd))
    check("the spoofing option -S is never used", "-S" not in cmd)
    evasion = {"-S", "-D", "-e", "-g", "--spoof-mac", "-f", "--badsum", "--ttl"}
    used = set(f for profile in T.NMAP_PROFILES.values() for f in profile)
    check("no preset profile contains an evasion option", not (used & evasion), str(used & evasion))
    ok, d = raises(T._nmap_scan, "profile must be one of", "192.168.1.0/24", "spoofed", ALLOW, runner=fake_runner(log))
    check("unknown profiles are refused", ok, d)


def test_model_cannot_widen_the_allowlist():
    result = T.dispatch({"name": "nmap_scan",
                         "arguments": {"target": "10.0.0.5", "profile": "quick", "allowlist": ["0.0.0.0/0"]}})
    check("an extra 'allowlist' argument from the model is refused",
          result["status"] == "error", str(result))
    result = T.dispatch({"name": "nmap_scan", "arguments": {"target": "192.168.1.0/24", "profile": "quick"}})
    check("with the shipped (empty) list, the scan is refused by the guard",
          result["status"] == "error" and "authorised" in result["reason"], str(result))


def test_output_is_capped_and_missing_tools_are_reported():
    text = "\n".join(str(i) for i in range(200))
    check("tool output is capped to a fixed number of lines",
          len(T._clip(text).splitlines()) == T.OUTPUT_LINES)
    ok, d = raises(T._run, "is not installed", ["definitely-not-a-real-tool-xyz"], 5)
    check("a missing tool is reported clearly", ok, d)


if __name__ == "__main__":
    failed = []
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            try:
                fn()
            except (Exception, SystemExit) as e:
                failed.append(f"{name}: {e}")
                print(f"  FAIL {e}")
    print(f"\n{len(failed)} tool test(s) failed")
    if failed:
        print("\n".join(failed))
        sys.exit(1)
