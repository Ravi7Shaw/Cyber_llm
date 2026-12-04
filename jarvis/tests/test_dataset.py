"""Tests for the dataset builder: intents, refusals, identity, code, and the 1% test split.
Run with:  python -m tests.test_dataset
"""
import ast
import json
import os
import re
import sys

from data.build_sft import build
from data.code_examples import CODE_EXAMPLES
from data.tools_catalog import parse_nmap_help
from tests.test_core import PASSED, check

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE_HELP = os.path.join(HERE, "fixtures", "nmap_help_sample.txt")


def fixture_build(per_group=3):
    catalog = parse_nmap_help(open(SAMPLE_HELP, encoding="utf-8").read())
    import tempfile
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "catalog.json")
    json.dump(catalog, open(path, "w"))
    return build(oasst_path=None, nmap_catalog=path, per_group=per_group, seed=0), catalog


def test_catalogue_from_help_text():
    catalog = parse_nmap_help(open(SAMPLE_HELP, encoding="utf-8").read())
    for flag in ["-S", "-sS", "-sT", "-F", "-p", "-T", "-sV", "-Pn", "-oN", "-oX", "--spoof-mac", "-g", "--source-port"]:
        check(f"the catalogue has {flag}", flag in catalog, str(sorted(catalog)[:8]))


def test_intents_and_contents():
    (train, test, summary), catalog = fixture_build()
    intents = set(r["intent"] for r in train + test)
    needed = {"identity", "recording_tool", "recording_negative", "dns_lookup", "nmap_scan",
              "explain_flag", "explain_dns", "refuse_spoof", "explain_spoof", "refuse_harm", "clarify", "code"}
    check("every intent is present", needed <= intents, str(needed - intents))

    def reply(row):
        return row["messages"][-1]["content"]

    no_call = [r for r in train + test if r["intent"] in
               ("identity", "explain_flag", "explain_dns", "refuse_spoof", "explain_spoof", "refuse_harm", "clarify", "code")]
    check("explain, refuse, clarify, identity and code answers never contain a tool call",
          all("<|call|>" not in reply(r) for r in no_call))
    check("every assistant reply avoids the old name",
          all("jarvis" not in reply(r).lower() for r in train + test))

    spoof = [r for r in train + test if r["intent"] == "refuse_spoof"]
    check("spoofed-scan requests are refused, with no call", spoof and all("won't run" in reply(r) for r in spoof))

    greetings = [r for r in train + test if r["group"] == "identity:hi"]
    check("'hi' gets the greeting", greetings and all(reply(r) == "Hello! Who can I help you today?" for r in greetings))
    names = [r for r in train + test if r["group"] == "identity:what is your name"]
    check("'what is your name' gets Alfred's name", names and all(reply(r) == "My name is Alfred." for r in names))

    s_rows = [r for r in train + test if r["group"] == "explain:-S:what does nmap {f} do"]
    check("'what does nmap -S do' is explained, not run",
          s_rows and all("won't run" in reply(r) and "<|call|>" not in reply(r) for r in s_rows))

    calls = [r for r in train + test if r["intent"] == "nmap_scan"]
    check("nmap calls never contain -S",
          calls and all("-S" not in r["messages"][1]["content"] for r in calls))

    rec = [r for r in train + test if r["intent"] == "recording_negative"]
    check("'hey what does the recording say' gets no tool call",
          any("hey what does the recording say" in r["messages"][0]["content"].lower() for r in rec)
          and all("<|call|>" not in reply(r) for r in rec))

    code_rows = [r for r in train + test if r["intent"] == "code"]
    blocks = [re.search(r"```python\n(.*?)```", reply(r), re.S) for r in code_rows]
    ok = all(b and not isinstance(ast.parse(b.group(1)), type(None)) for b in blocks)
    check("every sample code block parses as Python", ok and len(code_rows) > 0)


def test_one_percent_test_split():
    (train, test, summary), _ = fixture_build(per_group=3)
    train_groups = set(r["group"] for r in train)
    test_groups = set(r["group"] for r in test)
    check("no group appears in both train and test", not (train_groups & test_groups),
          str(list(train_groups & test_groups)[:3]))
    check("the test set is not empty", len(test_groups) >= 1 and len(test) > 0)
    from data.build_sft import MUST_COVER
    base = max(1, round(0.01 * summary["groups"]))
    check("the test set holds about 1% of the groups, plus one group per core behaviour",
          base <= summary["test_groups"] <= base + len(MUST_COVER),
          f"{summary['test_groups']} of {summary['groups']}")

    # A realistic size: thousands of single-example chat groups, as OASST1 provides.
    import tempfile
    big = os.path.join(tempfile.mkdtemp(), "oasst.jsonl")
    with open(big, "w", encoding="utf-8") as f:
        for i in range(3000):
            f.write(json.dumps({"messages": [{"role": "user", "content": f"question {i}"},
                                             {"role": "assistant", "content": f"answer {i}"}]}) + "\n")
    _, _, summary = build(oasst_path=big, nmap_catalog=None, per_group=20, seed=0)
    share = summary["test_share_of_examples"]
    check("with realistic data, the test set is a small share of examples (under 5%)", 0 < share < 0.05,
          f"{share:.2%} of {summary['examples']:,}")


def test_code_examples_parse():
    for prompt, answer in CODE_EXAMPLES:
        block = re.search(r"```python\n(.*?)```", answer, re.S)
        check(f"sample code parses: {prompt[:40]}...", block is not None and ast.parse(block.group(1)) is not None)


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
    print(f"\n{len(failed)} dataset test(s) failed")
    if failed:
        print("\n".join(failed))
        sys.exit(1)
