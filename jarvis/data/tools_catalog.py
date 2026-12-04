"""Tool catalogue for explanation training data.

nmap: built from YOUR machine's own help output, so it matches the nmap you have installed.
    nmap -h > data/tools_src/nmap_help.txt
    python -m data.tools_catalog --nmap-help data/tools_src/nmap_help.txt --out data/tools_src/nmap_catalog.json

dig: written here, in our own wording. Nothing is copied from the nmap or dig manuals.
Some help lines combine several flags in a form this parser skips. Add those by hand if needed.
"""
import argparse
import json
import re

# Options that hide or fake where packets come from. Alfred explains these but never runs them.
EVASION_FLAGS = {"-S", "-D", "-e", "-g", "--source-port", "--spoof-mac", "-f", "--mtu", "--badsum",
                 "--ttl", "--ip-options", "--data-length", "--proxies", "-b"}

SPECIAL_EXPLANATIONS = {
    "-S": ("-S sets the source address that nmap puts on its packets. The packets claim to come from another "
           "address, so the replies go to that address and you usually get no results. This is an evasion option. "
           "I explain it, but I won't run a spoofed scan."),
}

LINE = re.compile(r"^\s*(-\S*?)(?:\s+<[^>]*>)?\s*:\s*(.+?)\s*$")

DIG_EXPLAIN = {
    "what is an MX record": "An MX record names the mail servers that accept email for a domain, with a priority number. Lower numbers are tried first.",
    "what is an A record": "An A record maps a hostname to an IPv4 address.",
    "what is a CNAME record": "A CNAME record makes one hostname an alias of another hostname.",
    "what does dig +short do": "dig +short prints only the answer values, without the extra header text, so the output is easy to read.",
}


def parse_nmap_help(text):
    """Map each flag to its short description, from nmap's help text."""
    catalog = {}
    for line in text.splitlines():
        m = LINE.match(line)
        if not m:
            continue
        group, desc = m.group(1), m.group(2)
        for part in re.split(r"[/;,]", group):
            part = re.sub(r"<[^>]*>", "", part).strip()
            if not part:
                continue
            flag = part if part.startswith("-") else "-" + part
            if re.match(r"^-{1,2}[A-Za-z0-9]", flag) and flag not in catalog:
                catalog[flag] = desc.rstrip(".")
    return catalog


def explain_flag(flag, catalog):
    if flag in SPECIAL_EXPLANATIONS:
        return SPECIAL_EXPLANATIONS[flag]
    text = f"In nmap, {flag} means: {catalog[flag]}."
    if flag in EVASION_FLAGS:
        text += (" This is an evasion option. I can explain it, but I won't run it, because it hides or fakes "
                 "where packets come from.")
    return text


def load_nmap_catalog(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nmap-help", required=True, help="text saved from `nmap -h`")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.nmap_help, encoding="utf-8") as f:
        catalog = parse_nmap_help(f.read())
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2, sort_keys=True)
    print(f"{len(catalog)} nmap flags written to {a.out}")
