"""A few sample code answers. Each is a (prompt, answer) pair. Code is checked with ast.parse in tests."""

CODE_EXAMPLES = [
    ("write python code to look up MX records with dig",
     "Here is a small function. The arguments go in a list, so no shell is involved.\n\n"
     "```python\nimport subprocess\n\n\ndef mx_lookup(name: str) -> str:\n"
     "    result = subprocess.run(\n        [\"dig\", \"+short\", name, \"MX\"],\n"
     "        capture_output=True, text=True, timeout=10, check=False,\n    )\n"
     "    return result.stdout.strip()\n```"),
    ("python function that runs a quick nmap scan on a network I am allowed to scan",
     "This checks the range before it runs anything, and it uses fixed options.\n\n"
     "```python\nimport ipaddress\nimport subprocess\n\n\n"
     "def quick_scan(target: str, allowed_networks: list[str]) -> str:\n"
     "    net = ipaddress.ip_network(target, strict=False)\n"
     "    if net.num_addresses > 256:\n"
     "        raise ValueError(\"only ranges up to /24 are allowed\")\n"
     "    if not any(net.subnet_of(ipaddress.ip_network(a)) for a in allowed_networks):\n"
     "        raise PermissionError(f\"{target} is not on the authorised list\")\n"
     "    result = subprocess.run([\"nmap\", \"-F\", \"-Pn\", str(net)],\n"
     "                            capture_output=True, text=True, timeout=600)\n"
     "    return result.stdout\n```"),
    ("how do I pass user input to a shell command safely in python",
     "Pass a list of arguments and leave shell=False, which is the default. Never build a command string "
     "from user input.\n\n"
     "```python\nimport subprocess\n\n\ndef ping_once(host: str) -> str:\n"
     "    result = subprocess.run([\"ping\", \"-c\", \"1\", host],\n"
     "                            capture_output=True, text=True, timeout=10)\n"
     "    return result.stdout\n```"),
]
