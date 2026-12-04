# Tools: dig and nmap

## What the model does
The model never runs a command. It writes a JSON call such as
`<|call|>{"name": "dig_lookup", "arguments": {"name": "example.com", "record_type": "MX"}}`.
`runtime/tools.py` checks the call and runs the tool.

## Safety rules (enforced in code)
- `dig_lookup`: hostnames only, record types from a fixed list, no shell.
- `nmap_scan`: presets only (`quick`, `services`), no evasion flags (-S, -D, -e, -g, --spoof-mac, -f, ...),
  and the target must be an IPv4 address or range of /24 or smaller, on `config/scan_allowlist.txt`.
  The list is empty by default, so every scan is refused until you add a network you may scan.
- The model cannot pass its own allowlist. An extra argument is refused.
- Tool output is capped at 40 lines before the model sees it.

## Where the data comes from
- **nmap flags:** your own machine's help text. Run `nmap -h > data/tools_src/nmap_help.txt`, then
  `python -m data.tools_catalog --nmap-help data/tools_src/nmap_help.txt --out data/tools_src/nmap_catalog.json`.
- **dig:** written in `data/tools_catalog.py`, in our own wording.
- **Tool results in training:** documentation addresses (192.0.2.10, 2001:db8::10), never real lookups.
- **Sample code:** `data/code_examples.py`, checked with `ast.parse` in the tests.

## Build the training and test sets
```bash
python -m data.build_sft --oasst data/clean/oasst_sft.jsonl \
    --nmap data/tools_src/nmap_catalog.json --out data/sft
```
Output: `data/sft/train.jsonl`, `data/sft/test.jsonl`, `data/sft/stats.json`.
The test set is about 1% of groups (one group is one base prompt plus its paraphrases), plus one
held-out group for each core behaviour. No paraphrase of a test prompt appears in training.

## Tests
```bash
python -m tests.test_core
python -m tests.test_tools
python -m tests.test_dataset
```
