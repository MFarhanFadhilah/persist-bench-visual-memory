"""Copy the uid lists from data/cases/experiment_uids.yaml into the experiment configs.

    python scripts/fill_configs.py            # show what would change
    python scripts/fill_configs.py --write

Replaces `uids:` under `cases:` (a one-line `[...]` or an existing list) in each config with the list,
each uid annotated with subset and pool, keeping the rest of the file as is.
Rerun after `python -m vmem.data.splits` (e.g. with smaller n after a budget cut).
E3 is filled only once difficulty matching has added an `e3` list.
"""
import argparse
import re
from pathlib import Path

import pandas as pd
import yaml

TARGETS = {"e0_baseline.yaml": "e0", "e0s_seed_noise.yaml": "e0s", "e1_ablation.yaml": "e1",
           "e2_windows.yaml": "e2", "e3_attention.yaml": "e3"}


def find_uids_block(lines):
    """(start, end) line span of `uids:` inside the top-level `cases:` block: either a
    one-line `uids: [...]` or a `uids:` line followed by `- item` lines. None if absent."""
    in_cases = False
    for i, line in enumerate(lines):
        if re.match(r"^cases:\s*(#.*)?$", line):
            in_cases = True
            continue
        if in_cases and line.strip() and not line.startswith((" ", "\t")):
            return None
        if in_cases and re.match(r"^\s+uids:\s*\[.*\]\s*(#.*)?$", line):
            return i, i + 1
        if in_cases and re.match(r"^\s+uids:\s*(#.*)?$", line):
            j = i + 1
            while j < len(lines) and re.match(r"^\s+-\s", lines[j]):
                j += 1
            return i, j
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    lists = yaml.safe_load(Path("data/cases/experiment_uids.yaml").read_text())
    man = pd.read_csv("data/cases/selection_manifest.csv").set_index("uid")
    for fname, key in TARGETS.items():
        path = Path("configs") / fname
        if key not in lists:
            print(f"skip {fname}: no '{key}' list yet")
            continue
        lines = path.read_text().splitlines(keepends=True)
        span = find_uids_block(lines)
        if span is None:
            raise SystemExit(f"{fname}: no `uids:` under `cases:`; edit by hand")
        at, end = span
        ind = re.match(r"\s*", lines[at]).group(0)
        block = [f"{ind}uids:   # from data/cases/experiment_uids.yaml, seed {lists['seed']}\n"]
        for u in lists[key]:
            block.append(f"{ind}  - {u}   # {man.at[u, 'subset']} {man.at[u, 'pool']}\n")
        new = lines[:at] + block + lines[end:]
        yaml.safe_load("".join(new))  # never write a broken file
        changed = new != lines
        print(f"{fname}: {len(lists[key])} uids" + ("" if changed else " (unchanged)"))
        if a.write:
            path.write_text("".join(new))


if __name__ == "__main__":
    main()
