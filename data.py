"""Dataset handling for the fine-tune lab.

The task: support ticket triage. Given a customer message, output
strict JSON with category, priority and a one-line summary. Small
base models are bad at strict JSON and worse at consistent labels,
which makes the before/after difference easy to measure honestly.

Data is JSONL, one {"instruction": ..., "output": {...}} per line.
Validation is strict on purpose: a fine-tune is only as good as
the labels, and silent bad rows teach silent bad behaviour.
"""

import hashlib
import json
import random

CATEGORIES = ("billing", "technical", "account", "other")
PRIORITIES = ("low", "normal", "high", "urgent")
SYSTEM = ("You triage support tickets. Reply with JSON only: "
          '{"category": "billing|technical|account|other", '
          '"priority": "low|normal|high|urgent", '
          '"summary": "one short sentence"}')


def validate_row(row, line_number=0):
    problems = []
    if not isinstance(row.get("instruction"), str) \
            or not row["instruction"].strip():
        problems.append("missing instruction")
    output = row.get("output")
    if not isinstance(output, dict):
        problems.append("output is not an object")
        return problems
    if output.get("category") not in CATEGORIES:
        problems.append("bad category %r" % output.get("category"))
    if output.get("priority") not in PRIORITIES:
        problems.append("bad priority %r" % output.get("priority"))
    if not isinstance(output.get("summary"), str) \
            or not output["summary"].strip():
        problems.append("missing summary")
    if set(output) != {"category", "priority", "summary"}:
        problems.append("output keys must be exactly "
                        "category, priority, summary")
    return ["line %d: %s" % (line_number, p) for p in problems]


def load_dataset(path):
    rows, problems = [], []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                problems.append("line %d: invalid JSON (%s)"
                                % (i, exc.msg))
                continue
            problems.extend(validate_row(row, i))
            rows.append(row)
    if problems:
        raise ValueError("dataset problems:\n" + "\n".join(problems))
    return rows


def split(rows, eval_fraction=0.15, seed=42):
    """Deterministic split. Same seed, same split, every machine."""
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    cut = max(1, int(len(shuffled) * eval_fraction))
    return shuffled[cut:], shuffled[:cut]


def format_chat(row):
    """Chat-format messages, the shape TRL's SFTTrainer expects."""
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": row["instruction"]},
        {"role": "assistant",
         "content": json.dumps(row["output"], separators=(",", ":"))},
    ]}


def fingerprint(rows):
    digest = hashlib.sha256()
    for row in rows:
        digest.update(json.dumps(row, sort_keys=True).encode())
    return digest.hexdigest()[:12]


def stats(rows):
    from collections import Counter
    return {
        "rows": len(rows),
        "categories": dict(Counter(r["output"]["category"]
                                   for r in rows)),
        "priorities": dict(Counter(r["output"]["priority"]
                                   for r in rows)),
        "fingerprint": fingerprint(rows),
    }
