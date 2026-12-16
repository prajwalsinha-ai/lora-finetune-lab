"""Score model predictions against the eval split.

A fine-tune claim needs a number, and the number needs to be
computed the same way for the base model and the tuned one.
Predictions are JSONL: {"instruction": ..., "prediction": "raw
model text"}. Scoring checks three things: is it valid JSON with
exactly the right keys, is the category right, is the priority
right. Summary quality is left to a human read, on purpose.

  python evaluate.py --gold examples/tickets.jsonl --pred base.jsonl
  python evaluate.py --gold examples/tickets.jsonl \
      --pred base.jsonl --pred tuned.jsonl
"""

import argparse
import json

from data import load_dataset, split, CATEGORIES, PRIORITIES


def parse_prediction(text):
    """Extract the JSON object from raw model output, or None."""
    if not isinstance(text, str):
        return None
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    if set(parsed) != {"category", "priority", "summary"}:
        return None
    if parsed.get("category") not in CATEGORIES:
        return None
    if parsed.get("priority") not in PRIORITIES:
        return None
    return parsed


def score(gold_rows, predictions):
    """predictions: dict instruction -> raw text."""
    total = len(gold_rows)
    valid = category = priority = exact = 0
    for row in gold_rows:
        parsed = parse_prediction(predictions.get(row["instruction"],
                                                  ""))
        if parsed is None:
            continue
        valid += 1
        if parsed["category"] == row["output"]["category"]:
            category += 1
        if parsed["priority"] == row["output"]["priority"]:
            priority += 1
        if parsed["category"] == row["output"]["category"] \
                and parsed["priority"] == row["output"]["priority"]:
            exact += 1
    pct = lambda n: round(100.0 * n / total, 1) if total else 0.0
    return {"total": total, "valid_json_pct": pct(valid),
            "category_pct": pct(category),
            "priority_pct": pct(priority), "exact_pct": pct(exact)}


def load_predictions(path):
    predictions = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                predictions[row["instruction"]] = row["prediction"]
    return predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", required=True)
    parser.add_argument("--pred", action="append", required=True)
    parser.add_argument("--eval-fraction", type=float, default=0.15)
    args = parser.parse_args()
    _, eval_rows = split(load_dataset(args.gold), args.eval_fraction)
    print("eval rows: %d" % len(eval_rows))
    for path in args.pred:
        result = score(eval_rows, load_predictions(path))
        print("%s: valid JSON %.1f%%, category %.1f%%, "
              "priority %.1f%%, exact %.1f%%"
              % (path, result["valid_json_pct"],
                 result["category_pct"], result["priority_pct"],
                 result["exact_pct"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
