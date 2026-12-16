"""Tests for the parts that run without a GPU: data and scoring."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import load_dataset, split, format_chat, validate_row
from evaluate import parse_prediction, score
from make_dataset import generate

EXAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "examples", "tickets.jsonl")


def test_generated_dataset_is_valid():
    rows = generate(50)
    for row in rows:
        assert validate_row(row) == []


def test_example_dataset_loads():
    rows = load_dataset(EXAMPLES)
    assert len(rows) == 400


def test_split_is_deterministic_and_disjoint():
    rows = load_dataset(EXAMPLES)
    train_a, eval_a = split(rows)
    train_b, eval_b = split(rows)
    assert eval_a == eval_b and train_a == train_b
    assert not {r["instruction"] for r in train_a} & \
        {r["instruction"] for r in eval_a}
    assert len(eval_a) == 60


def test_format_chat_shape():
    row = generate(1)[0]
    messages = format_chat(row)["messages"]
    assert [m["role"] for m in messages] == \
        ["system", "user", "assistant"]
    assert json.loads(messages[2]["content"]) == row["output"]


def test_parse_prediction_strictness():
    good = '{"category":"billing","priority":"low","summary":"x"}'
    assert parse_prediction(good)["category"] == "billing"
    assert parse_prediction("Here you go: " + good) is not None
    assert parse_prediction("I think this is billing") is None
    assert parse_prediction(
        '{"category":"billing","priority":"low"}') is None
    assert parse_prediction(
        '{"category":"sales","priority":"low","summary":"x"}') is None


def test_score_counts():
    gold = [
        {"instruction": "a", "output": {"category": "billing",
                                        "priority": "low",
                                        "summary": "s"}},
        {"instruction": "b", "output": {"category": "technical",
                                        "priority": "urgent",
                                        "summary": "s"}},
    ]
    predictions = {
        "a": '{"category":"billing","priority":"low","summary":"x"}',
        "b": "not json at all",
    }
    result = score(gold, predictions)
    assert result["valid_json_pct"] == 50.0
    assert result["category_pct"] == 50.0
    assert result["exact_pct"] == 50.0


def test_bad_dataset_rejected(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(
        {"instruction": "hi",
         "output": {"category": "sales", "priority": "low",
                    "summary": "x"}}) + "\n")
    try:
        load_dataset(str(path))
        raise AssertionError("should have raised")
    except ValueError as exc:
        assert "bad category" in str(exc)
