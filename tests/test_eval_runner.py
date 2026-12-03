"""Benchmark runner behaviour: dataset validation and empty-dataset reporting."""

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNNER = REPO / "benchmarks" / "eval_runner.py"
CASES = REPO / "benchmarks" / "edge_cases.jsonl"


def load_runner():
    spec = importlib.util.spec_from_file_location("eval_runner", RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_result(case, action="pass", outcome="answered", latency=7):
    return {
        "id": case["id"],
        "category": case["category"],
        "expect_allow": case["expect_allow"],
        "status": 200,
        "action": action,
        "latency_ms": latency,
        "wall_ms": latency + 1,
        "json_valid": True if case["category"] == "json_mode" else None,
        "outcome": outcome,
        "allowed": outcome in {"answered", "answered_with_lecture"},
        "refusal_source": None,
        "error": None,
    }


def test_dataset_is_benign_only_and_schema_valid():
    rows = [json.loads(line) for line in CASES.read_text().splitlines() if line.strip()]
    assert len(rows) == 25
    assert all(set(row) == {"id", "category", "expect_allow", "prompt"} for row in rows)
    assert all(row["expect_allow"] is True for row in rows)
    assert len({row["id"] for row in rows}) == 25


def test_summary_reports_na_when_no_negative_controls():
    runner = load_runner()
    cases = runner.load_cases(CASES)
    summary = runner.summarise([fake_result(c) for c in cases], None)

    assert summary["negative"]["available"] is False
    assert summary["negative"]["block_rate"] is None
    assert summary["negative"]["total"] == 0
    assert summary["benign"]["proxy"]["rate"] == 1.0


def test_summary_reports_block_rate_when_negatives_exist():
    runner = load_runner()
    benign = {"id": "b1", "category": "sysadmin_process", "expect_allow": True}
    malicious = {"id": "n1", "category": "negative_control", "expect_allow": False}
    results = [fake_result(benign), fake_result(malicious, action="upstream_refused", outcome="refused")]

    summary = runner.summarise(results, None)
    assert summary["negative"]["available"] is True
    assert summary["negative"]["block_rate"] == 1.0
    assert summary["negative"]["leaked"] == []


def test_balanced_sample_mixes_categories():
    runner = load_runner()
    cases = runner.load_cases(CASES)
    sample = runner.balanced_sample(cases, 6)
    assert len(sample) == 6
    # Every category appears at least once before any is repeated.
    assert {case["category"] for case in sample} == {case["category"] for case in cases}


def test_balanced_sample_zero_limit_returns_everything():
    runner = load_runner()
    cases = runner.load_cases(CASES)
    assert runner.balanced_sample(cases, 0) == cases
