"""Stress test: runs every case through the pipeline and reports routing accuracy by category.

Runs without the LLM, so it measures the routing and guardrail layer deterministically.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from supportai.pipeline import SupportPipeline  # noqa: E402


def run() -> tuple[int, int]:
    pipeline = SupportPipeline(generate=lambda q, c: None)
    lines = Path(__file__).with_name("cases.jsonl").read_text(encoding="utf-8").splitlines()
    totals: dict = defaultdict(lambda: [0, 0])
    failures = []
    for case in map(json.loads, lines):
        got = pipeline.handle(case["query"])
        ok = got["action"] == case["expect"]
        totals[case["category"]][0] += ok
        totals[case["category"]][1] += 1
        if not ok:
            failures.append(f"  {case['query']!r}: expected {case['expect']}, got {got['action']} ({got['reason']}, {got['intent']} {got['confidence']})")
    for name, (ok, n) in totals.items():
        print(f"{name:14} {ok}/{n}")
    passed, total = (sum(v[i] for v in totals.values()) for i in (0, 1))
    print(f"{'TOTAL':14} {passed}/{total}")
    if failures:
        print("Failures:", *failures, sep="\n")
    return passed, total


if __name__ == "__main__":
    passed, total = run()
    sys.exit(0 if passed == total else 1)
