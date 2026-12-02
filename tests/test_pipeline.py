import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from supportai import llm, ner
from supportai.app import app
from supportai.pipeline import SupportPipeline

LINES = (Path(__file__).parents[1] / "eval" / "cases.jsonl").read_text(encoding="utf-8").splitlines()
CASES = [json.loads(x) for x in LINES]


@pytest.fixture(scope="module")
def pipeline():
    return SupportPipeline(generate=lambda q, c: None)


@pytest.mark.parametrize("case", CASES, ids=[f"{c['category']}-{i}" for i, c in enumerate(CASES)])
def test_routing(pipeline, case):
    assert pipeline.handle(case["query"])["action"] == case["expect"]


def test_entities_and_redaction(pipeline):
    out = pipeline.handle("Where is my order ORD-48213? Email me at riya@example.com")
    assert {"ORDER_ID", "EMAIL"} <= {e["label"] for e in out["entities"]}
    assert "riya@example.com" not in json.dumps(out)


def test_card_number_redacted():
    text = "my card 4111 1111 1111 1111 failed"
    assert "4111" not in ner.redact(text, ner.extract(text))


def test_invented_numbers_are_rejected():
    out = SupportPipeline(generate=lambda q, c: "Refunds take 99 days [1]").handle("How long do refunds take?")
    assert out["generator"] == "extractive" and "99" not in out["answer"]


def test_model_can_abstain():
    out = SupportPipeline(generate=lambda q, c: "INSUFFICIENT").handle("How long do refunds take?")
    assert out["action"] == "escalate"


def test_api(monkeypatch):
    monkeypatch.setattr(llm, "MODEL", "off")
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.post("/api/triage", json={"query": "help"}).json()["action"] == "clarify"
        assert client.get("/").status_code == 200
