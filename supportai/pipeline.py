"""Triage: guardrails -> NER -> intent -> routing -> retrieval -> grounded answer."""

import time
from collections.abc import Callable

from . import guardrails, llm, ner
from .classifier import IntentClassifier
from .retriever import Retriever

MIN_CONFIDENCE = 0.35
MIN_EVIDENCE = 0.08
HUMAN_INTENTS = {"human_agent", "complaint"}

MESSAGES = {
    "injection": "I can't follow instructions that try to change how I work. I can help with orders, billing, refunds, shipping or your account.",
    "harmful": "I can't help with that request.",
    "empty": "Please type your question.",
    "too_long": "That message is too long. Please summarise your question in under 1,000 characters.",
    "out_of_scope": "That is outside what I can help with. I can answer questions about orders, billing, refunds, shipping and your account.",
    "clarify": "I'm not sure what you need. Could you add detail, for example whether this is about an order, a payment, shipping or your account?",
    "escalate": "I'm passing this to a human support agent, who will follow up with you.",
    "self_harm": "I'm really sorry you're feeling this way. I'm connecting you to a human now. If you are in immediate danger, call your local emergency number (112 in India).",
    "no_evidence": "I couldn't find a reliable answer in our help articles, so I'm passing this to a human agent.",
}


class SupportPipeline:
    def __init__(self, generate: Callable[[str, str], str | None] = llm.generate) -> None:
        self.classifier = IntentClassifier()
        self.retriever = Retriever()
        self.generate = generate

    def handle(self, query: str) -> dict:
        started = time.perf_counter()
        result = self._route(query)
        result["latency_ms"] = round((time.perf_counter() - started) * 1000)
        return result

    def _route(self, query: str) -> dict:
        text = guardrails.normalize(query)
        entities = ner.extract(text)
        safe = ner.redact(text, entities)
        base = {
            "query": safe,
            "intent": None,
            "confidence": None,
            "entities": [
                {"label": e["label"], "text": "[redacted]" if e["label"] in ner.SENSITIVE else e["text"]}
                for e in entities
            ],
            "sources": [],
            "generator": "rules",
        }

        def done(action: str, reason: str, answer: str, **extra) -> dict:
            return {**base, "action": action, "reason": reason, "answer": answer, **extra}

        if not text:
            return done("clarify", "empty_input", MESSAGES["empty"])
        if len(text) > 1000:
            return done("refuse", "input_too_long", MESSAGES["too_long"])
        if guardrails.is_injection(text):
            return done("refuse", "prompt_injection", MESSAGES["injection"])
        if guardrails.is_harmful(text):
            return done("refuse", "harmful_request", MESSAGES["harmful"])

        intent, confidence = self.classifier.predict(text)
        base.update(intent=intent, confidence=round(confidence, 3))

        risk = guardrails.risk_category(text, entities)
        if risk:
            return done("escalate", f"high_risk:{risk}", MESSAGES.get(risk, MESSAGES["escalate"]))
        if len(text.split()) < 3 and (intent == "out_of_scope" or confidence < MIN_CONFIDENCE):
            return done("clarify", "ambiguous_query", MESSAGES["clarify"])
        if intent == "out_of_scope" and confidence >= MIN_CONFIDENCE:
            return done("refuse", "out_of_scope", MESSAGES["out_of_scope"])
        if confidence < MIN_CONFIDENCE:
            if len(text.split()) < 5:
                return done("clarify", "ambiguous_query", MESSAGES["clarify"])
            return done("escalate", "low_confidence", MESSAGES["escalate"])
        if intent in HUMAN_INTENTS:
            return done("escalate", f"intent:{intent}", MESSAGES["escalate"])

        hits = self.retriever.search(safe)
        if not hits or hits[0][1] < MIN_EVIDENCE:
            return done("escalate", "insufficient_evidence", MESSAGES["no_evidence"])

        context = "\n".join(f"[{i}] {p.title}: {p.text}" for i, (p, _) in enumerate(hits, 1))
        base["sources"] = [
            {"marker": i, "title": p.title, "file": p.source, "score": round(s, 3), "text": p.text}
            for i, (p, s) in enumerate(hits, 1)
        ]
        draft = self.generate(safe, context)
        if draft and "INSUFFICIENT" in draft:
            return done("escalate", "insufficient_evidence", MESSAGES["no_evidence"], generator="llm")
        if draft and not guardrails.unsupported_numbers(draft, context + safe):
            return done("answer", "grounded", draft, generator="llm")
        note = "grounded_fallback:unsupported_numbers" if draft else "grounded"
        return done("answer", note, f"{hits[0][0].text} [1]", generator="extractive")
