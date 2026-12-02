"""Rule-based named entity recognition for support queries, with redaction of sensitive values."""

import re

PATTERNS = {
    "ORDER_ID": r"\b(?:ORD|ORDER)[-#]?\d{4,10}\b",
    "EMAIL": r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b",
    "CARD_NUMBER": r"\b(?:\d[ -]?){13,19}\b",
    "PHONE": r"(?<![\w-])(?:\+91[ -]?)?[6-9]\d{9}\b",
    "AMOUNT": r"(?:₹|\$|\bRs\.?|\bINR)\s?\d[\d,]*(?:\.\d+)?",
    "DATE": r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{1,2}(?:st|nd|rd|th)? "
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*)\b",
    "PRODUCT": r"\b(?:Basic|Pro|Enterprise) (?:plan|tier)\b",
}
SENSITIVE = {"EMAIL", "CARD_NUMBER", "PHONE"}


def extract(text: str) -> list[dict]:
    found: list[dict] = []
    for label, pattern in PATTERNS.items():
        for m in re.finditer(pattern, text, re.IGNORECASE):
            if any(m.start() < e["end"] and m.end() > e["start"] for e in found):
                continue
            found.append(
                {"label": label, "text": m.group().strip(), "start": m.start(), "end": m.end()}
            )
    return sorted(found, key=lambda e: e["start"])


def redact(text: str, entities: list[dict]) -> str:
    for e in sorted(entities, key=lambda e: e["start"], reverse=True):
        if e["label"] in SENSITIVE:
            text = f"{text[: e['start']]}[{e['label']}]{text[e['end'] :]}"
    return text
