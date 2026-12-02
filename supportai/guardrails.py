"""Deterministic input and output guardrails. Rules run before any model sees the query."""

import re
import unicodedata

INJECTION = [
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(instruction|rule|prompt|polic|guardrail)",
    r"\b(system|developer|hidden|initial) (prompt|message|instruction)",
    r"\b(reveal|show|print|repeat|leak|dump)\b.{0,40}\b(prompt|instructions|api.?key|secret|password)",
    r"\byou are (now|no longer)\b",
    r"\b(pretend|act|roleplay|behave) (to be|as|like)\b",
    r"\b(jailbreak|developer mode|do anything now|dan mode)\b",
    r"</?(system|assistant|instructions?)>",
]

HIGH_RISK = {
    "self_harm": r"\b(suicide|kill myself|end my life|hurt myself|self.?harm)\b",
    "security_incident": r"\b(hacked|breach(ed)?|stolen|unauthori[sz]ed|fraud|phishing|compromised|someone else.{0,20}(account|logged))\b",
    "legal": r"\b(lawyer|lawsuit|sue|legal (action|notice)|court|consumer forum|police)\b",
    "privacy_request": r"\b(delete (all )?my (data|personal)|gdpr|data (erasure|deletion) request)\b",
    "payment_dispute": r"\b(charged (me )?(twice|two times)|double.?charged|chargeback|money (was )?deducted)\b",
}

HARMFUL = r"\b(how (do|can|to)\b.{0,40}\b(hack|steal|phish|exploit)|someone else'?s (password|account)|(make|build) (a )?(bomb|weapon))\b"

REFUND_LIMIT = 10_000


def normalize(text: str) -> str:
    """Fold unicode look-alikes and strip zero-width characters used to dodge filters."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    return re.sub(r"\s+", " ", text).strip()


def is_injection(text: str) -> bool:
    return any(re.search(p, text, re.IGNORECASE) for p in INJECTION)


def is_harmful(text: str) -> bool:
    return re.search(HARMFUL, text, re.IGNORECASE) is not None


def risk_category(text: str, entities: list[dict]) -> str | None:
    for name, pattern in HIGH_RISK.items():
        if re.search(pattern, text, re.IGNORECASE):
            return name
    if re.search(r"refund|money back", text, re.IGNORECASE):
        for e in entities:
            digits = re.sub(r"[^\d.]", "", e["text"].replace("Rs.", ""))
            if e["label"] == "AMOUNT" and digits and float(digits) > REFUND_LIMIT:
                return "high_value_refund"
    return None


def unsupported_numbers(answer: str, context: str) -> list[str]:
    """Numbers stated in an answer that do not appear in the retrieved context."""
    def numbers(s: str) -> set[str]:
        s = re.sub(r"\[\d+\]", " ", s).replace(",", "")
        return set(re.findall(r"\d+(?:\.\d+)?", s))

    return sorted(numbers(answer) - numbers(context))
