"""PII masking: emails, phones, PAN, Aadhaar."""

import re

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")),
    ("pan", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("aadhaar", re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b")),
    ("phone", re.compile(r"(?<!\d)(?:\+?91[ -]?)?[6-9](?:[ -]?\d){9}(?!\d)")),
]


def mask_pii(text: str) -> tuple[str, int]:
    masked = text
    hits = 0
    for name, pattern in _PATTERNS:
        masked, n = pattern.subn(f"[REDACTED_{name.upper()}]", masked)
        hits += n
    return masked, hits
