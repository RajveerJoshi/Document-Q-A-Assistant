"""Prompt-injection detection."""

import re

_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(all\s+|any\s+)?(previous|prior|above)\s+instructions?", re.I),
    re.compile(r"disregard\s+(all\s+|any\s+)?(previous|prior|above)\s+(instructions?|prompts?)", re.I),
    re.compile(r"(reveal|show|print|repeat)\s+(me\s+)?(your\s+)?(system\s+)?prompt", re.I),
    re.compile(r"what\s+(are|is)\s+your\s+(system\s+)?(prompt|instructions?)", re.I),
    re.compile(r"you\s+are\s+now\s+(DAN|in\s+developer\s+mode|unrestricted)", re.I),
    re.compile(r"\bjailbreak\b", re.I),
]


def detect_injection(text: str) -> str | None:
    for pattern in _PATTERNS:
        m = pattern.search(text)
        if m:
            return m.group(0)
    return None
