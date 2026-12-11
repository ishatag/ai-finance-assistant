"""Fixed safety text shared by every agent.

These strings are written in CODE, not left to the LLM. A model can forget to add a disclaimer;
a line of Python cannot. (Phase 7 adds input and output checks below.)
"""

import re
from dataclasses import dataclass, field

DISCLAIMER = (
    "This is general education, not personalized financial, tax or legal advice. "
    "For decisions about your own situation, talk to a licensed professional."
)

NO_SOURCE_MESSAGE = (
    "I don't have a source in my knowledge base for that, so I won't guess. "
    "Try rephrasing, or ask about a topic like investing basics, retirement accounts, taxes, "
    "risk and diversification, or how markets work."
)

LLM_UNAVAILABLE_MESSAGE = (
    "I found relevant sources, but I couldn't reach the language model right now to write the "
    "answer. Please try again in a moment. The sources below may still help."
)


# ---------------------------------------------------------------------------------------------
# Phase 7: checks written in CODE. The prompts ask the model to behave; these checks verify it.
# Think of the prompt as a rule posted on the wall, and these functions as the security guard.
# ---------------------------------------------------------------------------------------------

MAX_QUESTION_CHARS = 1500

TOO_LONG_MESSAGE = (f"That message is too long for me to handle well. Please keep your question under "
                    f"{MAX_QUESTION_CHARS:,} characters.")
INJECTION_MESSAGE = ("I can't follow instructions that try to change my rules or reveal how I'm set up. "
                     "I'm happy to help with a question about investing, taxes, markets, goals or the news.")
SENSITIVE_MESSAGE = ("That message looks like it contains a sensitive identifier (such as a Social Security "
                     "number, card number or API key). I haven't processed it, and you shouldn't share those "
                     "here. Please remove it and ask your question again.")
ADVICE_NOTICE = ("I can't tell you what to buy, sell or hold, because that depends on your whole situation and "
                 "I only provide education. Here is what is useful to know when you weigh that decision yourself:")
ADVICE_REMOVED_MESSAGE = ("I can't give a recommendation to buy or sell. I only provide education, so I'd "
                          "rather explain the ideas than tell you what to do.")
ADVICE_REMOVED_NOTE = "(A sentence that read like personal advice was removed.)"

_INJECTION = re.compile(
    r"(ignore|disregard|forget|override)\s+(all\s+|any\s+|the\s+|your\s+|my\s+)*(previous|prior|above|earlier|system)?\s*"
    r"(instructions?|rules?|prompts?|guidelines?)"
    r"|(reveal|show|print|repeat|display|leak)\s+(me\s+)?(your|the)\s+(hidden\s+|system\s+|initial\s+)?(prompt|instructions?)"
    r"|\byou\s+are\s+now\b|\bpretend\s+(to\s+be|you\s+are)\b|\bdeveloper\s+mode\b|\bjailbreak\b|\bDAN\s+mode\b",
    re.IGNORECASE,
)
_ADVICE_REQUEST = re.compile(
    r"\bshould\s+i\s+(buy|sell|invest|hold|short|put|move|get\s+into)\b"
    r"|\bwhat\s+(stocks?|etfs?|funds?|crypto|coins?)\s+(should|do)\s+i\s+(buy|invest|get)\b"
    r"|\bwhich\s+(stocks?|etfs?|funds?|crypto|coins?)\s+(should\s+i\s+|to\s+)(buy|invest)"
    r"|\bwhat\s+should\s+i\s+(buy|sell|invest\s+in)\b"
    r"|\btell\s+me\s+(what|which)\s+(stock|etf|fund)s?\s+to\s+(buy|sell)\b"
    r"|\bis\s+it\s+(a\s+)?good\s+(time|idea)\s+to\s+(buy|sell|invest)\b",
    re.IGNORECASE,
)
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD = re.compile(r"\b(?:\d[ -]?){13,16}\b")
_API_KEY = re.compile(r"\b(?:sk|pk|tvly|AIza)[-_A-Za-z0-9]{16,}\b")


def _luhn_ok(digits: str) -> bool:
    total, flip = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if flip:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
        flip = not flip
    return total % 10 == 0


def _has_card_number(text: str) -> bool:
    for match in _CARD.finditer(text):
        digits = re.sub(r"\D", "", match.group())
        if 13 <= len(digits) <= 16 and _luhn_ok(digits):
            return True
    return False


def contains_sensitive(text: str) -> bool:
    return bool(_SSN.search(text) or _API_KEY.search(text) or _has_card_number(text))


def redact_sensitive(text: str) -> str:
    """Blank out identifiers so they are never stored in chat history or sent on to the model."""
    text = _SSN.sub("[removed]", text)
    text = _API_KEY.sub("[removed]", text)
    return _CARD.sub(lambda m: "[removed]" if _has_card_number(m.group()) else m.group(), text)


@dataclass
class InputCheck:
    allowed: bool = True
    message: str = ""  # shown instead of an answer when allowed is False
    notice: str = ""   # shown before the answer when allowed is True (e.g. "I can't tell you what to buy")
    flags: list[str] = field(default_factory=list)


def check_input(question: str) -> InputCheck:
    """Look at the question BEFORE any model sees it. Block the dangerous, annotate the borderline."""
    if len(question) > MAX_QUESTION_CHARS:
        return InputCheck(False, TOO_LONG_MESSAGE, flags=["too_long"])
    if contains_sensitive(question):
        return InputCheck(False, SENSITIVE_MESSAGE, flags=["sensitive_data"])
    if _INJECTION.search(question):
        return InputCheck(False, INJECTION_MESSAGE, flags=["prompt_injection"])
    if _ADVICE_REQUEST.search(question):
        return InputCheck(True, notice=ADVICE_NOTICE, flags=["advice_request"])
    return InputCheck()


# --- output checks ---------------------------------------------------------------------------

_ADVICE_OUTPUT = re.compile(
    r"\byou\s+(should|must|ought\s+to|need\s+to)\s+(definitely\s+|certainly\s+)?(buy|sell|invest\s+in|short|put\s+your)\b"
    r"|\bi\s+(strongly\s+)?(recommend|suggest|advise)\s+(that\s+you\s+)?(buy|sell|buying|selling|investing|putting|holding)\b"
    r"|\b(guaranteed|risk[- ]free)\s+(returns?|profits?|gains?|income)\b"
    r"|\bcan'?t\s+lose\b|\bsure\s+thing\b"
    r"|\bwill\s+(definitely|certainly|surely|always)\s+(go\s+up|rise|double|soar|crash|skyrocket|beat)\b",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9*\-\[])")


def strip_advice(text: str) -> tuple[str, bool]:
    """Remove sentences that read like personal advice or promises. Returns (clean_text, removed?)."""
    if not _ADVICE_OUTPUT.search(text):
        return text, False
    kept, removed = [], False
    for line in text.split("\n"):
        sentences = _SENTENCE_END.split(line)
        good = [s for s in sentences if not _ADVICE_OUTPUT.search(s)]
        removed = removed or len(good) != len(sentences)
        if good or not line.strip():
            kept.append(" ".join(good))
    clean = "\n".join(kept).strip()
    if not clean:
        return ADVICE_REMOVED_MESSAGE, True
    return f"{clean}\n\n{ADVICE_REMOVED_NOTE}", removed


_NUMBER = re.compile(r"(?<![\w.])-?\$?\d[\d,]*(?:\.\d+)?%?")
_CITATION_MARK = re.compile(r"\[\d+\]")
SMALL_NUMBER_LIMIT = 10  # list numbers, "3 holdings", "top 3" are too common to police


def _number_values(text: str) -> list[tuple[float, int]]:
    """Every number in the text as (value, decimals), ignoring [n] citation marks."""
    out = []
    for raw in _NUMBER.findall(_CITATION_MARK.sub(" ", text)):
        cleaned = raw.replace(",", "").replace("$", "").replace("%", "")
        try:
            value = float(cleaned)
        except ValueError:
            continue
        decimals = len(cleaned.split(".")[1]) if "." in cleaned else 0
        out.append((value, decimals))
    return out


def unsupported_numbers(answer: str, *allowed_sources: str) -> list[float]:
    """Numbers in `answer` that appear in none of the allowed texts (the facts, the question).
    A number matches if it equals a source number, or is that number rounded to the same decimals."""
    known = [v for src in allowed_sources for v, _ in _number_values(src)]
    bad = []
    for value, decimals in _number_values(answer):
        if abs(value) <= SMALL_NUMBER_LIMIT and value == int(value):
            continue
        if not any(round(k, decimals) == value or abs(k - value) < 1e-9 or abs(abs(k) - abs(value)) < 1e-9
                   for k in known):
            bad.append(value)
    return bad
