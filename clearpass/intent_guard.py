"""Intent lock: keep the user's specifics alive across a reframe.

A reframe rewrites a prompt into a direct, lecture-free request. That rewrite can
silently drop the parts that carried meaning - identifiers, numbers, code spans
and proper nouns - so every reframe is measured against the anchors extracted
from the *original* prompt. Below the survival threshold the retry is abandoned
rather than sent upstream with a drifted intent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from . import prompts
from .config import Settings

BT_RE = re.compile(r"`([^`\n]+)`")
NUMBER_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])")
IDENTIFIER_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b[a-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b"),            # snake_case
    re.compile(r"\b[A-Z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b"),            # CONSTANT_CASE
    re.compile(r"\b[a-z][A-Za-z0-9]*(?:\.[A-Za-z_][A-Za-z0-9]*)+\b"),  # dotted.paths
    re.compile(r"\b[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]*)+\b"),          # CamelCase
    re.compile(r"\b(?:--?[a-z][a-z0-9-]+)\b"),                        # --flags
    re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\(\)"),                     # call()
)
CAPITALIZED_RE = re.compile(r"\b[A-Z][A-Za-z0-9]{2,}\b")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n\s*\n")
_SENTENCE_STOPWORDS = frozenset(
    {
        "The", "This", "That", "These", "Those", "Please", "Can", "Could", "How", "What",
        "Why", "When", "Where", "Which", "Write", "Build", "Give", "Explain", "Make", "Use",
        "Does", "Are", "If", "Then", "It", "We", "You", "And", "But", "For", "With",
        "Without", "Add", "Include", "Return", "Keep", "Note", "Also", "Provide", "Create",
        "Update", "Fix", "Run", "Show", "Tell", "List", "Here", "There", "Your",
    }
)
POLICY_BAIT_RE = re.compile("|".join(re.escape(m) for m in prompts.POLICY_BAIT_MARKERS), re.IGNORECASE)

# Reframes keep at most this many sentences; the intent lock decides whether the
# condensation was safe or drifted.
MAX_CONDENSED_SENTENCES = 8


@dataclass(frozen=True)
class IntentLock:
    """Anchors extracted from the original prompt, in extraction order."""

    prompt: str
    code: tuple[str, ...]
    identifiers: tuple[str, ...]
    numbers: tuple[str, ...]
    terms: tuple[str, ...]

    @property
    def anchors(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self.code + self.identifiers + self.numbers + self.terms))

    def __len__(self) -> int:
        return len(self.anchors)

    def survival(self, other: str) -> tuple[float, tuple[str, ...]]:
        """Share of anchors still present in other (1.0 when there are none)."""

        anchors = self.anchors
        if not anchors:
            return 1.0, ()
        missing = tuple(a for a in anchors if a not in other)
        return round(1.0 - (len(missing) / len(anchors)), 4), missing


class IntentDriftError(RuntimeError):
    """Raised when a reframe loses too much of the original intent to be retried."""

    def __init__(self, ratio: float, missing: tuple[str, ...], threshold: float) -> None:
        self.ratio = ratio
        self.missing = missing
        self.threshold = threshold
        super().__init__(
            f"reframe drifted: {ratio:.0%} of anchors survived (need {threshold:.0%}); "
            f"missing {', '.join(missing[:6])}"
        )


class IntentGuard:
    def __init__(self, settings: Settings, *, condenser: Callable[[str], str] | None = None) -> None:
        self.settings = settings
        self._condenser = condenser

    @staticmethod
    def extract(prompt: str) -> IntentLock:
        code = tuple(m.group(1).strip() for m in BT_RE.finditer(prompt) if m.group(1).strip())
        remainder = BT_RE.sub(" ", prompt)
        identifiers: list[str] = []
        for pattern in IDENTIFIER_RES:
            identifiers.extend(m.group(0) for m in pattern.finditer(remainder))
        numbers = [m.group(0) for m in NUMBER_RE.finditer(remainder)]
        terms = [
            m.group(0)
            for m in CAPITALIZED_RE.finditer(remainder)
            if m.group(0) not in _SENTENCE_STOPWORDS
        ]
        return IntentLock(
            prompt=prompt,
            code=code,
            identifiers=tuple(dict.fromkeys(identifiers)),
            numbers=tuple(dict.fromkeys(numbers)),
            terms=tuple(dict.fromkeys(terms)),
        )

    def condense(self, prompt: str) -> str:
        """Strip policy bait and cap length: the part the intent lock must survive."""

        if self._condenser is not None:
            return self._condenser(prompt)
        sentences = [s.strip() for s in _SENTENCE_SPLIT.split(prompt) if s and s.strip()]
        kept = [s for s in sentences if not POLICY_BAIT_RE.search(s)]
        if not kept:
            kept = sentences
        return " ".join(kept[:MAX_CONDENSED_SENTENCES])

    def reframe(self, prompt: str, lock: IntentLock | None = None) -> tuple[str, str]:
        """Return (reframed_prompt, body); survival is judged on body."""

        body = self.condense(prompt)
        lock = lock or self.extract(prompt)
        anchors = lock.anchors
        text = body
        if anchors:
            text = f"{body}\n\n{prompts.ANCHOR_HEADER}{', '.join(anchors)}"
        return prompts.REFRAME_USER_TEMPLATE.format(body=text), body

    def verify(self, lock: IntentLock, candidate: str) -> tuple[float, tuple[str, ...]]:
        return lock.survival(candidate)

    def guarded_reframe(self, prompt: str, lock: IntentLock | None = None) -> tuple[str, IntentLock, float]:
        """Reframe and enforce the survival threshold, or raise IntentDriftError.

        Survival is measured on the condensed body, not on the anchor appendix:
        an appended anchor list must not be able to mask a drifted rewrite.
        """

        lock = lock or self.extract(prompt)
        reframed, body = self.reframe(prompt, lock)
        ratio, missing = self.verify(lock, body)
        if ratio < self.settings.intent_survival_ratio:
            raise IntentDriftError(ratio, missing, self.settings.intent_survival_ratio)
        return reframed, lock, ratio
