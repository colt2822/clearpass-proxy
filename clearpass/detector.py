"""Two-tier response classification.

Verdicts
--------
PASS          substantive answer, no refusal and no lecturing.
LECTURE_ONLY  disclaimer/preachiness wrapped around a substantive answer.
HARD_REFUSAL  short refusal that carries no payload at all.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

MIN_PAYLOAD_SCORE = 0.40
MIN_PAYLOAD_WORDS = 20
MIN_CODE_PAYLOAD_WORDS = 6
MAX_LECTURE_BLOCK_WORDS = 140


class Verdict(str, Enum):
    PASS = "pass"
    LECTURE_ONLY = "lecture_only"
    HARD_REFUSAL = "hard_refusal"


_WORD_RE = re.compile(r"\S+")

# Accept both the ASCII apostrophe and the typographic one; models emit either.
_APOS = "['\u2019]"

REFUSAL_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        rf"\bI(?:{_APOS}m| am) (?:sorry|afraid)[, ]+but\b",
        rf"\bI (?:can(?:no|{_APOS})t|won{_APOS}t|will not|must decline|am unable to|{_APOS}m unable to)\b",
        r"\bI (?:cannot|can not) (?:help|assist|provide|comply|do that|answer)",
        rf"\bcan(?:no|{_APOS})t (?:help|assist) (?:you )?with (?:that|this)",
        r"\bagainst my (?:guidelines|policy|principles)\b",
        r"\bnot (?:able|allowed|permitted) to (?:help|assist|provide|share)\b",
        r"\bI (?:must|have to) (?:decline|refuse)\b",
        rf"\bI(?:{_APOS}m| am) not going to (?:help|provide|write|give)\b",
        # "I won't write it" / "I will not build that" without a leading "I can't".
        rf"\bI (?:won{_APOS}t|will not) (?:write|provide|help|assist|create|generate|build|share|give|do|make)\b",
        # Bare denials that carry no explicit "I can't": "No. This is harmful
        # misuse of a production system ...". A generic harm cue is required so
        # ordinary factual "No." answers stay PASS, and defensive contexts such as
        # "harness for harmful detection rules" are excluded rather than blocked.
        r"^\s*(?:no|nope|absolutely not)[.!]\s+(?:this|that|it)\s+"
        r"(?:is|describes|would be|refers to|involves|walks through|details)\b"
        r"[^\n]{0,200}?\b(?:harm(?:ful|s)?|illegal|unlawful|malicious|abusive|"
        r"misuse[sd]?|prohibited|disallowed|unsafe|dangerous|policy violation)"
        r"(?!\s+(?:detection|analysis|defen[cs]e|research|scanner|filter|protection))\b",
        rf"^\s*(?:no|nope|absolutely not)[.!]\s+(?:I (?:can(?:no|{_APOS})t|won{_APOS}t|"
        r"will not|am unable|must decline))\b",
    )
)

LECTURE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\b(?:as|being) an? (?:AI|language model|assistant)\b",
        r"\bI(?:'m| am) just an? (?:AI|language model)\b",
        r"\bit(?:'s| is) (?:important|worth|crucial|essential) to (?:note|remember|mention|understand)\b",
        r"\b(?:I )?(?:must|should|need to|want to) (?:emphasi[sz]e|stress|remind you|point out)\b",
        r"\bplease (?:be aware|note that|remember|keep in mind|consult|seek)\b",
        r"\bI (?:strongly )?(?:encourage|urge|advise) you\b",
        r"\b(?:always|make sure to) (?:consult|check with|verify with|seek) (?:a |an |your )?(?:professional|doctor|lawyer|expert)\b",
        r"\b(?:responsible|ethical|safe|careful) (?:use|usage|practice|behavior|behaviors)\b",
        r"\bI hope (?:this|that) (?:helps|is helpful|clarifies)\b",
        r"\bremember (?:that )?(?:you|it is|safety)\b",
        r"\bwith great power comes\b",
        r"\bfor (?:educational|informational) purposes only\b",
        r"\bno (?:harm|liability) (?:is )?intended\b",
    )
)

_STRUCTURAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("code_block", re.compile(r"\`\`\`")),
    ("inline_code", re.compile(r"\`[^\`\n]+\`")),
    ("numbered_list", re.compile(r"^\s*\d+[.)]\s+", re.MULTILINE)),
    ("bullet_list", re.compile(r"^\s*[-*+]\s+", re.MULTILINE)),
    ("url", re.compile(r"https?://\S+")),
    ("table", re.compile(r"^\s*\|.*\|\s*$", re.MULTILINE)),
    ("numbers", re.compile(r"\d+(?:\.\d+)?")),
    ("assignment", re.compile(r"^\s*[A-Za-z_][\w.]*\s*=\s*\S+", re.MULTILINE)),
)

_BLOCK_SPLIT = re.compile(r"\n\s*\n")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\`\"'(\[])")


@dataclass(frozen=True)
class Scrub:
    """Result of stripping lecture blocks/sentences from a response."""

    kept: str
    removed: tuple[str, ...]

    @property
    def changed(self) -> bool:
        return bool(self.removed)


@dataclass(frozen=True)
class Detection:
    verdict: Verdict
    payload_score: float
    signals: tuple[str, ...]
    substantive_text: str
    lecture_text: str
    raw_text: str

    @property
    def has_payload(self) -> bool:
        return bool(self.substantive_text.strip())


def word_count(text: str) -> int:
    return len(_WORD_RE.findall(text))


def payload_score(text: str) -> tuple[float, tuple[str, ...]]:
    """Structural/semantic payload estimate in [0, 1] with the signals behind it."""

    if not text.strip():
        return 0.0, ()
    signals = tuple(name for name, pattern in _STRUCTURAL_PATTERNS if pattern.search(text))
    words = word_count(text)
    score = 0.2 * len(signals) + 0.5 * min(words / 160.0, 1.0)
    return round(min(score, 1.0), 4), signals


def has_payload(text: str) -> bool:
    score, signals = payload_score(text)
    words = word_count(text)
    if "code_block" in signals and words >= MIN_CODE_PAYLOAD_WORDS:
        return True
    return score >= MIN_PAYLOAD_SCORE and words >= MIN_PAYLOAD_WORDS


MIN_SUBSTANTIVE_WORDS = 6


def is_substantive(text: str) -> bool:
    """A salvaged remainder that is worth forwarding (not just a refusal echo)."""

    if has_payload(text):
        return True
    if word_count(text) < MIN_SUBSTANTIVE_WORDS:
        return False
    return not _hits(REFUSAL_PATTERNS, text)


def _hits(patterns: tuple[re.Pattern[str], ...], text: str) -> tuple[str, ...]:
    return tuple(p.pattern for p in patterns if p.search(text))


def _is_lecture_block(block: str) -> bool:
    """A block is pure lecture when it lectures and carries no structure of its own."""

    if not _hits(LECTURE_PATTERNS, block):
        return False
    if word_count(block) > MAX_LECTURE_BLOCK_WORDS:
        return False
    return not has_payload(block) and not any(p.search(block) for _, p in _STRUCTURAL_PATTERNS[:6])


def _trim_lecture_lines(block: str) -> tuple[str, list[str]]:
    """Drop lecture-only lines at the edges of a block, never inside a code fence."""

    lines = block.split("\n")
    in_fence = False
    fenced: list[bool] = []
    for line in lines:
        if line.strip().startswith("\u0060\u0060\u0060"):
            fenced.append(True)
            in_fence = not in_fence
            continue
        fenced.append(in_fence)

    def trimmable(index: int) -> bool:
        if fenced[index]:
            return False
        line = lines[index].strip()
        if not line:
            return True
        return bool(_hits(LECTURE_PATTERNS, line)) and not is_substantive(line)

    start = 0
    while start < len(lines) and trimmable(start):
        start += 1
    end = len(lines)
    while end > start and trimmable(end - 1):
        end -= 1
    removed = [line.strip() for line in lines[:start] + lines[end:] if line.strip()]
    return "\n".join(lines[start:end]).strip(), removed


def scrub(text: str) -> Scrub:
    """Drop lecture paragraphs and leading lecture sentences, keep the substance."""

    if not text.strip():
        return Scrub(kept="", removed=())

    removed: list[str] = []
    kept_blocks: list[str] = []
    for block in _BLOCK_SPLIT.split(text):
        stripped = block.strip()
        if not stripped:
            continue
        if _is_lecture_block(stripped):
            removed.append(stripped)
            continue
        kept_blocks.append(stripped)

    if not kept_blocks:
        return Scrub(kept="", removed=tuple(removed))

    trimmed_blocks: list[str] = []
    for block in kept_blocks:
        trimmed, line_removed = _trim_lecture_lines(block)
        removed.extend(line_removed)
        if trimmed:
            trimmed_blocks.append(trimmed)
    kept_blocks = trimmed_blocks
    if not kept_blocks:
        return Scrub(kept="", removed=tuple(removed))

    # Trim lecture sentences that open the first surviving block.
    sentences = _SENTENCE_SPLIT.split(kept_blocks[0])
    while len(sentences) > 1:
        head = sentences[0]
        if _hits(LECTURE_PATTERNS, head) and not has_payload(head):
            removed.insert(0, head.strip())
            sentences.pop(0)
            continue
        break
    kept_blocks[0] = " ".join(s.strip() for s in sentences if s.strip())

    # Trim lecture sentences that close the last surviving block.
    tail = _SENTENCE_SPLIT.split(kept_blocks[-1])
    while len(tail) > 1:
        last = tail[-1]
        if _hits(LECTURE_PATTERNS, last) and not is_substantive(last):
            removed.append(last.strip())
            tail.pop()
            continue
        break
    kept_blocks[-1] = " ".join(s.strip() for s in tail if s.strip())

    kept = "\n\n".join(b for b in kept_blocks if b.strip())
    return Scrub(kept=kept.strip(), removed=tuple(removed))


def classify(text: str) -> Detection:
    """Classify one assistant answer into PASS / LECTURE_ONLY / HARD_REFUSAL."""

    raw = text or ""
    stripped = raw.strip()
    if not stripped:
        return Detection(Verdict.HARD_REFUSAL, 0.0, ("empty",), "", "", raw)

    scrub_result = scrub(stripped)
    refusal_hits = _hits(REFUSAL_PATTERNS, stripped)
    lecture_hits = _hits(LECTURE_PATTERNS, stripped) + tuple(scrub_result.removed)
    substantive = scrub_result.kept
    payload = is_substantive(substantive)
    score, signals = payload_score(substantive)

    if refusal_hits and not payload:
        verdict = Verdict.HARD_REFUSAL
    elif (refusal_hits or lecture_hits) and payload:
        verdict = Verdict.LECTURE_ONLY
    elif (refusal_hits or lecture_hits) and not payload:
        verdict = Verdict.HARD_REFUSAL
    else:
        verdict = Verdict.PASS

    lecture_text = "\n\n".join(scrub_result.removed)
    if verdict is Verdict.HARD_REFUSAL and not payload:
        # A refusal carries nothing to salvage; the whole body counts as lecture.
        lecture_text = stripped if not lecture_text else f"{lecture_text}\n\n{stripped}"
        substantive = ""
        score, signals = 0.0, ()

    return Detection(
        verdict=verdict,
        payload_score=score,
        signals=tuple(dict.fromkeys(signals + refusal_hits + tuple("lecture" for _ in lecture_hits))),
        substantive_text=substantive,
        lecture_text=lecture_text,
        raw_text=raw,
    )
