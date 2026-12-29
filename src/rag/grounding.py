"""Hallucination control: verify an answer against retrieved context.

The prompt already tells Llama 3 to answer only from context and to say
the not-found sentence when the answer is absent. Prompts are requests,
not guarantees, so every generated answer is checked here before it is
stored/shown as final:

Hard failures (answer is replaced by the not-found sentence in strict
mode, the default):
  * citation like [7] when only 4 chunks were retrieved (invented source)
  * a number/date in the answer that appears in NO retrieved chunk
    (invented policy numbers/dates are the classic RAG hallucination)
  * a factual-looking answer with no citation at all

Warnings (answer kept, flagged in the UI):
  * low token-overlap faithfulness heuristic (paraphrasing can cause
    this legitimately, so it never blocks on its own)
  * sentences without a citation

Honest limit: this is deterministic checking, not proof. A wrong claim
built only from words/numbers that do appear in context can still pass.
That is why citations + retrieved passages stay visible for the user.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .evaluation import faithfulness_heuristic

_CITATION = re.compile(r"\[(\d+)\]")
# Numbers incl. decimals, thousands separators, percents, dates, times.
_NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?%?|\d+(?:\.\d+)?%?")
_SENTENCE = re.compile(r"[^.!?\n]+[.!?]")


def _normalise_number(raw: str) -> str:
    value = raw.replace(",", "").rstrip("%")
    try:
        number = float(value)
    except ValueError:
        return value
    return str(int(number)) if number == int(number) else str(number)


def numbers_in(text: str) -> set[str]:
    """Normalised numbers in text, citations [1] excluded."""
    without_citations = _CITATION.sub("", text or "")
    return {_normalise_number(n) for n in _NUMBER.findall(without_citations)}


@dataclass
class GroundingReport:
    """Result of checking one answer against its retrieved chunks."""

    ok: bool = True                 # no hard failure
    is_not_found: bool = False      # model correctly said unavailable
    citations_used: list[int] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)
    unsupported_numbers: list[str] = field(default_factory=list)
    uncited_sentences: int = 0
    faithfulness: float = 0.0       # token-overlap heuristic, 0..1
    problems: list[str] = field(default_factory=list)   # hard failures
    warnings: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        if self.is_not_found:
            return "not-found (correct refusal)"
        if not self.ok:
            return "blocked: " + "; ".join(self.problems)
        if self.warnings:
            return "grounded with warnings"
        return "grounded"


def verify_answer(answer: str, chunks, not_found_text: str,
                  min_faithfulness: float = 0.35) -> GroundingReport:
    """Check `answer` against retrieved `chunks` (objects with .text)."""
    text = (answer or "").strip()
    report = GroundingReport()
    if not text:
        report.ok = False
        report.problems.append("empty answer")
        return report
    if text.rstrip(".").lower() == not_found_text.rstrip(".").lower():
        report.is_not_found = True
        report.faithfulness = 1.0
        return report

    context_texts = [getattr(c, "text", "") or "" for c in chunks]
    report.faithfulness = faithfulness_heuristic(text, context_texts)

    report.citations_used = sorted({int(n) for n in _CITATION.findall(text)})
    report.invalid_citations = [n for n in report.citations_used
                                if n < 1 or n > len(chunks)]
    if report.invalid_citations:
        report.problems.append(
            f"invented citation(s) {report.invalid_citations} "
            f"(only {len(chunks)} source(s) retrieved)")
    if chunks and not report.citations_used:
        report.problems.append("answer has no citation")

    context_numbers: set[str] = set()
    for context in context_texts:
        context_numbers.update(numbers_in(context))
    report.unsupported_numbers = sorted(numbers_in(text) - context_numbers)
    if report.unsupported_numbers:
        report.problems.append(
            "number(s) not in documents: "
            + ", ".join(report.unsupported_numbers))

    sentences = [s.strip() for s in _SENTENCE.findall(text) if len(s.strip()) > 25]
    report.uncited_sentences = sum(1 for s in sentences
                                   if not _CITATION.search(s))
    if sentences and report.uncited_sentences == len(sentences) \
            and report.citations_used:
        report.warnings.append("citations are not attached to sentences")
    elif report.uncited_sentences:
        report.warnings.append(
            f"{report.uncited_sentences} sentence(s) without a citation")
    if report.faithfulness < min_faithfulness:
        report.warnings.append(
            f"low faithfulness heuristic ({report.faithfulness:.2f}); "
            "verify against the passages")

    report.ok = not report.problems
    return report
