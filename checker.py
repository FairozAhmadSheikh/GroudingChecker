"""Grounded or Not: Deterministic claim-grounding checker.

Given a reference policy document and an AI-generated answer, splits the answer
into claims and assigns each claim a verdict:
  - SUPPORTED
  - PARTIALLY_SUPPORTED
  - CONTRADICTS
  - UNSUPPORTED

Optionally flags required facts that the answer left out.
Uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "do", "does", "for", "from", "get", "had", "has", "have", "if",
    "in", "into", "is", "it", "its", "may", "must", "of", "on", "or", "our",
    "please", "shall", "should", "so", "that", "the", "their", "them", "they",
    "this", "to", "us", "was", "we", "were", "will", "with", "would", "you",
    "your",
}

NEGATION_WORDS = {
    "not", "no", "never", "neither", "nor", "none", "nothing", "nobody",
    "cannot", "cant", "wont", "dont", "doesnt", "didnt", "isnt", "arent",
    "wasnt", "werent", "without", "except", "excluded", "ineligible",
    "nonrefundable", "nonreturnable", "unable", "deny", "denied",
}

# Patterns that normalize common policy negations before tokenizing.
NEGATION_PHRASES = [
    (r"\bnon[-\s]?refundable\b", "not refundable"),
    (r"\bnon[-\s]?returnable\b", "not returnable"),
    (r"\bnon[-\s]?transferable\b", "not transferable"),
    (r"\bno\s+longer\b", "not longer"),
    (r"\bcan't\b", "cannot"),
    (r"\bwon't\b", "will not"),
    (r"\bdon't\b", "do not"),
    (r"\bdoesn't\b", "does not"),
    (r"\bdidn't\b", "did not"),
    (r"\bisn't\b", "is not"),
    (r"\baren't\b", "are not"),
    (r"\bnot\s+eligible\b", "ineligible"),
    (r"\bdoes\s+not\s+include\b", "not include"),
    (r"\bwill\s+not\s+cover\b", "not cover"),
]

NUMBER_WITH_UNIT_RE = re.compile(
    r"(?P<currency>\$)?\b(?P<num>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>%|percent|business\s+days?|days?|weeks?|months?|years?|hours?|dollars?)?\b",
    re.IGNORECASE,
)

CLAIM_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\s*;\s*|\n+")


@dataclass
class ClaimResult:
    claim: str
    verdict: str
    reason: str
    matched_sentence: str | None
    score: float
    unsupported_terms: list[str] = field(default_factory=list)


@dataclass
class MissingFact:
    fact: str
    reason: str


@dataclass
class CheckResult:
    overall_verdict: str
    claims: list[ClaimResult]
    missing_required_facts: list[MissingFact] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_text(text: str) -> str:
    """Lowercase and standardize common contractions / hyphenated negations."""
    normalized = text.lower().strip()
    for pattern, replacement in NEGATION_PHRASES:
        normalized = re.sub(pattern, replacement, normalized)
    return normalized


def stem(word: str) -> str:
    """Very light, transparent suffix stripper for English policy words."""
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ing") and len(word) > 5:
        base = word[:-3]
        if len(base) > 2 and base[-1] == base[-2]:
            return base[:-1]
        return base
    if word.endswith("ed") and len(word) > 4:
        base = word[:-2]
        if len(base) > 2 and base[-1] == base[-2]:
            return base[:-1]
        return base
    if word.endswith("es") and len(word) > 4 and word[-3] in {"s", "x", "z", "h"}:
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def tokenize(text: str, keep_negations: bool = False) -> list[str]:
    """Return stemmed content tokens from text."""
    normalized = normalize_text(text)
    raw_words = re.findall(r"[a-z0-9]+", normalized)
    tokens: list[str] = []
    for word in raw_words:
        if word.isdigit():
            tokens.append(word)
            continue
        if keep_negations and word in NEGATION_WORDS:
            tokens.append(word)
            continue
        if word in STOPWORDS or word in NEGATION_WORDS:
            continue
        tokens.append(stem(word))
    return tokens


def content_token_set(text: str) -> set[str]:
    return set(tokenize(text, keep_negations=False))


def has_negation(text: str) -> bool:
    normalized = normalize_text(text)
    words = re.findall(r"[a-z0-9]+", normalized)
    return any(w in NEGATION_WORDS for w in words)


def _normalize_unit(currency: str | None, unit: str | None) -> str:
    if currency == "$":
        return "dollar"
    if not unit:
        return "number"
    u = re.sub(r"\s+", " ", unit.lower().strip())
    if u in {"%", "percent"}:
        return "percent"
    if u in {"business day", "business days"}:
        return "business_day"
    if u in {"day", "days"}:
        return "day"
    if u in {"week", "weeks"}:
        return "week"
    if u in {"month", "months"}:
        return "month"
    if u in {"year", "years"}:
        return "year"
    if u in {"hour", "hours"}:
        return "hour"
    if u in {"dollar", "dollars"}:
        return "dollar"
    return u


def extract_numbers(text: str) -> list[tuple[str, str]]:
    """Extract (value, normalized_unit) pairs from text."""
    results: list[tuple[str, str]] = []
    for match in NUMBER_WITH_UNIT_RE.finditer(text):
        num = match.group("num")
        unit = _normalize_unit(match.group("currency"), match.group("unit"))
        results.append((num, unit))
    return results


def split_claims(text: str) -> list[str]:
    """Split an answer or reference text into clean, non-empty sentences/claims."""
    parts = CLAIM_SPLIT_RE.split(text.strip())
    claims: list[str] = []
    for part in parts:
        cleaned = part.strip(" \t\r\n-*•")
        if cleaned:
            claims.append(cleaned)
    return claims


def _best_reference_match(
    claim_tokens: set[str], ref_sentences: list[str]
) -> tuple[str | None, float, set[str]]:
    """Find the reference sentence with highest token overlap against the claim."""
    best_sentence: str | None = None
    best_score = 0.0
    best_ref_tokens: set[str] = set()

    if not claim_tokens:
        return None, 0.0, set()

    for sent in ref_sentences:
        ref_tokens = content_token_set(sent)
        if not ref_tokens:
            continue
        overlap = claim_tokens & ref_tokens
        if not overlap:
            continue
        # Coverage of the claim's content words is primary; Jaccard breaks ties.
        coverage = len(overlap) / len(claim_tokens)
        jaccard = len(overlap) / len(claim_tokens | ref_tokens)
        score = 0.8 * coverage + 0.2 * jaccard
        if score > best_score:
            best_score = score
            best_sentence = sent
            best_ref_tokens = ref_tokens

    return best_sentence, round(best_score, 3), best_ref_tokens


def _numeric_conflict(
    claim_nums: list[tuple[str, str]], ref_nums: list[tuple[str, str]]
) -> str | None:
    """Return a human-readable conflict description if claim numbers disagree with ref."""
    if not claim_nums or not ref_nums:
        return None
    ref_by_unit: dict[str, set[str]] = {}
    for val, unit in ref_nums:
        ref_by_unit.setdefault(unit, set()).add(val)

    for val, unit in claim_nums:
        if unit in ref_by_unit and val not in ref_by_unit[unit]:
            expected = ", ".join(sorted(ref_by_unit[unit]))
            label = unit.replace("_", " ")
            return f"Number mismatch for {label}: claim says {val}, reference says {expected}."
        # Handle "day" vs "business_day" conflict if both describe days.
        if unit == "day" and "business_day" in ref_by_unit and val not in ref_by_unit["business_day"]:
            expected = ", ".join(sorted(ref_by_unit["business_day"]))
            return f"Day count mismatch: claim says {val} days, reference says {expected} business days."
        if unit == "business_day" and "day" in ref_by_unit and val not in ref_by_unit["day"]:
            expected = ", ".join(sorted(ref_by_unit["day"]))
            return f"Day count mismatch: claim says {val} business days, reference says {expected} days."
    return None


def _has_fee_vs_free_conflict(claim: str, ref_sentence: str) -> bool:
    """Catch simple 'free' vs 'fee' / 'charge' contradictions."""
    claim_low = claim.lower()
    ref_low = ref_sentence.lower()
    claim_says_free = bool(re.search(r"\bfree\b", claim_low)) and not has_negation(claim_low)
    ref_has_fee = bool(re.search(r"\b(fee|charge|cost)\b", ref_low)) and not bool(
        re.search(r"\b(no|free|without)\s+(fee|charge|cost)\b", ref_low)
    )
    if claim_says_free and ref_has_fee:
        return True
    claim_has_fee = bool(re.search(r"\b(fee|charge)\b", claim_low)) and not has_negation(claim_low)
    ref_says_free = bool(re.search(r"\b(free|no\s+fee|no\s+charge)\b", ref_low))
    if claim_has_fee and ref_says_free:
        return True
    return False


def check_claim(
    claim: str,
    ref_sentences: list[str],
    all_ref_tokens: set[str],
    all_ref_numbers: list[tuple[str, str]],
) -> ClaimResult:
    """Evaluate a single claim against the reference document."""
    claim_tokens = content_token_set(claim)
    if not claim_tokens:
        return ClaimResult(
            claim=claim,
            verdict="UNSUPPORTED",
            reason="Claim contains no checkable content words.",
            matched_sentence=None,
            score=0.0,
        )

    best_sent, best_score, best_ref_tokens = _best_reference_match(claim_tokens, ref_sentences)

    if best_sent is None:
        return ClaimResult(
            claim=claim,
            verdict="UNSUPPORTED",
            reason="No overlapping terms found in the reference document.",
            matched_sentence=None,
            score=0.0,
            unsupported_terms=sorted(claim_tokens),
        )

    # Check coverage against both the best sentence and the whole document.
    overlap_best = claim_tokens & best_ref_tokens
    coverage_best = len(overlap_best) / len(claim_tokens)
    missing_from_doc = sorted(claim_tokens - all_ref_tokens)
    coverage_doc = len(claim_tokens & all_ref_tokens) / len(claim_tokens)

    # If very little overlaps, treat as unsupported / off-topic.
    if coverage_best < 0.35 and coverage_doc < 0.50:
        return ClaimResult(
            claim=claim,
            verdict="UNSUPPORTED",
            reason="Very low overlap with the reference document.",
            matched_sentence=best_sent,
            score=best_score,
            unsupported_terms=missing_from_doc,
        )

    # 1. Contradiction checks (numeric, fee/free, or negation flip on the same topic).
    claim_nums = extract_numbers(claim)
    ref_nums = extract_numbers(best_sent)
    num_conflict = _numeric_conflict(claim_nums, ref_nums)
    if num_conflict:
        return ClaimResult(
            claim=claim,
            verdict="CONTRADICTS",
            reason=num_conflict,
            matched_sentence=best_sent,
            score=best_score,
            unsupported_terms=missing_from_doc,
        )

    if coverage_best >= 0.40 and _has_fee_vs_free_conflict(claim, best_sent):
        return ClaimResult(
            claim=claim,
            verdict="CONTRADICTS",
            reason="Claim disagrees with the reference on whether a fee applies.",
            matched_sentence=best_sent,
            score=best_score,
            unsupported_terms=missing_from_doc,
        )

    claim_neg = has_negation(claim)
    ref_neg = has_negation(best_sent)
    if claim_neg != ref_neg and coverage_best >= 0.45:
        return ClaimResult(
            claim=claim,
            verdict="CONTRADICTS",
            reason=(
                "Negation mismatch: claim polarity conflicts with the matched "
                "reference sentence."
            ),
            matched_sentence=best_sent,
            score=best_score,
            unsupported_terms=missing_from_doc,
        )

    # 2. Check for ungrounded numbers not present anywhere in the reference.
    ref_num_set = set(all_ref_numbers)
    ungrounded_nums = [n for n in claim_nums if n not in ref_num_set]
    if ungrounded_nums:
        details = ", ".join(f"{val} {unit.replace('_', ' ')}" for val, unit in ungrounded_nums)
        return ClaimResult(
            claim=claim,
            verdict="PARTIALLY_SUPPORTED",
            reason=f"Topic matches, but claim adds ungrounded figure(s): {details}.",
            matched_sentence=best_sent,
            score=best_score,
            unsupported_terms=missing_from_doc,
        )

    # 3. Full support vs partial support.
    if coverage_best >= 0.65 and not missing_from_doc:
        return ClaimResult(
            claim=claim,
            verdict="SUPPORTED",
            reason="Claim terms, numbers, and polarity match the reference sentence.",
            matched_sentence=best_sent,
            score=best_score,
        )

    if coverage_doc >= 0.80 and len(missing_from_doc) <= 1 and claim_neg == ref_neg:
        if not missing_from_doc:
            return ClaimResult(
                claim=claim,
                verdict="SUPPORTED",
                reason="All claim terms, numbers, and polarity are supported by the reference.",
                matched_sentence=best_sent,
                score=best_score,
            )

    if coverage_best >= 0.35 or coverage_doc >= 0.50:
        extra = ", ".join(missing_from_doc) if missing_from_doc else "extra qualifier"
        return ClaimResult(
            claim=claim,
            verdict="PARTIALLY_SUPPORTED",
            reason=f"Partially grounded, but adds terms not in the reference: {extra}.",
            matched_sentence=best_sent,
            score=best_score,
            unsupported_terms=missing_from_doc,
        )

    return ClaimResult(
        claim=claim,
        verdict="UNSUPPORTED",
        reason="Insufficient support in the reference document.",
        matched_sentence=best_sent,
        score=best_score,
        unsupported_terms=missing_from_doc,
    )


def check_required_facts(
    answer: str, required_facts: Sequence[str]
) -> list[MissingFact]:
    """Flag required facts that are missing or contradicted in the answer."""
    answer_sentences = split_claims(answer)
    missing: list[MissingFact] = []

    for fact in required_facts:
        fact_tokens = content_token_set(fact)
        if not fact_tokens:
            continue
        fact_neg = has_negation(fact)
        fact_nums = set(extract_numbers(fact))

        best_sent, _, best_ans_tokens = _best_reference_match(fact_tokens, answer_sentences)
        if best_sent is None:
            missing.append(MissingFact(fact=fact, reason="Not mentioned in the answer."))
            continue

        coverage = len(fact_tokens & best_ans_tokens) / len(fact_tokens)
        ans_nums = set(extract_numbers(best_sent))
        nums_ok = fact_nums.issubset(ans_nums)
        polarity_ok = has_negation(best_sent) == fact_neg

        if coverage < 0.60:
            missing.append(
                MissingFact(
                    fact=fact,
                    reason=f"Only partially covered ({coverage:.0%} key-term match).",
                )
            )
        elif not nums_ok:
            missing.append(
                MissingFact(
                    fact=fact,
                    reason="Expected number or timeframe is missing from the answer.",
                )
            )
        elif not polarity_ok:
            missing.append(
                MissingFact(
                    fact=fact,
                    reason="Answer flips the negation/condition of this required fact.",
                )
            )

    return missing


def check_answer(
    reference: str,
    answer: str,
    required_facts: Sequence[str] | None = None,
) -> CheckResult:
    """Check an AI answer against a reference document and return per-claim verdicts."""
    ref_sentences = split_claims(reference)
    answer_claims = split_claims(answer)
    all_ref_tokens = content_token_set(reference)
    all_ref_numbers = extract_numbers(reference)

    if not answer_claims:
        missing = check_required_facts("", required_facts) if required_facts else []
        return CheckResult(
            overall_verdict="UNSUPPORTED",
            claims=[],
            missing_required_facts=missing,
        )

    results = [
        check_claim(claim, ref_sentences, all_ref_tokens, all_ref_numbers)
        for claim in answer_claims
    ]

    verdicts = {r.verdict for r in results}
    if "CONTRADICTS" in verdicts:
        overall = "CONTRADICTS"
    elif verdicts == {"SUPPORTED"}:
        overall = "SUPPORTED"
    elif verdicts == {"UNSUPPORTED"}:
        overall = "UNSUPPORTED"
    else:
        overall = "PARTIALLY_SUPPORTED"

    missing = check_required_facts(answer, required_facts) if required_facts else []
    return CheckResult(
        overall_verdict=overall,
        claims=results,
        missing_required_facts=missing,
    )


def format_report(title: str | None, result: CheckResult) -> str:
    """Render a readable CLI report."""
    lines: list[str] = []
    if title:
        lines.append(f"=== {title} ===")
    lines.append(f"Overall verdict: {result.overall_verdict}")
    lines.append("Claims:")
    for idx, item in enumerate(result.claims, start=1):
        lines.append(f"  {idx}. [{item.verdict}] {item.claim}")
        lines.append(f"     Reason: {item.reason}")
        if item.matched_sentence:
            lines.append(f"     Matched ref: {item.matched_sentence}")
    if not result.claims:
        lines.append("  (no claims found in answer)")
    if result.missing_required_facts:
        lines.append("Missing required facts:")
        for missing in result.missing_required_facts:
            lines.append(f"  - [MISSING] {missing.fact} ({missing.reason})")
    return "\n".join(lines)


def _read_arg(value: str | None, file_path: str | None, label: str) -> str:
    if file_path:
        return Path(file_path).read_text(encoding="utf-8")
    if value is not None:
        return value
    raise ValueError(f"Missing required {label}. Provide text or a file path.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check whether an AI answer is grounded in a reference document."
    )
    parser.add_argument("--ref", help="Reference document text.")
    parser.add_argument("--ref-file", help="Path to a text file containing the reference document.")
    parser.add_argument("--answer", help="AI answer text to check.")
    parser.add_argument("--answer-file", help="Path to a text file containing the AI answer.")
    parser.add_argument(
        "--required",
        action="append",
        default=[],
        help="Required fact that must appear in the answer (repeatable).",
    )
    parser.add_argument("--json", action="store_true", help="Output result as JSON.")
    args = parser.parse_args(argv)

    # Default one-command run: execute all built-in example cases.
    if not any([args.ref, args.ref_file, args.answer, args.answer_file]):
        from examples import EXAMPLES

        if args.json:
            payload = [
                {
                    "name": ex["name"],
                    "expected": ex["expected_verdict"],
                    "result": check_answer(
                        ex["reference"], ex["answer"], ex.get("required_facts")
                    ).to_dict(),
                }
                for ex in EXAMPLES
            ]
            print(json.dumps(payload, indent=2))
            return 0

        for idx, ex in enumerate(EXAMPLES):
            result = check_answer(
                ex["reference"], ex["answer"], ex.get("required_facts")
            )
            title = f"{ex['name']} (expected: {ex['expected_verdict']})"
            if idx > 0:
                print()
            print(format_report(title, result))
        return 0

    try:
        reference = _read_arg(args.ref, args.ref_file, "reference")
        answer = _read_arg(args.answer, args.answer_file, "answer")
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    result = check_answer(reference, answer, args.required or None)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(format_report(None, result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
