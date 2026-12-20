# Grounded or Not

A small, zero-dependency Python checker that evaluates whether an AI support assistant's answer is grounded in a reference policy document.

For each claim in the answer, it returns a verdict:
- `SUPPORTED` — terms, numbers, and polarity match the reference document
- `PARTIALLY_SUPPORTED` — matches a policy topic, but adds ungrounded terms or figures
- `CONTRADICTS` — disagrees with the reference on a negation, fee, or number/timeframe
- `UNSUPPORTED` — low or no overlap with the reference (including off-topic answers)

It also supports an optional stretch check that flags **required facts** omitted from the answer.

## Quick Start (One Command)

Requires only Python 3.10+ (standard library only, no paid APIs or installs).

Run all 5 built-in example cases:
```bash
python3 checker.py
```

Run the unit tests:
```bash
python3 -m unittest -v
```

Check your own reference and answer from the CLI:
```bash
python3 checker.py \
  --ref "Unopened items may be returned within 30 days." \
  --answer "You can return unopened items within 60 days." \
  --required "Unopened items may be returned within 30 days." \
  --json
```

## Files

- `checker.py` — Claim splitter, token/number/negation extractor, verdict engine, omission checker, and CLI.
- `examples.py` — Five hand-written support-policy cases:
  1. Supported
  2. Unsupported
  3. Partially supported (in between)
  4. Contradicts reference (stretch)
  5. Off topic (stretch)
- `test_checker.py` — Unit tests covering all five cases, per-claim verdicts, omissions, empty input, fee-vs-free conflict, and CLI JSON output.

## How It Works

1. Splits both the reference text and the answer into sentences/claims (on `.`, `!`, `?`, `;`, and newlines).
2. Normalizes common policy negations (e.g., `non-refundable` → `not refundable`, `can't` → `cannot`) and applies a light suffix stemmer while removing stopwords.
3. Matches each claim to the single best reference sentence using claim-term coverage (`0.8 * coverage + 0.2 * jaccard`).
4. Runs contradiction checks before scoring support:
   - Numeric/unit mismatch (e.g., `60 days` vs `30 days`, or `day` vs `business day`)
   - Fee vs. free conflict
   - Polarity/negation flip on the same topic
5. Flags ungrounded figures and extra terms not present in the reference as `PARTIALLY_SUPPORTED`, and low-overlap claims as `UNSUPPORTED`.
6. Optionally checks each `required_fact` against the answer sentences to catch omissions or flipped conditions.

## Where This Checker Gets It Wrong

Because it is purely deterministic and lexical (no embeddings or LLM judge), it has predictable failure modes:

- **Paraphrases and synonyms:** `"Money back in a week"` will likely be marked unsupported or partially supported against `"Refunds are processed within 5 business days"` even though the meaning is close.
- **Compound sentences:** A sentence like `"Returns are free for 30 days and we include a free sticker"` mixes a grounded claim and an ungrounded claim; sentence-level splitting blends them into one verdict instead of splitting clauses.
- **Subtle scope/condition drops:** Dropping a qualifier like `"unopened"` (`"You can return items within 30 days"`) still has high token overlap, so the checker can mistakenly call it `SUPPORTED`.
- **Cross-sentence reasoning:** If a single claim combines facts from two different reference sentences, comparing mainly against the single best sentence can under-score or miss a conflict.

## One Thing I'd Change With More Time

I would split compound claims into atomic propositions before scoring and pair the fast deterministic checks (numbers, units, negations) with a semantic/NLI entailment check (e.g., a small local cross-encoder) to handle paraphrases and dropped qualifiers accurately.
