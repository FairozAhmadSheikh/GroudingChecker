"""Unit tests for the Grounded or Not checker."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

from checker import check_answer
from examples import EXAMPLES, POLICY_REFERENCE


class TestGroundedOrNot(unittest.TestCase):
    def test_all_example_cases_match_expected_verdict(self) -> None:
        for example in EXAMPLES:
            with self.subTest(case=example["name"]):
                result = check_answer(
                    example["reference"],
                    example["answer"],
                    example.get("required_facts"),
                )
                self.assertEqual(result.overall_verdict, example["expected_verdict"])

    def test_partial_case_splits_supported_and_extra_claims(self) -> None:
        example = EXAMPLES[2]
        result = check_answer(
            example["reference"],
            example["answer"],
            example["required_facts"],
        )
        verdicts = [c.verdict for c in result.claims]
        self.assertEqual(verdicts[0], "SUPPORTED")
        self.assertIn(verdicts[1], {"PARTIALLY_SUPPORTED", "UNSUPPORTED"})
        # Required fact about 5 business days was omitted.
        missing_texts = [m.fact for m in result.missing_required_facts]
        self.assertTrue(any("5 business days" in text for text in missing_texts))

    def test_contradiction_catches_negation_and_number_mismatch(self) -> None:
        example = EXAMPLES[3]
        result = check_answer(
            example["reference"],
            example["answer"],
            example["required_facts"],
        )
        verdicts = [c.verdict for c in result.claims]
        self.assertEqual(verdicts, ["CONTRADICTS", "CONTRADICTS"])
        self.assertEqual(len(result.missing_required_facts), 1)

    def test_empty_answer_is_unsupported(self) -> None:
        result = check_answer(
            POLICY_REFERENCE,
            "   ",
            required_facts=["Refunds are processed within 5 business days."],
        )
        self.assertEqual(result.overall_verdict, "UNSUPPORTED")
        self.assertEqual(result.claims, [])
        self.assertEqual(len(result.missing_required_facts), 1)

    def test_fee_vs_free_contradiction(self) -> None:
        result = check_answer(
            POLICY_REFERENCE,
            "Opened electronics have free returns with no restocking fee.",
        )
        # Note: 'no restocking fee' triggers negation conflict against the $5 fee sentence.
        self.assertEqual(result.overall_verdict, "CONTRADICTS")

    def test_cli_json_output(self) -> None:
        script = Path(__file__).parent / "checker.py"
        proc = subprocess.run(
            [
                sys.executable,
                str(script),
                "--ref",
                POLICY_REFERENCE,
                "--answer",
                "Digital gift cards are not refundable.",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertEqual(data["overall_verdict"], "SUPPORTED")
        self.assertEqual(len(data["claims"]), 1)


if __name__ == "__main__":
    unittest.main()
