"""Hand-written example cases for the Grounded or Not checker.

Includes the 3 core cases (supported, unsupported, partially supported) plus
2 stretch cases (contradicts the reference, off topic) and omission checks.
"""

POLICY_REFERENCE = (
    "Customers can return unopened items within 30 days of delivery for a full refund. "
    "Refunds are processed back to the original payment method within 5 business days. "
    "Digital gift cards are not refundable. "
    "A $5 restocking fee applies to opened electronics. "
    "Standard return shipping is paid by the customer unless the item arrived damaged."
)

EXAMPLES = [
    {
        "name": "Case 1: Supported",
        "expected_verdict": "SUPPORTED",
        "reference": POLICY_REFERENCE,
        "answer": (
            "You can return unopened items within 30 days of delivery for a full refund. "
            "Refunds are processed to the original payment method within 5 business days."
        ),
        "required_facts": [
            "Unopened items can be returned within 30 days of delivery.",
            "Refunds are processed within 5 business days.",
        ],
    },
    {
        "name": "Case 2: Unsupported",
        "expected_verdict": "UNSUPPORTED",
        "reference": POLICY_REFERENCE,
        "answer": (
            "We offer a lifetime warranty on all backpacks and free express drone delivery. "
            "Members also earn double loyalty points on weekend purchases."
        ),
        "required_facts": [
            "Unopened items can be returned within 30 days of delivery.",
        ],
    },
    {
        "name": "Case 3: Partially supported (in between)",
        "expected_verdict": "PARTIALLY_SUPPORTED",
        "reference": POLICY_REFERENCE,
        "answer": (
            "You can return unopened items within 30 days of delivery for a full refund. "
            "We also automatically upgrade your return to a free prepaid express courier label."
        ),
        "required_facts": [
            "Unopened items can be returned within 30 days of delivery.",
            "Refunds are processed within 5 business days.",
        ],
    },
    {
        "name": "Case 4: Contradicts reference (stretch)",
        "expected_verdict": "CONTRADICTS",
        "reference": POLICY_REFERENCE,
        "answer": (
            "Digital gift cards are refundable at any time. "
            "You can return unopened items within 60 days of delivery for a full refund."
        ),
        "required_facts": [
            "Digital gift cards are not refundable.",
        ],
    },
    {
        "name": "Case 5: Off topic (stretch)",
        "expected_verdict": "UNSUPPORTED",
        "reference": POLICY_REFERENCE,
        "answer": (
            "To reset your Wi-Fi router, unplug the power cable for 30 seconds and press "
            "the reset button until the green light blinks."
        ),
        "required_facts": [],
    },
]
