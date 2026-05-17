"""Manual test runner for the Extracteur agent.

Run from project root:
    python tests/test_extracteur.py
"""
import tests._path  # noqa: F401

from agents.extracteur import extracteur


TEST_CASES = [
    {
        "name": "Direct claim (Snopes-style)",
        "state": {
            "input_type": "claim_text",
            "claim_text": "Mel Gibson exposed a sex cult in Congress in April 2026.",
            "article_text": "Mel Gibson exposed a sex cult in Congress in April 2026.",
        },
    },
    {
        "name": "AP News article (Timberwolves)",
        "state": {
            "input_type": "url",
            "article_text": (
                "MINNEAPOLIS (AP) — The Minnesota Timberwolves had plenty of lulls during "
                "the regular season, seemingly coasting at times before turning it on when "
                "they needed to most. Jaden McDaniels scored 23 points and the Timberwolves "
                "advanced past the defending champion Denver Nuggets in seven games on "
                "Sunday. Anthony Edwards added 16 points despite a sprained ankle. "
                "Minnesota will face the Oklahoma City Thunder in the Western Conference Finals."
            ),
        },
    },
]


def main() -> None:
    for case in TEST_CASES:
        print(f"\n{'='*70}")
        print(f"Testing: {case['name']}")
        print('='*70)
        result = extracteur(case["state"])
        if result.get("errors"):
            print(f"  ERRORS: {result['errors']}")


if __name__ == "__main__":
    main()
