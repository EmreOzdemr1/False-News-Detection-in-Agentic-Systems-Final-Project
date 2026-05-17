"""Manual test runner for the Chercheur agent.

Run from project root:
    python tests/test_chercheur.py
"""
import tests._path  # noqa: F401

from state import PipelineState, Claim
from agents.chercheur import chercheur


def main() -> None:
    test_state: PipelineState = {
        "input_type": "claim_text",
        "claims": [
            Claim(id=1, text="Mel Gibson exposed a sex cult in Congress in April 2026.", language="en"),
            Claim(id=2, text="Jaden McDaniels scored 23 points for the Minnesota Timberwolves in a recent NBA playoff game.", language="en"),
        ],
    }

    print("\n" + "="*70)
    print("Testing Chercheur with 2 claims")
    print("="*70)
    result = chercheur(test_state)

    print(f"\nTotal evidence: {len(result.get('evidence', []))}")
    for ev in result.get("evidence", []):
        print(f"\n  Claim {ev['claim_id']}: {ev['source_domain']} (score={ev['relevance_score']:.2f})")
        print(f"    Title: {ev['source_title'][:80]}")
        print(f"    Snippet: {ev['snippet'][:150]}...")

    if result.get("errors"):
        print(f"\nERRORS: {result['errors']}")


if __name__ == "__main__":
    main()
