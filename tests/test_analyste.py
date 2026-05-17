"""Manual test runner for the Analyste agent.

Run from project root:
    python tests/test_analyste.py
"""
import tests._path  # noqa: F401

from state import PipelineState, Claim, Evidence
from agents.analyste import analyste


def main() -> None:
    test_state: PipelineState = {
        "input_type": "claim_text",
        "claims": [
            Claim(id=1, text="Mel Gibson exposed a sex cult in Congress in April 2026.", language="en"),
        ],
        "evidence": [
            Evidence(
                claim_id=1,
                source_url="https://www.snopes.com/fact-check/mel-gibson-sex-cult/",
                source_title="Did Mel Gibson expose massive sex cult in Congress? Not so fast",
                source_domain="snopes.com",
                snippet="The claim that actor Mel Gibson exposed a sex cult in Congress is FALSE. There is no record of any such event.",
                relevance_score=1.0,
            ),
            Evidence(
                claim_id=1,
                source_url="https://instagram.com/p/abc123",
                source_title="Mel Gibson Exposes Democrat Sex Cult in Congress",
                source_domain="instagram.com",
                snippet="Mel Gibson Exposes Democrat Sex Cult in Congress – Swalwell Was Only the Tip of the Iceberg",
                relevance_score=1.0,
            ),
            Evidence(
                claim_id=1,
                source_url="https://facebook.com/posts/xyz",
                source_title="Mel Gibson just exposed the unthinkable",
                source_domain="facebook.com",
                snippet="Gibson has come forward with explosive claims that a powerful cabal of top Democrat politicians in Congress is running a full blown sex cult.",
                relevance_score=1.0,
            ),
        ],
    }

    print("\n" + "="*70)
    print("Testing Analyste with Mel Gibson claim (1 fact-checker + 2 social media)")
    print("="*70)
    result = analyste(test_state)

    for v in result.get("verdicts", []):
        print(f"\nClaim {v['claim_id']}: {v['claim_text']}")
        print(f"  Verdict:    {v['verdict']}")
        print(f"  Confidence: {v['confidence']:.2f}")
        print(f"  Reasoning:  {v['reasoning']}")
        print(f"  Sources used: {len(v['sources_used'])}")


if __name__ == "__main__":
    main()
