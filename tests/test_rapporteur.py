"""Manual test runner for the Rapporteur agent.

Run from project root:
    python tests/test_rapporteur.py
"""
import tests._path  # noqa: F401

from state import PipelineState, Verdict, Metadata
from agents.rapporteur import rapporteur


def main() -> None:
    test_state: PipelineState = {
        "input_type": "url",
        "metadata": Metadata(
            title="Did Mel Gibson expose massive sex cult in Congress?",
            authors=[],
            publish_date=None,
            source_domain="snopes.com",
            language="en",
        ),
        "verdicts": [
            Verdict(
                claim_id=1,
                claim_text="Mel Gibson exposed a sex cult in Congress in April 2026.",
                verdict="faux",
                confidence=1.0,
                reasoning="Snopes, an authoritative fact-checker, explicitly debunks this claim. The other supporting sources are all social media posts.",
                sources_used=[
                    "https://www.snopes.com/fact-check/mel-gibson-sex-cult/",
                ],
            ),
        ],
    }

    print("\n" + "="*70)
    print("Testing Rapporteur with 1 verdict (Mel Gibson, faux)")
    print("="*70)
    result = rapporteur(test_state)

    print(f"\nFinal verdict:     {result.get('final_verdict')}")
    print(f"Final confidence:  {result.get('final_confidence')}")
    print(f"\n--- FINAL REPORT ---\n")
    print(result.get("final_report"))
    print("\n--- END REPORT ---")

    if result.get("errors"):
        print(f"\nERRORS: {result['errors']}")


if __name__ == "__main__":
    main()
