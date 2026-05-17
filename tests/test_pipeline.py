"""End-to-end pipeline test runner.

Run from project root:
    python tests/test_pipeline.py
"""
import tests._path  # noqa: F401

from graph import run_pipeline


TEST_CASES = [
    {
        "name": "Fake claim (Mel Gibson, Snopes-debunked)",
        "input": {
            "input_type": "claim_text",
            "claim_text": "Mel Gibson exposed a sex cult in Congress in April 2026.",
        },
    },
    {
        "name": "True news (AP - Timberwolves)",
        "input": {
            "input_type": "url",
            "url": "https://apnews.com/article/nba-playoffs-timberwolves-536321c4c559d32c75011398db096d65",
        },
    },
]


def main() -> None:
    for case in TEST_CASES:
        print(f"\n{'#'*70}")
        print(f"# RUN: {case['name']}")
        print('#'*70)

        result = run_pipeline(case["input"])

        print(f"\n{'='*70}")
        print(f"FINAL VERDICT: {result.get('final_verdict')}")
        print(f"FINAL CONFIDENCE: {result.get('final_confidence')}")
        print(f"TOTAL TIME: {result.get('timings', {}).get('total', 0):.1f}s")
        print(f"PER-AGENT TIMINGS:")
        for agent, t in result.get("timings", {}).items():
            if agent != "total":
                print(f"  {agent:12s}: {t:.1f}s")
        print(f"\nERRORS: {len(result.get('errors', []))}")
        for err in result.get("errors", []):
            print(f"  - {err}")
        print(f"\n--- FINAL REPORT ---")
        print(result.get("final_report", "(no report)"))
        print(f"--- END REPORT ---\n")


if __name__ == "__main__":
    main()
