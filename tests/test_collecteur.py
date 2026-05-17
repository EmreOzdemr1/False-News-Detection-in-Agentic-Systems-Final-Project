"""Manual test runner for the Collecteur agent.

Run from project root:
    python tests/test_collecteur.py
"""
import tests._path  # noqa: F401

from state import PipelineState
from agents.collecteur import collecteur


TEST_URLS = [
    "https://www.bbc.com/news/articles/cqlpvl3wx4qo",
    "https://apnews.com/article/nba-playoffs-timberwolves-536321c4c559d32c75011398db096d65",
    "https://theonion.com/pentagon-develops-tactical-zoot-suit/",
]


def main() -> None:
    for url in TEST_URLS:
        print(f"\n{'='*70}")
        print(f"Testing: {url}")
        print('='*70)
        state: PipelineState = {"input_type": "url", "url": url}
        result = collecteur(state)
        if result.get("article_text"):
            print(f"  Preview: {result['article_text'][:300]}...")
        if result.get("errors"):
            print(f"  ERRORS: {result['errors']}")


if __name__ == "__main__":
    main()
