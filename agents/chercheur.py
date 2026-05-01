"""
Chercheur Agent: Searches the web for evidence about each claim.

Uses Tavily Search API. For each claim, fetches up to 5 relevant sources
with snippets and relevance scores.
"""
import os
import time
from typing import List
from urllib.parse import urlparse

from dotenv import load_dotenv
from tavily import TavilyClient

from state import PipelineState, Evidence

load_dotenv()

_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

MAX_RESULTS_PER_CLAIM = 5
SEARCH_DEPTH = "basic"  # "basic" or "advanced"; advanced costs more credits
SLEEP_BETWEEN_QUERIES = 0.3  # seconds, to avoid rate limits


def _build_query(claim_text: str, language: str) -> str:
    """
    Build a search query from a claim.
    Keep it short and focused — Tavily works better with concise queries.
    """
    # Truncate very long claims; Tavily prefers <400 chars
    if len(claim_text) > 300:
        claim_text = claim_text[:300]
    return claim_text


def _search_one_claim(claim_text: str, language: str) -> List[Evidence]:
    """Search Tavily for evidence about a single claim."""
    query = _build_query(claim_text, language)

    try:
        response = _client.search(
            query=query,
            search_depth=SEARCH_DEPTH,
            max_results=MAX_RESULTS_PER_CLAIM,
            include_answer=False,
        )
    except Exception as e:
        print(f"    [Chercheur] Tavily search failed for claim: {e}")
        return []

    results = response.get("results", [])
    evidence_list: List[Evidence] = []

    for r in results:
        url = r.get("url", "")
        domain = urlparse(url).netloc.replace("www.", "") if url else ""
        evidence_list.append(Evidence(
            claim_id=0,  # filled by caller
            source_url=url,
            source_title=r.get("title", ""),
            source_domain=domain,
            snippet=r.get("content", "")[:1000],
            relevance_score=float(r.get("score", 0.0)),
        ))

    return evidence_list


def chercheur(state: PipelineState) -> PipelineState:
    """Main Chercheur node function."""
    start = time.time()

    claims = state.get("claims", [])
    errors = list(state.get("errors", []))

    if not claims:
        errors.append("Chercheur: no claims to research")
        return {
            **state,
            "evidence": [],
            "errors": errors,
            "timings": {**state.get("timings", {}), "chercheur": time.time() - start},
        }

    print(f"  [Chercheur] Searching evidence for {len(claims)} claims...")

    all_evidence: List[Evidence] = []
    for claim in claims:
        claim_id = claim["id"]
        claim_text = claim["text"]
        language = claim.get("language", "en")

        evidence_for_claim = _search_one_claim(claim_text, language)

        # Tag each piece of evidence with the claim_id
        for ev in evidence_for_claim:
            ev["claim_id"] = claim_id

        all_evidence.extend(evidence_for_claim)
        print(f"    Claim {claim_id}: found {len(evidence_for_claim)} sources")

        time.sleep(SLEEP_BETWEEN_QUERIES)

    print(f"  [Chercheur] OK. Total evidence pieces: {len(all_evidence)}")

    return {
        **state,
        "evidence": all_evidence,
        "errors": errors,
        "timings": {**state.get("timings", {}), "chercheur": time.time() - start},
    }


# Manual test runner
if __name__ == "__main__":
    from state import Claim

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