"""
Analyste Agent: Evaluates claim veracity based on collected evidence.

For each claim, examines all evidence pieces, weighs source credibility,
and produces a verdict with confidence and reasoning.

Critical design choice: this agent EXPLICITLY weights source types differently.
Fact-checkers > mainstream media > academic/gov >> social media > blogs/anonymous.
"""
import os
import json
import time
import re
from typing import List, Dict

from dotenv import load_dotenv
from google import genai
from google.genai import types

from state import PipelineState, Verdict, Evidence

load_dotenv()

_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
_MODEL = "gemini-2.5-flash"


# Source credibility tiers (higher = more reliable)
FACT_CHECKERS = {
    "snopes.com", "politifact.com", "factcheck.org", "factuel.afp.com",
    "fullfact.org", "leadstories.com", "reuters.com",
    "apnews.com", "checkyourfact.com", "factcheck.afp.com",
}
MAINSTREAM_MEDIA = {
    "bbc.com", "bbc.co.uk", "nytimes.com", "washingtonpost.com", "theguardian.com",
    "wsj.com", "ft.com", "bloomberg.com", "lemonde.fr", "lefigaro.fr",
    "cnn.com", "cbsnews.com", "nbcnews.com", "abcnews.go.com", "npr.org",
    "economist.com", "aljazeera.com", "dw.com", "france24.com",
}
ACADEMIC_GOV = {
    "nih.gov", "cdc.gov", "who.int", "europa.eu", "un.org",
    "nature.com", "science.org", "thelancet.com", "nejm.org", "pubmed.ncbi.nlm.nih.gov",
    "wikipedia.org", "en.wikipedia.org",
}
SOCIAL_MEDIA = {
    "facebook.com", "instagram.com", "twitter.com", "x.com",
    "tiktok.com", "youtube.com", "reddit.com", "telegram.org", "t.me",
}


def _classify_source(domain: str) -> str:
    """Return one of: fact_checker, mainstream, academic_gov, social_media, other."""
    d = domain.lower().replace("www.", "")
    if d in FACT_CHECKERS or any(d.endswith("." + x) for x in FACT_CHECKERS):
        return "fact_checker"
    if d in MAINSTREAM_MEDIA or any(d.endswith("." + x) for x in MAINSTREAM_MEDIA):
        return "mainstream"
    if d in ACADEMIC_GOV or d.endswith(".gov") or d.endswith(".edu"):
        return "academic_gov"
    if d in SOCIAL_MEDIA or any(d.endswith("." + x) for x in SOCIAL_MEDIA):
        return "social_media"
    return "other"


SYSTEM_PROMPT = """You are an expert fact-checker evaluating a single factual claim against collected evidence.

You will receive:
1. A CLAIM to evaluate
2. A list of EVIDENCE pieces (each with source domain, source type, title, and snippet)

YOUR TASK: Produce a verdict using chain-of-thought reasoning.

CRITICAL SOURCE WEIGHTING RULES:
- "fact_checker" sources (Snopes, PolitiFact, AFP Factuel, etc.) are AUTHORITATIVE. If a fact-checker contradicts the claim, the claim is very likely false REGARDLESS of how many social media posts support it.
- "mainstream" media sources (BBC, Reuters, AP, NYT, etc.) are HIGHLY RELIABLE for confirming events.
- "academic_gov" sources are HIGHLY RELIABLE for scientific or official information.
- "social_media" sources (Facebook, Instagram, YouTube, TikTok, Reddit) are LOW RELIABILITY. They reflect what people are saying, not what is true. A claim being widely shared on social media is NOT evidence it is true.
- "other" sources require case-by-case judgment based on the snippet content.

REASONING PROCESS (be explicit about this):
1. Restate the claim
2. Identify which evidence pieces SUPPORT the claim and which CONTRADICT it
3. Note the source type of each piece
4. If fact-checkers contradict but social media supports → claim is likely FALSE
5. If mainstream media confirms → claim is likely TRUE
6. If evidence is mixed or all low-quality → INCERTAIN
7. State the verdict and confidence

VERDICT CATEGORIES (use exactly one):
- "vrai": strong evidence the claim is true (multiple credible sources confirm)
- "probablement_vrai": some credible evidence supports, but not conclusive
- "incertain": evidence insufficient or conflicting
- "probablement_faux": some credible evidence contradicts, but not conclusive
- "faux": strong evidence the claim is false (fact-checkers debunk it, or it contradicts mainstream consensus)

OUTPUT FORMAT (strict JSON, no other text):
{
  "verdict": "<one of the 5 categories>",
  "confidence": <float 0.0-1.0>,
  "reasoning": "<2-4 sentences explaining the chain of thought>",
  "sources_used": ["<url1>", "<url2>", ...]
}
"""


def _build_evidence_prompt(claim_text: str, evidence_list: List[Evidence]) -> str:
    """Build the user message for Gemini."""
    lines = [f"CLAIM: {claim_text}\n", "EVIDENCE:"]
    for i, ev in enumerate(evidence_list, 1):
        source_type = _classify_source(ev["source_domain"])
        lines.append(
            f"\n[{i}] Source: {ev['source_domain']} (type: {source_type})\n"
            f"    URL: {ev['source_url']}\n"
            f"    Title: {ev['source_title']}\n"
            f"    Snippet: {ev['snippet'][:500]}"
        )
    lines.append("\n\nProduce your verdict as JSON.")
    return "\n".join(lines)


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _evaluate_claim(claim_text: str, evidence_list: List[Evidence]) -> Dict:
    """Call Gemini to evaluate one claim."""
    if not evidence_list:
        return {
            "verdict": "incertain",
            "confidence": 0.0,
            "reasoning": "Aucune preuve disponible pour évaluer cette affirmation.",
            "sources_used": [],
        }

    user_message = _build_evidence_prompt(claim_text, evidence_list)
    response = _client.models.generate_content(
        model=_MODEL,
        contents=user_message,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.1,
            response_mime_type="application/json",
        ),
    )
    cleaned = _strip_code_fences(response.text)
    return json.loads(cleaned)


def analyste(state: PipelineState) -> PipelineState:
    """Main Analyste node function."""
    start = time.time()

    claims = state.get("claims", [])
    evidence = state.get("evidence", [])
    errors = list(state.get("errors", []))

    if not claims:
        errors.append("Analyste: no claims to evaluate")
        return {
            **state,
            "verdicts": [],
            "errors": errors,
            "timings": {**state.get("timings", {}), "analyste": time.time() - start},
        }

    print(f"  [Analyste] Evaluating {len(claims)} claims...")

    verdicts: List[Verdict] = []
    valid_categories = {"vrai", "probablement_vrai", "incertain", "probablement_faux", "faux"}

    for claim in claims:
        claim_id = claim["id"]
        claim_text = claim["text"]
        claim_evidence = [ev for ev in evidence if ev["claim_id"] == claim_id]

        try:
            result = _evaluate_claim(claim_text, claim_evidence)
            verdict_str = result.get("verdict", "incertain")
            if verdict_str not in valid_categories:
                verdict_str = "incertain"

            verdicts.append(Verdict(
                claim_id=claim_id,
                claim_text=claim_text,
                verdict=verdict_str,
                confidence=float(result.get("confidence", 0.0)),
                reasoning=result.get("reasoning", ""),
                sources_used=result.get("sources_used", []),
            ))
            print(f"    Claim {claim_id}: {verdict_str} (conf={result.get('confidence', 0):.2f})")
        except Exception as e:
            errors.append(f"Analyste error on claim {claim_id}: {e}")
            print(f"    Claim {claim_id}: FAILED - {e}")
            verdicts.append(Verdict(
                claim_id=claim_id,
                claim_text=claim_text,
                verdict="incertain",
                confidence=0.0,
                reasoning=f"Évaluation échouée: {e}",
                sources_used=[],
            ))

    print(f"  [Analyste] OK. Produced {len(verdicts)} verdicts.")

    return {
        **state,
        "verdicts": verdicts,
        "errors": errors,
        "timings": {**state.get("timings", {}), "analyste": time.time() - start},
    }


# Manual test runner
if __name__ == "__main__":
    from state import Claim, Evidence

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
                snippet="The claim that actor Mel Gibson exposed a sex cult in Congress is FALSE. There is no record of any such event. The story originated from a satirical or fabricated post that was widely shared on social media.",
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