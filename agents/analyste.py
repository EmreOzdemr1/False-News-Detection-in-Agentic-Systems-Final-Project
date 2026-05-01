"""
Analyste Agent: Evaluates claim veracity based on collected evidence.

Uses Groq (Llama 3.3 70B) for evidence-based reasoning.
Critical design choice: explicit source weighting.
Fact-checkers > mainstream media > academic/gov >> social media > blogs.
"""
import os
import json
import time
import re
from typing import List, Dict

from dotenv import load_dotenv
from groq import Groq

from state import PipelineState, Verdict, Evidence, Claim

load_dotenv()

_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
_MODEL = "llama-3.3-70b-versatile"


# Source credibility tiers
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
- "social_media" sources (Facebook, Instagram, YouTube, TikTok, Reddit) are LOW RELIABILITY. They reflect what people are saying, not what is true.
- "other" sources require case-by-case judgment based on snippet content.

REASONING PROCESS:
1. Restate the claim
2. Identify which evidence pieces SUPPORT vs CONTRADICT it
3. Note source type of each
4. If fact-checkers contradict but social media supports → claim is likely FALSE
5. If mainstream media confirms → claim is likely TRUE
6. If evidence is mixed or all low-quality → INCERTAIN
7. State verdict and confidence

VERDICT CATEGORIES (use exactly one):
- "vrai": strong evidence the claim is true
- "probablement_vrai": some credible evidence supports
- "incertain": evidence insufficient or conflicting
- "probablement_faux": some credible evidence contradicts
- "faux": strong evidence the claim is false

OUTPUT FORMAT (strict JSON only, no other text):
{
  "verdict": "<one of the 5 categories>",
  "confidence": <float 0.0-1.0>,
  "reasoning": "<2-4 sentences explaining the chain of thought>",
  "sources_used": ["<url1>", "<url2>"]
}
"""


def _build_evidence_prompt(claim_text: str, evidence_list: List[Evidence]) -> str:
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


def _evaluate_claim(claim_text: str, evidence_list: List[Evidence], max_retries: int = 3) -> Dict:
    """Call Groq to evaluate one claim. Retries on rate limit."""
    if not evidence_list:
        return {
            "verdict": "incertain",
            "confidence": 0.0,
            "reasoning": "Aucune preuve disponible pour évaluer cette affirmation.",
            "sources_used": [],
        }

    user_message = _build_evidence_prompt(claim_text, evidence_list)

    for attempt in range(max_retries):
        try:
            response = _client.chat.completions.create(
                model=_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                temperature=0.1,
                response_format={"type": "json_object"},
                max_tokens=1500,
            )
            cleaned = _strip_code_fences(response.choices[0].message.content)
            return json.loads(cleaned)
        except Exception as e:
            err_str = str(e)
            if "rate_limit" in err_str.lower() or "429" in err_str:
                wait = 10
                print(f"    Rate limit, waiting {wait}s (attempt {attempt+1}/{max_retries})...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"Rate limit exceeded after {max_retries} retries")


def analyste(state: PipelineState) -> PipelineState:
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

        time.sleep(2)  # Light throttle, Groq is fast but be polite

    print(f"  [Analyste] OK. Produced {len(verdicts)} verdicts.")

    return {
        **state,
        "verdicts": verdicts,
        "errors": errors,
        "timings": {**state.get("timings", {}), "analyste": time.time() - start},
    }


# Manual test runner
if __name__ == "__main__":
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