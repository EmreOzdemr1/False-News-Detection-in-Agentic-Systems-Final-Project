"""
Rapporteur Agent: Synthesizes per-claim verdicts into a final article-level report.

Takes the list of verdicts from Analyste and produces:
- An overall verdict for the article
- An overall confidence score
- A human-readable Markdown report with reasoning and sources
"""
import os
import json
import time
import re
from typing import List
from collections import Counter

from dotenv import load_dotenv
from google import genai
from google.genai import types

from state import PipelineState, Verdict

load_dotenv()

_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
_MODEL = "gemini-2.5-flash"


# Numeric mapping for aggregating verdicts
VERDICT_SCORES = {
    "vrai": 1.0,
    "probablement_vrai": 0.6,
    "incertain": 0.0,
    "probablement_faux": -0.6,
    "faux": -1.0,
}


def _aggregate_verdict(verdicts: List[Verdict]) -> tuple[str, float]:
    """
    Compute a weighted average of per-claim verdicts.
    Weighted by the confidence of each verdict.
    Returns (overall_verdict, overall_confidence).
    """
    if not verdicts:
        return "incertain", 0.0

    total_weight = 0.0
    weighted_sum = 0.0
    for v in verdicts:
        score = VERDICT_SCORES.get(v["verdict"], 0.0)
        weight = max(v["confidence"], 0.1)  # avoid zero weight
        weighted_sum += score * weight
        total_weight += weight

    avg_score = weighted_sum / total_weight if total_weight > 0 else 0.0

    # Map back to category
    if avg_score >= 0.7:
        overall = "vrai"
    elif avg_score >= 0.3:
        overall = "probablement_vrai"
    elif avg_score >= -0.3:
        overall = "incertain"
    elif avg_score >= -0.7:
        overall = "probablement_faux"
    else:
        overall = "faux"

    # Confidence = average of individual confidences, modulated by agreement
    avg_conf = sum(v["confidence"] for v in verdicts) / len(verdicts)

    # If verdicts are all over the place, reduce confidence
    verdict_counts = Counter(v["verdict"] for v in verdicts)
    most_common_count = verdict_counts.most_common(1)[0][1]
    agreement = most_common_count / len(verdicts)

    overall_conf = avg_conf * agreement
    return overall, round(overall_conf, 2)


SYSTEM_PROMPT = """You are a senior fact-checking editor producing a final report on an article.

You will receive:
- The article's title and source
- A list of factual claims that were extracted and individually verified
- Each claim has its own verdict, confidence, and reasoning

YOUR TASK:
Write a clear, structured report in Markdown that:
1. States the overall verdict on the article
2. Summarizes the key findings (which claims were true, which false, which uncertain)
3. Highlights the most important supporting or contradicting evidence
4. Notes any limitations (e.g., "1 claim could not be verified due to lack of sources")

LANGUAGE: Write the report in FRENCH.

TONE: Professional, neutral, journalistic. Do not be sensational.

LENGTH: Concise but informative. 200-400 words.

OUTPUT FORMAT (strict JSON):
{
  "report_markdown": "<the full Markdown report as a single string>"
}

The report Markdown should have these sections (in French):
- ## Verdict global
- ## Résumé des affirmations vérifiées
- ## Analyse détaillée
- ## Sources principales
- ## Limites de l'analyse
"""


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _build_prompt(state: PipelineState, overall_verdict: str, overall_conf: float) -> str:
    metadata = state.get("metadata", {})
    title = metadata.get("title", "Article sans titre")
    domain = metadata.get("source_domain", "source inconnue")
    verdicts = state.get("verdicts", [])

    lines = [
        f"ARTICLE: {title}",
        f"SOURCE: {domain}",
        f"OVERALL VERDICT (computed): {overall_verdict} (confidence: {overall_conf:.2f})",
        f"\nNUMBER OF CLAIMS EVALUATED: {len(verdicts)}",
        "\nPER-CLAIM VERDICTS:",
    ]
    for v in verdicts:
        lines.append(
            f"\n[Claim {v['claim_id']}] {v['claim_text']}"
            f"\n  Verdict: {v['verdict']} (confidence: {v['confidence']:.2f})"
            f"\n  Reasoning: {v['reasoning']}"
            f"\n  Sources used: {len(v['sources_used'])}"
        )
    lines.append("\n\nProduce the final Markdown report in French as JSON.")
    return "\n".join(lines)


def rapporteur(state: PipelineState) -> PipelineState:
    """Main Rapporteur node function."""
    start = time.time()

    verdicts = state.get("verdicts", [])
    errors = list(state.get("errors", []))

    if not verdicts:
        errors.append("Rapporteur: no verdicts to synthesize")
        return {
            **state,
            "final_verdict": "incertain",
            "final_confidence": 0.0,
            "final_report": "## Rapport indisponible\n\nAucune affirmation n'a pu être évaluée.",
            "errors": errors,
            "timings": {**state.get("timings", {}), "rapporteur": time.time() - start},
        }

    print(f"  [Rapporteur] Synthesizing report from {len(verdicts)} verdicts...")

    overall_verdict, overall_conf = _aggregate_verdict(verdicts)
    print(f"    Aggregated verdict: {overall_verdict} (conf={overall_conf:.2f})")

    user_message = _build_prompt(state, overall_verdict, overall_conf)

    try:
        response = _client.models.generate_content(
            model=_MODEL,
            contents=user_message,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.2,
                response_mime_type="application/json",
            ),
        )
        cleaned = _strip_code_fences(response.text)
        parsed = json.loads(cleaned)
        report_md = parsed.get("report_markdown", "")

        if not report_md:
            raise ValueError("Empty report from Gemini")

        print(f"  [Rapporteur] OK. Report length: {len(report_md)} chars.")

        return {
            **state,
            "final_verdict": overall_verdict,
            "final_confidence": overall_conf,
            "final_report": report_md,
            "errors": errors,
            "timings": {**state.get("timings", {}), "rapporteur": time.time() - start},
        }

    except Exception as e:
        errors.append(f"Rapporteur error: {e}")
        print(f"  [Rapporteur] FAILED: {e}")
        # Fallback: build a basic report manually
        fallback = (
            f"## Verdict global\n\n**{overall_verdict}** (confiance: {overall_conf:.2f})\n\n"
            f"## Résumé\n\n{len(verdicts)} affirmation(s) ont été évaluées.\n\n"
            f"## Détail\n\n"
            + "\n".join(f"- **{v['claim_text']}** → {v['verdict']}" for v in verdicts)
        )
        return {
            **state,
            "final_verdict": overall_verdict,
            "final_confidence": overall_conf,
            "final_report": fallback,
            "errors": errors,
            "timings": {**state.get("timings", {}), "rapporteur": time.time() - start},
        }


# Manual test runner
if __name__ == "__main__":
    from state import Verdict, Metadata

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
                    "https://instagram.com/p/abc",
                    "https://facebook.com/posts/xyz",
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