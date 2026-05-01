"""
Rapporteur Agent: Synthesizes per-claim verdicts into a final article-level report.

Uses Groq (Llama 3.3 70B) to generate a French Markdown report.
"""
import os
import json
import time
import re
from typing import List
from collections import Counter

from dotenv import load_dotenv
from groq import Groq

from state import PipelineState, Verdict, Metadata

load_dotenv()

_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
_MODEL = "llama-3.3-70b-versatile"


VERDICT_SCORES = {
    "vrai": 1.0,
    "probablement_vrai": 0.6,
    "incertain": 0.0,
    "probablement_faux": -0.6,
    "faux": -1.0,
}


def _aggregate_verdict(verdicts: List[Verdict]) -> tuple[str, float]:
    if not verdicts:
        return "incertain", 0.0

    total_weight = 0.0
    weighted_sum = 0.0
    for v in verdicts:
        score = VERDICT_SCORES.get(v["verdict"], 0.0)
        weight = max(v["confidence"], 0.1)
        weighted_sum += score * weight
        total_weight += weight

    avg_score = weighted_sum / total_weight if total_weight > 0 else 0.0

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

    avg_conf = sum(v["confidence"] for v in verdicts) / len(verdicts)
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
4. Notes any limitations

LANGUAGE: Write the report in FRENCH.

TONE: Professional, neutral, journalistic. Do not be sensational.

LENGTH: Concise but informative. 200-400 words.

OUTPUT FORMAT (strict JSON only, no other text):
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

    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = _client.chat.completions.create(
                model=_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                temperature=0.2,
                response_format={"type": "json_object"},
                max_tokens=2000,
            )
            cleaned = _strip_code_fences(response.choices[0].message.content)
            parsed = json.loads(cleaned)
            report_md = parsed.get("report_markdown", "")

            if not report_md:
                raise ValueError("Empty report from Groq")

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
            err_str = str(e)
            if "rate_limit" in err_str.lower() or "429" in err_str:
                wait = 10
                print(f"  [Rapporteur] Rate limit, waiting {wait}s (attempt {attempt+1}/{max_retries})...")
                time.sleep(wait)
                if attempt == max_retries - 1:
                    errors.append(f"Rapporteur error: {e}")
                    break
            else:
                errors.append(f"Rapporteur error: {e}")
                print(f"  [Rapporteur] FAILED: {e}")
                break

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