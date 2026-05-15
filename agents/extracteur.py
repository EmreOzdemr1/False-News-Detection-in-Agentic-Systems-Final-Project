"""
Extracteur Agent: Extracts verifiable factual claims from article text.

Uses Groq (Llama 3.3 70B) to identify factual statements (not opinions, hyperbole,
or satire). Returns a structured list of claims.
"""
import os
import json
import time
import re
from typing import List

from dotenv import load_dotenv
from groq import Groq

from state import PipelineState, Claim
from agents.groq_limiter import limiter, estimate_tokens

load_dotenv()

_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
_MODEL = "llama-3.3-70b-versatile"


SYSTEM_PROMPT = """You are a fact-checking journalist's assistant. Your job is to extract verifiable factual claims from a news article or a single statement.

A VERIFIABLE FACTUAL CLAIM is a statement that:
- Asserts something specific about the world (event, number, action, identity)
- Could in principle be checked against external sources
- Is not pure opinion, prediction, or rhetoric

EXAMPLES of verifiable claims:
- "The president signed the bill on March 5, 2024."
- "Drinking lemon water cures cancer."
- "Mel Gibson exposed a sex cult in Congress in April 2026."
- "The earthquake measured 7.2 on the Richter scale."

EXAMPLES of NON-claims (do NOT extract these):
- "This is the worst policy ever." (opinion)
- "Things might get better next year." (prediction)
- "How could anyone believe this?" (rhetorical)
- "The beautiful sunset was breathtaking." (subjective)

OUTPUT FORMAT:
You MUST return ONLY a valid JSON object with a "claims" key, no other text.
The "claims" value is an array of objects. Each object has:
- "text": the claim, rephrased to be self-contained (resolve pronouns, add context)
- "language": ISO 639-1 code ("en", "fr", "tr", etc.)

If the input is itself a single claim (very short), return it as-is in the array.
If you cannot identify any verifiable claims, return: {"claims": []}

Maximum 8 claims per article. Pick the most central/important ones if there are more.

Example output:
{"claims": [{"text": "The president signed the bill on March 5, 2024.", "language": "en"}]}
"""


def _strip_code_fences(text: str) -> str:
    """Remove ```json ... ``` fences if present."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _call_groq(article_text: str) -> str:
    """Call Groq once. The limiter ensures we're within budget before calling."""
    user_message = f"Article text:\n\n{article_text}\n\nExtract the verifiable factual claims as JSON."
    max_out = 2000
    limiter.wait_if_needed(estimate_tokens(SYSTEM_PROMPT, user_message, max_out))
    response = _client.chat.completions.create(
        model=_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.1,
        response_format={"type": "json_object"},
        max_tokens=max_out,
    )
    limiter.add(response.usage.total_tokens)
    return response.choices[0].message.content


def extracteur(state: PipelineState) -> PipelineState:
    """Main Extracteur node function."""
    start = time.time()

    article_text = state.get("article_text", "")
    errors = list(state.get("errors", []))

    if not article_text or len(article_text) < 20:
        errors.append("Extracteur: article_text is empty or too short")
        return {
            **state,
            "claims": [],
            "errors": errors,
            "timings": {**state.get("timings", {}), "extracteur": time.time() - start},
        }

    print(f"  [Extracteur] Extracting claims from {len(article_text)} chars...")

    text_for_llm = article_text[:8000]

    try:
        raw_response = _call_groq(text_for_llm)
        cleaned = _strip_code_fences(raw_response)
        parsed = json.loads(cleaned)

        # Groq returns {"claims": [...]} format
        if isinstance(parsed, dict) and "claims" in parsed:
            items = parsed["claims"]
        elif isinstance(parsed, list):
            items = parsed
        else:
            raise ValueError(f"Expected dict with 'claims' or list, got {type(parsed).__name__}")

        claims: List[Claim] = []
        for i, item in enumerate(items):
            if not isinstance(item, dict) or "text" not in item:
                continue
            claims.append(Claim(
                id=i + 1,
                text=item["text"],
                language=item.get("language", "en"),
            ))

        print(f"  [Extracteur] OK. Extracted {len(claims)} claims.")
        for c in claims:
            print(f"    {c['id']}. [{c['language']}] {c['text'][:100]}")

        return {
            **state,
            "claims": claims,
            "errors": errors,
            "timings": {**state.get("timings", {}), "extracteur": time.time() - start},
        }

    except (json.JSONDecodeError, ValueError) as e:
        errors.append(f"Extracteur JSON parse error: {e}")
        print(f"  [Extracteur] FAILED to parse: {e}")
        return {
            **state,
            "claims": [],
            "errors": errors,
            "timings": {**state.get("timings", {}), "extracteur": time.time() - start},
        }
    except Exception as e:
        errors.append(f"Extracteur API error: {e}")
        print(f"  [Extracteur] API ERROR: {e}")
        return {
            **state,
            "claims": [],
            "errors": errors,
            "timings": {**state.get("timings", {}), "extracteur": time.time() - start},
        }


# Manual test runner
if __name__ == "__main__":
    test_inputs = [
        {
            "name": "Direct claim (Snopes-style)",
            "state": {
                "input_type": "claim_text",
                "claim_text": "Mel Gibson exposed a sex cult in Congress in April 2026.",
                "article_text": "Mel Gibson exposed a sex cult in Congress in April 2026.",
            },
        },
        {
            "name": "AP News article (Timberwolves)",
            "state": {
                "input_type": "url",
                "article_text": (
                    "MINNEAPOLIS (AP) — The Minnesota Timberwolves had plenty of lulls during "
                    "the regular season, seemingly coasting at times before turning it on when "
                    "they needed to most. Jaden McDaniels scored 23 points and the Timberwolves "
                    "advanced past the defending champion Denver Nuggets in seven games on "
                    "Sunday. Anthony Edwards added 16 points despite a sprained ankle. "
                    "Minnesota will face the Oklahoma City Thunder in the Western Conference Finals."
                ),
            },
        },
    ]

    for case in test_inputs:
        print(f"\n{'='*70}")
        print(f"Testing: {case['name']}")
        print('='*70)
        result = extracteur(case["state"])
        if result.get("errors"):
            print(f"  ERRORS: {result['errors']}")