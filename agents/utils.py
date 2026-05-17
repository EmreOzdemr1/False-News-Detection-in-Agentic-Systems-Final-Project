"""Utility helpers shared across agent modules."""
import re


def strip_code_fences(text: str) -> str:
    """Remove ```json ... ``` fences from an LLM response if present."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()
