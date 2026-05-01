"""
LangGraph orchestration: connects all 5 agents into a sequential pipeline.

Flow:
    START → Collecteur → Extracteur → Chercheur → Analyste → Rapporteur → END

Each node receives the shared PipelineState, performs its work, and returns
an updated state. LangGraph handles the routing.
"""
import time
from langgraph.graph import StateGraph, START, END

from state import PipelineState
from agents.collecteur import collecteur
from agents.extracteur import extracteur
from agents.chercheur import chercheur
from agents.analyste import analyste
from agents.rapporteur import rapporteur


def build_graph():
    """Build and compile the LangGraph pipeline."""
    workflow = StateGraph(PipelineState)

    # Add nodes
    workflow.add_node("collecteur", collecteur)
    workflow.add_node("extracteur", extracteur)
    workflow.add_node("chercheur", chercheur)
    workflow.add_node("analyste", analyste)
    workflow.add_node("rapporteur", rapporteur)

    # Linear flow
    workflow.add_edge(START, "collecteur")
    workflow.add_edge("collecteur", "extracteur")
    workflow.add_edge("extracteur", "chercheur")
    workflow.add_edge("chercheur", "analyste")
    workflow.add_edge("analyste", "rapporteur")
    workflow.add_edge("rapporteur", END)

    return workflow.compile()


def run_pipeline(input_data: dict) -> dict:
    """
    Run the full pipeline on a single input.

    input_data must contain either:
      - {"input_type": "url", "url": "..."}
      - {"input_type": "claim_text", "claim_text": "..."}
    """
    graph = build_graph()
    initial_state: PipelineState = {
        **input_data,
        "errors": [],
        "timings": {},
    }

    start = time.time()
    final_state = graph.invoke(initial_state)
    final_state["timings"]["total"] = time.time() - start

    return dict(final_state)


# Manual test runner
if __name__ == "__main__":
    import json

    test_cases = [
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

    for case in test_cases:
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