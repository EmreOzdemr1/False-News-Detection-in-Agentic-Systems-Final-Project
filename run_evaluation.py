"""
Run the full pipeline on every article in test_articles.json
and save results to data/results/.

Each result is saved as data/results/{id}.json with:
- input data (url/claim, ground_truth)
- final verdict + confidence
- per-claim verdicts
- timings
- errors
"""
import json
import os
import time
from pathlib import Path

from graph import run_pipeline


import sys

# Usage: python run_evaluation.py [liar] [--limit N]
DATASET = "manual"
MAX_NEW = None  # None = no limit
for arg in sys.argv[1:]:
    if arg == "liar":
        DATASET = "liar"
    elif arg == "custom":
        DATASET = "custom"
    elif arg.startswith("--limit="):
        MAX_NEW = int(arg.split("=")[1])
    elif arg == "--limit" and sys.argv.index(arg) + 1 < len(sys.argv):
        MAX_NEW = int(sys.argv[sys.argv.index(arg) + 1])

if DATASET == "liar":
    TEST_FILE = "data/test_articles_liar.json"
    RESULTS_DIR = Path("data/results_liar")
elif DATASET == "custom":
    TEST_FILE = "data/test_articles_custom.json"
    RESULTS_DIR = Path("data/results_custom")
else:
    TEST_FILE = "data/test_articles.json"
    RESULTS_DIR = Path("data/results")

SUMMARY_FILE = RESULTS_DIR / "_summary.json"


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load test articles
    with open(TEST_FILE, "r", encoding="utf-8") as f:
        test_articles = json.load(f)

    print(f"Loaded {len(test_articles)} test articles.\n")

    summary = []
    overall_start = time.time()
    new_processed = 0

    for i, article in enumerate(test_articles, 1):
        article_id = article["id"]

        # Skip if already processed (resume support)
        out_file = RESULTS_DIR / f"{article_id}.json"
        if out_file.exists():
            print(f"\n[{i}/{len(test_articles)}] Article {article_id} — SKIP (already done)")
            continue

        if MAX_NEW is not None and new_processed >= MAX_NEW:
            print(f"\nLimit reached ({MAX_NEW} new articles). Stopping.")
            break

        ground_truth = article["ground_truth"]
        source = article.get("source", "unknown")
        category = article.get("category", "unknown")
        print(f"\n{'#'*70}")
        print(f"# [{i}/{len(test_articles)}] Article {article_id} — {source} ({category})")
        print(f"# Expected: {ground_truth}")
        print('#'*70)

        # Build input data
        if article["input_type"] == "url":
            input_data = {"input_type": "url", "url": article["url"]}
            print(f"  URL: {article['url']}")
        else:
            input_data = {"input_type": "claim_text", "claim_text": article["claim"]}
            print(f"  Claim: {article['claim'][:100]}...")

        # Run pipeline
        try:
            result = run_pipeline(input_data)
            success = True
        except Exception as e:
            print(f"  PIPELINE CRASHED: {e}")
            result = {"error": str(e), "final_verdict": "incertain", "final_confidence": 0.0}
            success = False

        errors = result.get("errors", [])
        api_failed = any("429" in str(e) or "rate_limit" in str(e).lower() for e in errors)
        if api_failed:
            print(f"\n  → API quota error — skipping save, will retry next run.")
            continue

        # Build full record
        record = {
            "article_id": article_id,
            "input": article,
            "ground_truth": ground_truth,
            "predicted_verdict": result.get("final_verdict"),
            "predicted_confidence": result.get("final_confidence"),
            "final_report": result.get("final_report", ""),
            "claims": result.get("claims", []),
            "verdicts": result.get("verdicts", []),
            "evidence_count": len(result.get("evidence", [])),
            "metadata": result.get("metadata", {}),
            "timings": result.get("timings", {}),
            "errors": errors,
            "pipeline_success": success,
        }

        # Save individual result
        out_file = RESULTS_DIR / f"{article_id}.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, ensure_ascii=False, default=str)

        new_processed += 1
        print(f"\n  → Predicted: {record['predicted_verdict']} (conf={record['predicted_confidence']})")
        print(f"  → Saved to {out_file}")

        # Add to summary
        summary.append({
            "article_id": article_id,
            "source": source,
            "category": category,
            "ground_truth": ground_truth,
            "predicted_verdict": record["predicted_verdict"],
            "predicted_confidence": record["predicted_confidence"],
            "n_claims": len(record["claims"]),
            "n_evidence": record["evidence_count"],
            "n_errors": len(record["errors"]),
            "total_time": record["timings"].get("total", 0),
        })

        # Save summary after each article (so we don't lose progress)
        with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        # Belt-and-suspenders pause; groq_limiter handles the fine-grained throttling
        time.sleep(15)

    total_time = time.time() - overall_start
    print(f"\n{'='*70}")
    print(f"EVALUATION COMPLETE")
    print(f"{'='*70}")
    print(f"Total articles: {len(test_articles)}")
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Results saved to: {RESULTS_DIR}/")
    print(f"Summary saved to: {SUMMARY_FILE}")


if __name__ == "__main__":
    main()