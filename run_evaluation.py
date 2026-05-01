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

    for i, article in enumerate(test_articles, 1):
        article_id = article["id"]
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
            "errors": result.get("errors", []),
            "pipeline_success": success,
        }

        # Save individual result
        out_file = RESULTS_DIR / f"{article_id}.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, ensure_ascii=False, default=str)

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

        # Small pause between articles
        time.sleep(2)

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