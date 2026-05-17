"""
Run the full pipeline on every article in a test dataset and save results.

Each result is saved as data/results*/{id}.json with:
- input data (url/claim, ground_truth)
- final verdict + confidence
- per-claim verdicts
- timings
- errors

Usage:
    python run_evaluation.py                          # manual dataset
    python run_evaluation.py --dataset liar
    python run_evaluation.py --dataset custom --limit 5
"""
import argparse
import json
import time
from pathlib import Path

from graph import run_pipeline


DATASET_FILES = {
    "manual": ("data/test_articles.json", Path("data/results")),
    "liar": ("data/test_articles_liar.json", Path("data/results_liar")),
    "custom": ("data/test_articles_custom.json", Path("data/results_custom")),
}

SLEEP_BETWEEN_ARTICLES = 15  # belt-and-suspenders pause; groq_limiter handles fine throttling


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the fake-news pipeline on a dataset.")
    parser.add_argument(
        "--dataset",
        choices=list(DATASET_FILES.keys()),
        default="manual",
        help="Which dataset to run (default: manual)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of NEW articles to process this run",
    )
    # Backwards-compatible positional form: `python run_evaluation.py liar`
    parser.add_argument("positional_dataset", nargs="?", choices=list(DATASET_FILES.keys()))
    args = parser.parse_args()
    if args.positional_dataset:
        args.dataset = args.positional_dataset
    return args


def main():
    args = _parse_args()
    test_file, results_dir = DATASET_FILES[args.dataset]
    summary_file = results_dir / "_summary.json"
    max_new = args.limit

    results_dir.mkdir(parents=True, exist_ok=True)

    # Load test articles
    with open(test_file, "r", encoding="utf-8") as f:
        test_articles = json.load(f)

    print(f"Loaded {len(test_articles)} test articles.\n")

    summary = []
    overall_start = time.time()
    new_processed = 0

    for i, article in enumerate(test_articles, 1):
        article_id = article["id"]

        # Skip if already processed (resume support)
        out_file = results_dir / f"{article_id}.json"
        if out_file.exists():
            print(f"\n[{i}/{len(test_articles)}] Article {article_id} — SKIP (already done)")
            continue

        if max_new is not None and new_processed >= max_new:
            print(f"\nLimit reached ({max_new} new articles). Stopping.")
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
        out_file = results_dir / f"{article_id}.json"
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
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        time.sleep(SLEEP_BETWEEN_ARTICLES)

    total_time = time.time() - overall_start
    print(f"\n{'='*70}")
    print(f"EVALUATION COMPLETE")
    print(f"{'='*70}")
    print(f"Total articles: {len(test_articles)}")
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Results saved to: {results_dir}/")
    print(f"Summary saved to: {summary_file}")


if __name__ == "__main__":
    main()