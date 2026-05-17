"""
Compute evaluation metrics from data/results/.

- Maps multi-class verdicts to binary (true/false) for comparison with ground_truth
- Computes Accuracy, Precision, Recall, F1
- Builds confusion matrix
- Computes timing and cost statistics
- Saves a JSON report and prints a human-readable summary

Usage:
    python metrics.py                 # manual dataset (default)
    python metrics.py --dataset liar
    python metrics.py --dataset custom
"""
import argparse
import json
from pathlib import Path
from collections import Counter


DATASET_DIRS = {
    "manual": Path("data/results"),
    "liar": Path("data/results_liar"),
    "custom": Path("data/results_custom"),
}


def to_binary(verdict: str) -> str:
    """Map our 5-class verdict to 'true', 'false', or 'uncertain'."""
    if verdict in ("vrai", "probablement_vrai"):
        return "true"
    if verdict in ("faux", "probablement_faux"):
        return "false"
    return "uncertain"


def _rebuild_summary(results_dir: Path) -> list:
    """Rebuild summary from individual result files (fallback if _summary.json is stale)."""
    rows = []
    for f in sorted(results_dir.glob("[0-9]*.json")):
        d = json.loads(f.read_text())
        rows.append({
            "article_id": d["article_id"],
            "source": d["input"].get("source", "unknown"),
            "category": d["input"].get("category", "unknown"),
            "ground_truth": d["ground_truth"],
            "predicted_verdict": d["predicted_verdict"],
            "predicted_confidence": d["predicted_confidence"],
            "n_claims": len(d.get("claims", [])),
            "n_evidence": d.get("evidence_count", 0),
            "n_errors": len(d.get("errors", [])),
            "total_time": d.get("timings", {}).get("total", 0),
        })
    return rows


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--dataset",
        choices=list(DATASET_DIRS.keys()),
        default="manual",
        help="Which results directory to score (default: manual)",
    )
    # Backwards-compatible positional form: `python metrics.py liar`
    parser.add_argument("positional_dataset", nargs="?", choices=list(DATASET_DIRS.keys()))
    args = parser.parse_args()
    if args.positional_dataset:
        args.dataset = args.positional_dataset
    return args


def main():
    args = _parse_args()
    results_dir = DATASET_DIRS[args.dataset]
    summary_file = results_dir / "_summary.json"
    metrics_file = results_dir / "_metrics.json"

    if not summary_file.exists():
        print(f"_summary.json bulunamadı, sonuç dosyalarından rebuild ediliyor...")
        summary = _rebuild_summary(results_dir)
    else:
        with open(summary_file, "r", encoding="utf-8") as f:
            summary = json.load(f)
        # Eğer summary'de olmayan yeni dosyalar varsa rebuild et
        done_ids = {s["article_id"] for s in summary}
        result_ids = {int(f.stem) for f in results_dir.glob("[0-9]*.json")}
        if result_ids - done_ids:
            print(f"Summary güncel değil, rebuild ediliyor...")
            summary = _rebuild_summary(results_dir)

    n = len(summary)
    print(f"Loaded {n} evaluation results.\n")

    # Per-article binary mapping
    rows = []
    for s in summary:
        gt = s["ground_truth"]  # "true" or "false"
        pred_raw = s["predicted_verdict"]
        pred_bin = to_binary(pred_raw)

        # Decide if correct
        if pred_bin == "uncertain":
            correct = "partial"  # not counted as right or wrong
        else:
            correct = (pred_bin == gt)

        rows.append({
            "id": s["article_id"],
            "source": s["source"],
            "category": s["category"],
            "ground_truth": gt,
            "predicted_raw": pred_raw,
            "predicted_binary": pred_bin,
            "confidence": s["predicted_confidence"],
            "n_claims": s["n_claims"],
            "n_evidence": s["n_evidence"],
            "n_errors": s["n_errors"],
            "time_s": s["total_time"],
            "correct": correct,
        })

    # ============== ACCURACY ==============
    decisive = [r for r in rows if r["correct"] in (True, False)]  # exclude uncertain
    n_correct = sum(1 for r in decisive if r["correct"] is True)
    n_decisive = len(decisive)
    n_uncertain = sum(1 for r in rows if r["correct"] == "partial")

    accuracy_decisive = n_correct / n_decisive if n_decisive > 0 else 0.0
    accuracy_strict = n_correct / n  # uncertain counted as wrong

    # ============== CONFUSION MATRIX ==============
    # Rows: predicted, Cols: ground truth
    # We use 3 categories: true, false, uncertain (predicted) vs true, false (ground truth)
    confusion = {
        "pred_true_actual_true": 0,    # TP for "true" class
        "pred_true_actual_false": 0,   # FP for "true" class
        "pred_false_actual_true": 0,   # FN for "true" class
        "pred_false_actual_false": 0,  # TN for "true" class (= TP for "false")
        "pred_uncertain_actual_true": 0,
        "pred_uncertain_actual_false": 0,
    }
    for r in rows:
        gt = r["ground_truth"]
        pb = r["predicted_binary"]
        confusion[f"pred_{pb}_actual_{gt}"] += 1

    # ============== PRECISION/RECALL/F1 (for "false" class — fake news detection) ==============
    # Fake news detection: positive = "false"
    tp = confusion["pred_false_actual_false"]
    fp = confusion["pred_false_actual_true"]
    fn = confusion["pred_true_actual_false"] + confusion["pred_uncertain_actual_false"]

    precision_false = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall_false = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_false = (
        2 * precision_false * recall_false / (precision_false + recall_false)
        if (precision_false + recall_false) > 0 else 0.0
    )

    # ============== TIMING ==============
    times = [r["time_s"] for r in rows]
    avg_time = sum(times) / len(times) if times else 0
    max_time = max(times) if times else 0
    min_time = min(times) if times else 0

    # ============== AGGREGATE STATS ==============
    total_claims = sum(r["n_claims"] for r in rows)
    total_evidence = sum(r["n_evidence"] for r in rows)
    avg_claims = total_claims / n if n > 0 else 0
    avg_evidence_per_claim = total_evidence / total_claims if total_claims > 0 else 0

    n_errors = sum(r["n_errors"] for r in rows)
    n_articles_with_errors = sum(1 for r in rows if r["n_errors"] > 0)

    # ============== ESTIMATED API CALLS ==============
    # Each article: 1 Extracteur + N Analyste + 1 Rapporteur = (2 + n_claims) Groq calls
    # Each article: n_claims Tavily searches
    total_groq_calls = sum(2 + r["n_claims"] for r in rows)
    total_tavily_calls = total_claims

    # ============== BUILD METRICS DICT ==============
    metrics = {
        "n_articles": n,
        "n_decisive": n_decisive,
        "n_uncertain": n_uncertain,
        "accuracy_decisive": round(accuracy_decisive, 3),
        "accuracy_strict": round(accuracy_strict, 3),
        "precision_false_class": round(precision_false, 3),
        "recall_false_class": round(recall_false, 3),
        "f1_false_class": round(f1_false, 3),
        "confusion_matrix": confusion,
        "timing": {
            "avg_per_article_s": round(avg_time, 2),
            "min_s": round(min_time, 2),
            "max_s": round(max_time, 2),
            "total_s": round(sum(times), 2),
        },
        "claims_stats": {
            "total_claims_extracted": total_claims,
            "avg_claims_per_article": round(avg_claims, 2),
            "total_evidence_pieces": total_evidence,
            "avg_evidence_per_claim": round(avg_evidence_per_claim, 2),
        },
        "api_calls_estimate": {
            "groq_total": total_groq_calls,
            "tavily_total": total_tavily_calls,
        },
        "errors": {
            "total": n_errors,
            "articles_with_errors": n_articles_with_errors,
        },
        "per_article": rows,
    }

    # Save
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    # ============== PRINT HUMAN-READABLE REPORT ==============
    print("="*70)
    print("EVALUATION METRICS")
    print("="*70)
    print(f"\nDataset size: {n} articles")
    print(f"  - Decisive predictions: {n_decisive}")
    print(f"  - Uncertain predictions: {n_uncertain}")

    print(f"\n📊 ACCURACY")
    print(f"  Decisive accuracy:  {accuracy_decisive:.1%}  ({n_correct}/{n_decisive})")
    print(f"  Strict accuracy:    {accuracy_strict:.1%}  ({n_correct}/{n}, uncertain = wrong)")

    print(f"\n📊 BINARY METRICS (Fake News Detection — positive class = 'false')")
    print(f"  Precision: {precision_false:.3f}")
    print(f"  Recall:    {recall_false:.3f}")
    print(f"  F1-Score:  {f1_false:.3f}")

    print(f"\n📊 CONFUSION MATRIX")
    print(f"  {'':25s} {'Actual: TRUE':>15s} {'Actual: FALSE':>15s}")
    print(f"  {'Predicted TRUE':25s} {confusion['pred_true_actual_true']:>15d} {confusion['pred_true_actual_false']:>15d}")
    print(f"  {'Predicted FALSE':25s} {confusion['pred_false_actual_true']:>15d} {confusion['pred_false_actual_false']:>15d}")
    print(f"  {'Predicted UNCERTAIN':25s} {confusion['pred_uncertain_actual_true']:>15d} {confusion['pred_uncertain_actual_false']:>15d}")

    print(f"\n⏱️  TIMING")
    print(f"  Average: {avg_time:.1f}s per article")
    print(f"  Min:     {min_time:.1f}s")
    print(f"  Max:     {max_time:.1f}s")
    print(f"  Total:   {sum(times):.1f}s ({sum(times)/60:.1f} min)")

    print(f"\n📋 CLAIM STATS")
    print(f"  Total claims extracted: {total_claims}")
    print(f"  Avg per article:        {avg_claims:.1f}")
    print(f"  Avg evidence per claim: {avg_evidence_per_claim:.1f}")

    print(f"\n💰 API CALLS")
    print(f"  Groq:   {total_groq_calls}")
    print(f"  Tavily: {total_tavily_calls}")

    print(f"\n⚠️  ERRORS")
    print(f"  Total errors:           {n_errors}")
    print(f"  Articles with errors:   {n_articles_with_errors}")

    print(f"\n📄 PER-ARTICLE BREAKDOWN")
    print(f"  {'ID':3s} {'Source':10s} {'Category':22s} {'GT':6s} {'Pred':22s} {'Conf':6s} {'OK?':5s}")
    for r in rows:
        ok = "✓" if r["correct"] is True else ("?" if r["correct"] == "partial" else "✗")
        print(f"  {r['id']:<3d} {r['source']:10s} {r['category']:22s} {r['ground_truth']:6s} {r['predicted_raw']:22s} {r['confidence']:.2f}  {ok}")

    print(f"\n💾 Metrics saved to {metrics_file}")


if __name__ == "__main__":
    main()