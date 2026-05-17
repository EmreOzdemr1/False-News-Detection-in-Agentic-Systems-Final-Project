"""
Download LIAR dataset directly from UCSB and select 100 balanced samples.

Bypasses the deprecated HuggingFace loading script by fetching the original
TSV files released by Wang (2017) at UC Santa Barbara.

Output: data/test_articles_liar.json (100 entries, claim_text format)
"""
import json
import random
import csv
import io
import zipfile
from pathlib import Path

import requests

random.seed(42)  # reproducibility

LIAR_URL = "https://www.cs.ucsb.edu/~william/data/liar_dataset.zip"
OUTPUT_FILE = Path("data/test_articles_liar.json")
N_FALSE = 50
N_TRUE = 50

# LIAR label set: pants-fire, false, barely-true, half-true, mostly-true, true
# We use only the unambiguous extremes to build a clean binary sample.
FALSE_LABELS = {"pants-fire", "false"}
TRUE_LABELS = {"mostly-true", "true"}


def main():
    print("Downloading LIAR dataset from UCSB...")
    resp = requests.get(LIAR_URL, timeout=60)
    resp.raise_for_status()
    print(f"Downloaded {len(resp.content)} bytes")

    z = zipfile.ZipFile(io.BytesIO(resp.content))
    print(f"Files in zip: {z.namelist()}")

    with z.open("train.tsv") as f:
        text = f.read().decode("utf-8")

    reader = csv.reader(io.StringIO(text), delimiter="\t")
    rows = list(reader)
    print(f"Total LIAR train rows: {len(rows)}")

    # Columns (per Wang 2017): id, label, statement, subject, speaker, speaker_job,
    # state, party, count_barely_true, count_false, count_half_true,
    # count_mostly_true, count_pants_on_fire, context
    clear_false = [r for r in rows if len(r) > 2 and r[1] in FALSE_LABELS]
    clear_true = [r for r in rows if len(r) > 2 and r[1] in TRUE_LABELS]

    print(f"Clear false available: {len(clear_false)}")
    print(f"Clear true available:  {len(clear_true)}")

    sampled_false = random.sample(clear_false, N_FALSE)
    sampled_true = random.sample(clear_true, N_TRUE)

    records = []
    rid = 100  # avoid colliding with manual IDs 1-8

    for row in sampled_false:
        records.append({
            "id": rid,
            "input_type": "claim_text",
            "claim": row[2],
            "ground_truth": "false",
            "source": "liar",
            "category": f"liar_{row[1]}",
            "speaker": row[4] if len(row) > 4 else "",
        })
        rid += 1

    for row in sampled_true:
        records.append({
            "id": rid,
            "input_type": "claim_text",
            "claim": row[2],
            "ground_truth": "true",
            "source": "liar",
            "category": f"liar_{row[1]}",
            "speaker": row[4] if len(row) > 4 else "",
        })
        rid += 1

    random.shuffle(records)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    print(f"\n✓ Saved {len(records)} samples to {OUTPUT_FILE}")
    print(f"  - {N_FALSE} false")
    print(f"  - {N_TRUE} true")
    print(f"\nFirst 3 examples:")
    for r in records[:3]:
        print(f"  [{r['id']}] {r['ground_truth']}: {r['claim'][:80]}...")


if __name__ == "__main__":
    main()
