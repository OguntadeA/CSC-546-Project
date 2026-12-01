
import sys
from pathlib import Path

import pandas as pd

# Find the project folder
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from src.preprocess import create_shingles
from src.minhash import create_minhash
from src.lsh import find_candidate_pairs
from src.jaccard import jaccard_similarity

# Load the same 1,000 reviews from our original Jaccard baseline
reviews = pd.read_csv(
    project_root / "results" / "jaccard_subset_1000.csv",
    keep_default_na=False
)

baseline = pd.read_csv(
    project_root / "results" / "jaccard_pairs_1000.csv"
)

# Create shingles once so we can reuse them
shingles = {}

for _, review in reviews.iterrows():
    review_id = int(review["review_id"])
    shingles[review_id] = create_shingles(
        review["clean_text"], k=2
    )

# Store the matching pairs found by exact Jaccard
true_pairs = set()

for _, pair in baseline.iterrows():
    review_ids = tuple(sorted((
        int(pair["review_id_1"]),
        int(pair["review_id_2"])
    )))
    true_pairs.add(review_ids)

# Configurations from our original experiments
configurations = [
    (64, 4),
    (128, 4),
    (128, 8),
    (128, 16),
    (256, 8)
]

results = []

# Test every configuration with 10 different seeds
for num_perm, rows_per_band in configurations:

    for seed in range(1, 11):

        # Generate MinHash signatures using this seed
        signatures = {}

        for review_id, review_shingles in shingles.items():
            signature = create_minhash(
                review_shingles,
                num_perm=num_perm,
                seed=seed
            )
            signatures[review_id] = signature.hashvalues

        # Find candidate pairs using LSH
        candidates = find_candidate_pairs(
            signatures,
            rows_per_band=rows_per_band
        )

        # Count candidates that are actual matches
        correct_pairs = candidates & true_pairs

        precision = (
            len(correct_pairs) / len(candidates)
            if candidates else 0
        )

        recall = (
            len(correct_pairs) / len(true_pairs)
            if true_pairs else 0
        )

        results.append({
            "permutations": num_perm,
            "rows_per_band": rows_per_band,
            "seed": seed,
            "candidates": len(candidates),
            "precision": precision,
            "recall": recall
        })

        print(
            f"Permutations: {num_perm}, "
            f"Rows: {rows_per_band}, "
            f"Seed: {seed}, "
            f"Precision: {precision:.3f}, "
            f"Recall: {recall:.3f}",
            flush=True
        )

# Save all 50 measurements
results_df = pd.DataFrame(results)

results_df.to_csv(
    project_root / "results" / "multiseed_evaluation.csv",
    index=False
)

# Calculate average accuracy and variation for each configuration
summary = (
    results_df.groupby(
        ["permutations", "rows_per_band"]
    )
    .agg(
        average_precision=("precision", "mean"),
        precision_std=("precision", "std"),
        average_recall=("recall", "mean"),
        recall_std=("recall", "std")
    )
    .reset_index()
)

print("\nMULTI-SEED ACCURACY SUMMARY")
print(summary.to_string(index=False))

print("\nSaved to results/multiseed_evaluation.csv")
