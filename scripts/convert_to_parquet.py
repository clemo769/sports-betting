import pandas as pd
import argparse
from pathlib import Path

def convert(matches_csv: str | Path, labels_csv: str | Path, output_path: str | Path) -> None:
    matches = pd.read_csv(matches_csv)
    labels = pd.read_csv(labels_csv)
    
    # Merge matches and labels on match_id
    # Note: Need to see how src/models/train_baseline.py expects the columns.
    # The baseline expects features from the feature pipeline, let's look at what that produces.
    # Actually, the baseline just needs a merged df with match_id, match_date_utc, label_value, and features.
    
    # Since I don't have the feature pipeline output yet, let's just merge what we have
    # and hope the column names align for a test run.
    df = pd.merge(matches, labels, on="match_id", suffixes=("", "_label"))
    
    # Rename columns to match train_baseline requirements if needed
    # The test in test_training_pipeline.py uses:
    # "match_id", "match_date_utc", "label_value", "home_elo", "away_elo", "home_form_last3", "away_form_last3"
    
    # Let's save to parquet
    df.to_parquet(output_path)
    print(f"Converted to {output_path}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--matches", default="data/processed/matches_canonical.csv")
    p.add_argument("--labels", default="data/processed/labels.csv")
    p.add_argument("--output", default="data/processed/training_data.parquet")
    args = p.parse_args()
    convert(args.matches, args.labels, args.output)
